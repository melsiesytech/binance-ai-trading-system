"""The ops scheduler: daily jobs run once per slot and catch up once after a gap; interval
jobs run on their interval; a failing job never stops the loop; restarts do not re-run a
daily job already done."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from trading_system.ops.alerts import Alert
from trading_system.ops.config import Daily, Every, load_ops_config
from trading_system.ops.scheduler import Job, JobResult, Scheduler
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger

ROOT = Path(__file__).resolve().parents[3]
T0 = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
MIN = timedelta(minutes=1)


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    url = f"sqlite:///{tmp_path / 'l.db'}"
    run_migrations(url)
    return Ledger(make_engine(url))


class Counter:
    def __init__(self, fail: bool = False) -> None:
        self.runs: list[datetime] = []
        self.fail = fail

    def __call__(self, now: datetime) -> JobResult:
        self.runs.append(now)
        if self.fail:
            raise RuntimeError("disk full " + "x" * 1000)
        return JobResult(ok=True, summary="done")


def run(s: Scheduler, start: datetime, end: datetime, step: timedelta = MIN) -> None:
    t = start
    while t <= end:
        s.tick(t)
        t += step


def test_daily_job_runs_once_per_slot(ledger: Ledger) -> None:
    c = Counter()
    s = Scheduler([Job("backup", Daily("01:00", UTC), c)], ledger, notify=lambda a: None)
    run(s, T0 + timedelta(hours=1), T0 + timedelta(hours=2))
    assert c.runs == [T0 + timedelta(hours=1)]


def test_first_start_before_the_slot_waits_for_it(ledger: Ledger) -> None:
    c = Counter()
    s = Scheduler([Job("backup", Daily("01:00", UTC), c)], ledger, notify=lambda a: None)
    run(s, T0 + timedelta(minutes=50), T0 + timedelta(minutes=59))
    # never run before: due for the last slot (yesterday 01:00) once, immediately
    assert c.runs == [T0 + timedelta(minutes=50)]
    run(s, T0 + timedelta(hours=1), T0 + timedelta(hours=1))
    assert len(c.runs) == 2


def test_gap_catches_up_exactly_once_and_reports_resume(ledger: Ledger) -> None:
    c = Counter()
    alerts: list[Alert] = []
    s = Scheduler([Job("backup", Daily("01:00", UTC), c)], ledger, notify=alerts.append)
    s.tick(T0 + timedelta(hours=1))
    s.tick(T0 + timedelta(hours=31))  # PC asleep for 30 h: two slots missed
    s.tick(T0 + timedelta(hours=31) + MIN)
    assert c.runs == [T0 + timedelta(hours=1), T0 + timedelta(hours=31)]
    resumed = ledger.latest_event(["ops.resumed"])
    assert resumed is not None and resumed.payload["gap_seconds"] == 30 * 3600
    assert [a.key for a in alerts] == ["ops.resumed"]


def test_restart_does_not_rerun_a_done_daily_job(ledger: Ledger) -> None:
    c = Counter()
    jobs = [Job("report", Daily("06:00", ZoneInfo("Africa/Cairo")), c)]
    Scheduler(jobs, ledger, notify=lambda a: None).tick(T0 + timedelta(hours=4))  # 06:00 Cairo
    Scheduler(jobs, ledger, notify=lambda a: None).tick(T0 + timedelta(hours=5))
    assert len(c.runs) == 1
    ev = ledger.latest_event(["ops.job.report"])
    assert ev is not None and ev.payload == {"ok": True, "summary": "done"}


def test_interval_job(ledger: Ledger) -> None:
    c = Counter()
    s = Scheduler([Job("health", Every(timedelta(minutes=5)), c)], ledger, notify=lambda a: None)
    run(s, T0, T0 + timedelta(minutes=12))
    assert c.runs == [T0, T0 + 5 * MIN, T0 + 10 * MIN]
    assert ledger.latest_event(["ops.job.health"]) is None  # interval runs are not recorded


def test_failing_job_is_recorded_alerted_and_does_not_stop_others(ledger: Ledger) -> None:
    bad, good = Counter(fail=True), Counter()
    alerts: list[Alert] = []
    s = Scheduler(
        [Job("backup", Daily("01:00", UTC), bad), Job("report", Daily("01:00", UTC), good)],
        ledger,
        notify=alerts.append,
    )
    results = s.tick(T0 + timedelta(hours=1))
    assert [r.ok for r in results] == [False, True]
    assert len(good.runs) == 1
    ev = ledger.latest_event(["ops.job.backup"])
    assert ev is not None and ev.payload["ok"] is False
    assert len(ev.payload["summary"]) <= 300 and "RuntimeError" in ev.payload["summary"]
    assert [(a.level, a.key) for a in alerts] == [("critical", "job.backup")]
    s.tick(T0 + timedelta(hours=1) + MIN)
    assert len(bad.runs) == 1  # a failed daily job waits for its next slot


def test_job_result_alert_is_forwarded(ledger: Ledger) -> None:
    alerts: list[Alert] = []
    warn = Alert(level="warning", key="x", text="careful")
    job = Job("drift", Every(timedelta(hours=1)), lambda now: JobResult(True, "ok", [warn]))
    Scheduler([job], ledger, notify=alerts.append).tick(T0)
    assert alerts == [warn]


def test_repository_ops_config_loads() -> None:
    cfg = load_ops_config(ROOT / "config/ops/ops.yaml")
    assert cfg.timezone == ZoneInfo("Africa/Cairo")
    assert cfg.schedules["backup"] == Daily("01:00", ZoneInfo("UTC"))
    assert cfg.schedules["daily_report"] == Daily("06:00", ZoneInfo("Africa/Cairo"))
    assert cfg.schedules["health"] == Every(timedelta(minutes=5))
    assert cfg.backup_keep == 14 and cfg.alert_repeat == timedelta(hours=6)


@pytest.mark.parametrize(
    "bad",
    [{"every_minutes": 0}, {"at": "25:00", "tz": "UTC"}, {"at": "01:00"}, {"cron": "* * *"}],
)
def test_bad_schedules_are_refused(tmp_path: Path, bad: dict[str, object]) -> None:
    import yaml

    data = yaml.safe_load((ROOT / "config/ops/ops.yaml").read_text())
    data["schedules"]["backup"] = bad
    p = tmp_path / "ops.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_ops_config(p)


def test_unknown_keys_are_refused(tmp_path: Path) -> None:
    import yaml

    data = yaml.safe_load((ROOT / "config/ops/ops.yaml").read_text())
    data["live_trading"] = True
    p = tmp_path / "ops.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_ops_config(p)


class BrokenLedger:
    """The ledger database is down: every read and write raises."""

    def latest_event(self, kinds: object) -> None:
        raise ConnectionError("db down")

    def record(self, item: object) -> None:
        raise ConnectionError("db down")


def test_ledger_down_keeps_the_loop_and_health_running() -> None:
    health, backup = Counter(), Counter()
    alerts: list[Alert] = []
    s = Scheduler(
        [
            Job("health", Every(timedelta(minutes=5)), health),
            Job("backup", Daily("01:00", UTC), backup),
        ],
        BrokenLedger(),  # type: ignore[arg-type]
        notify=alerts.append,
    )
    s.tick(T0 + timedelta(hours=1))
    s.tick(T0 + timedelta(hours=4))  # a gap: the resume record fails too, quietly
    assert len(health.runs) == 2  # health keeps reporting (it alerts on the database)
    assert backup.runs == []  # a daily job is not run while its last run is unknown
    s.start(T0)  # recording ops.started must not crash the service either


def test_failed_daily_job_is_retried_after_the_retry_interval(ledger: Ledger) -> None:
    calls: list[datetime] = []

    def flaky(now: datetime) -> JobResult:
        calls.append(now)
        return JobResult(len(calls) > 1, "ok" if len(calls) > 1 else "network blip")

    s = Scheduler(
        [Job("refresh", Daily("00:30", UTC), flaky)],
        ledger,
        notify=lambda a: None,
        retry_after=timedelta(minutes=30),
    )
    run(s, T0 + timedelta(minutes=30), T0 + timedelta(hours=2), step=5 * MIN)
    assert calls == [T0 + timedelta(minutes=30), T0 + timedelta(minutes=60)]


def test_resume_detection_can_be_switched_off(ledger: Ledger) -> None:
    """A long-running job advances the clock past three ticks: with detect_resume off (the
    research service) that is not a resume; the default still reports it."""
    alerts: list[Alert] = []
    s = Scheduler([], ledger, notify=alerts.append, detect_resume=False)
    s.tick(T0)
    s.tick(T0 + timedelta(hours=2))
    assert alerts == [] and ledger.latest_event(["ops.resumed"]) is None


def test_busy_job_is_retried_next_tick_and_not_recorded(ledger: Ledger) -> None:
    """A job that reports ``retry_next_tick`` (the research store lock is held) is neither
    recorded as run nor remembered: both kinds of job run again on the next tick."""
    busy = {"on": True}
    runs: dict[str, list[datetime]] = {"daily": [], "every": []}

    def job(name: str):  # type: ignore[no-untyped-def]
        def run_(now: datetime) -> JobResult:
            runs[name].append(now)
            if busy["on"]:
                return JobResult(False, "busy", retry_next_tick=True)
            return JobResult(True, "done")

        return run_

    alerts: list[Alert] = []
    s = Scheduler(
        [
            Job("daily", Daily("01:00", UTC), job("daily")),
            Job("every", Every(timedelta(hours=6)), job("every")),
        ],
        ledger,
        notify=alerts.append,
    )
    t = T0 + timedelta(hours=1)
    s.tick(t)
    s.tick(t + MIN)
    assert runs == {"daily": [t, t + MIN], "every": [t, t + MIN]}
    assert ledger.latest_event(["ops.job.daily"]) is None and alerts == []
    busy["on"] = False
    s.tick(t + 2 * MIN)
    s.tick(t + 3 * MIN)
    assert runs["daily"] == [t, t + MIN, t + 2 * MIN] and runs["every"] == runs["daily"]


def test_interval_job_that_asks_for_a_retry_runs_again_after_retry_after(ledger: Ledger) -> None:
    runs: list[datetime] = []

    def job(now: datetime) -> JobResult:
        runs.append(now)
        return JobResult(len(runs) > 1, "x", retry_soon=len(runs) == 1)

    s = Scheduler([Job("sync", Every(timedelta(hours=6)), job)], ledger, notify=lambda a: None)
    run(s, T0, T0 + timedelta(hours=6, minutes=29))
    assert runs == [T0, T0 + timedelta(minutes=30)]  # then back to the 6 h interval
    s.tick(T0 + timedelta(hours=6, minutes=30))
    assert len(runs) == 3


def test_failed_interval_job_that_does_not_ask_waits_for_its_interval(ledger: Ledger) -> None:
    runs: list[datetime] = []

    def job(now: datetime) -> JobResult:
        runs.append(now)
        return JobResult(False, "x")

    s = Scheduler([Job("sync", Every(timedelta(hours=6)), job)], ledger, notify=lambda a: None)
    run(s, T0, T0 + timedelta(hours=5))
    assert runs == [T0]
