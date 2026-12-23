"""The research service: the weekly universe job waits for Sunday's archive, selects once per
week and always publishes the stored live week; the archive job alerts on every refusal."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pytest

from research.helpers import ArchiveWorld, kline_zip, mark_ingested, put_hourly
from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.governance import (
    REFERENCE_ENGINE,
    GovernanceEvidence,
    StrategyTransition,
    trades_digest,
)
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.domain.models import ModelAdoption, ModelTransition, folds_digest
from trading_system.domain.research import ParityCheck
from trading_system.evidence.holdout import anchor_end
from trading_system.governance.states import RuleStamp, apply_transition, identity
from trading_system.ops.alerts import Alert
from trading_system.ops.config import Daily, Every, OpsConfig, load_ops_config
from trading_system.ops.scheduler import Job, JobResult
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.research.config import ResearchDataConfig, load_research_data_config
from trading_system.research.data.store import ResearchStore
from trading_system.research.governance import EvidenceRefused, suspension_time
from trading_system.research.ml.ladder import LadderRefused, LadderResult
from trading_system.research.screener.trials import ScreenRefused, in_sample_end
from trading_system.research.service import (
    build_research_scheduler,
    governance_job,
    models_job,
    research_jobs,
    under_store_lock,
)
from trading_system.research.universe.select import (
    EVENT_KIND,
    EXCHANGE_INFO_URL,
    LiveInputs,
    load_selection,
    save_selection,
    select_universe,
)
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
START = datetime(2022, 12, 26, tzinfo=UTC)  # listed > 365 days before both weeks
WEEK = datetime(2024, 1, 8, tzinfo=UTC)  # a Monday
NOW = WEEK + timedelta(hours=4)  # the 04:00 UTC slot
SYMBOLS = ("AAAUSDT", "BBBUSDT", "BTCUSDT")


def _cfg() -> ResearchDataConfig:
    return load_research_data_config(ROOT / "config" / "research" / "data.yaml")


def _ops_cfg() -> OpsConfig:
    return load_ops_config(ROOT / "config" / "ops" / "ops.yaml")


def _stops(k1h: pd.DataFrame) -> pd.Series:
    return pd.Series(0.05, index=pd.DatetimeIndex(pd.to_datetime(k1h["known_at"], utc=True)))


def _announcements() -> Mapping[str, Any]:
    article = {"title": "Binance Will Delist XYZ", "code": "x", "releaseDate": 1704067200000}
    return {"success": True, "data": {"catalogs": [{"catalogId": 161, "articles": [article]}]}}


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    url = f"sqlite:///{tmp_path / 'l.db'}"
    run_migrations(url)
    return Ledger(make_engine(url))


@pytest.fixture
def world() -> ArchiveWorld:
    w = ArchiveWorld()
    info = {"symbols": [{"symbol": s, "status": "TRADING"} for s in SYMBOLS]}
    w.responses[EXCHANGE_INFO_URL] = json.dumps(info).encode()
    return w


class Env:
    def __init__(self, tmp_path: Path, ledger: Ledger, fetch: ArchiveWorld) -> None:
        self.root = tmp_path / "md"
        self.store = ResearchStore(self.root)
        self.reports = tmp_path / "reports"
        self.ledger = ledger
        self.fetch = fetch
        self.alerts: list[Alert] = []
        self.ops_cfg = _ops_cfg()

    def jobs(self, ops_cfg: OpsConfig | None = None) -> dict[str, Job]:
        jobs = research_jobs(
            _cfg(),
            ops_cfg or self.ops_cfg,
            self.store,
            self.ledger,
            self.fetch,
            _announcements,
            _stops,
            self.reports,
        )
        return {j.name: j for j in jobs}

    def events(self) -> list[SystemEvent]:
        got = self.ledger.recorded_since(SystemEvent, START, kind=EVENT_KIND)
        return list(got)

    def current(self) -> dict[str, Any]:
        return dict(json.loads((self.root / "universe" / "current.json").read_text()))


@pytest.fixture
def env(tmp_path: Path, ledger: Ledger, world: ArchiveWorld) -> Env:
    return Env(tmp_path, ledger, world)


def _history(store: ResearchStore, end: datetime = WEEK) -> None:
    for s in ("AAAUSDT", "BBBUSDT"):
        put_hourly(store, s, START, WEEK)
    put_hourly(store, "BTCUSDT", START, end)
    mark_ingested(store, ["AAAUSDT", "BBBUSDT"] + (["BTCUSDT"] if end == WEEK else []))


# --- schedules ---------------------------------------------------------------------------


def test_schedules_section_loads() -> None:
    s = _cfg().schedules
    assert set(s) == {"archive_update", "universe", "inbox", "governance", "models"}
    assert isinstance(s["models"], Daily) and s["models"].at == "08:00"
    assert s["models"].tz.utcoffset(NOW) == timedelta(0)
    assert isinstance(s["governance"], Daily) and s["governance"].at == "07:00"
    assert s["governance"].tz.utcoffset(NOW) == timedelta(0)
    assert s["archive_update"] == Every(timedelta(minutes=360))
    assert isinstance(s["universe"], Daily) and s["universe"].at == "04:00"
    assert s["universe"].tz.utcoffset(NOW) == timedelta(0)
    assert isinstance(s["inbox"], Daily) and s["inbox"].at == "06:00"


def test_schedules_must_name_every_job() -> None:
    raw = _cfg().model_dump(by_alias=True, mode="python")
    raw["schedules"] = {"universe": {"at": "04:00", "tz": "UTC"}}
    with pytest.raises(ValueError, match="schedules"):
        ResearchDataConfig.model_validate(raw)


def test_schedule_key_required() -> None:
    raw = _cfg().model_dump(by_alias=True, mode="python")
    del raw["schedules"]["governance"]
    with pytest.raises(ValueError, match="governance"):
        ResearchDataConfig.model_validate(raw)


def test_schedule_models_key_required() -> None:
    raw = _cfg().model_dump(by_alias=True, mode="python")
    del raw["schedules"]["models"]
    with pytest.raises(ValueError, match="models"):
        ResearchDataConfig.model_validate(raw)


# --- universe job ------------------------------------------------------------------------


def test_universe_job_waits_for_archive(env: Env) -> None:
    _history(env.store, end=WEEK - timedelta(hours=3))  # Sunday's daily file not in yet
    sched = build_research_scheduler(
        _cfg(),
        env.ops_cfg,
        env.store,
        env.ledger,
        env.fetch,
        _announcements,
        _stops,
        env.reports,
        env.alerts.append,
    )
    universe = env.jobs()["universe"]
    result = universe.run(NOW)
    assert result.ok is False and "waiting for archive" in result.summary
    assert not (env.root / "universe").exists() and env.events() == []
    assert EXCHANGE_INFO_URL not in env.fetch.calls  # nothing fetched, nothing decided
    # through the scheduler: not ok, so retried; once Sunday is stored it selects
    sched._jobs = [j for j in sched._jobs if j.name == "universe"]  # noqa: SLF001
    assert [r.ok for r in sched.tick(NOW)] == [False]
    put_hourly(env.store, "BTCUSDT", WEEK - timedelta(hours=3), WEEK)
    mark_ingested(env.store, ["BTCUSDT"])
    assert sched.tick(NOW + timedelta(minutes=10)) == []  # waits for the retry interval
    [done] = sched.tick(NOW + timedelta(minutes=31))
    assert done.ok, done.summary
    assert env.current()["week"] == "2024-01-08"


def test_universe_job_selects_once_per_week(env: Env) -> None:
    _history(env.store)
    universe = env.jobs()["universe"]
    first = universe.run(NOW)
    assert first.ok, first.summary
    sel = load_selection(env.store, WEEK.date())
    assert sel is not None and sel.live
    assert env.current() == {
        "week": "2024-01-08",
        "pairs": ["AAA/USDT", "BBB/USDT", "BTC/USDT"],
        "sha256": sel.sha256,
    }
    assert (env.reports / "2024-01-08.md").is_file() and (env.reports / "2024-01-08.json").is_file()
    [info] = [a for a in first.alerts if a.key == "research.universe"]
    assert info.level == "info" and "in: AAA/USDT, BBB/USDT, BTC/USDT" in info.text
    assert "out: none" in info.text
    [event] = env.events()
    assert event.payload["sha256"] == sel.sha256 and event.payload["week"] == "2024-01-08"
    calls = list(env.fetch.calls)
    again = universe.run(NOW + timedelta(days=1))
    assert again.ok and "already selected" in again.summary and not again.alerts
    assert len(env.events()) == 1
    assert env.fetch.calls == calls  # nothing fetched again


def test_universe_job_publishes_a_stored_week_missing_from_current(env: Env) -> None:
    """A crash between saving the week and publishing it: the next run records and publishes
    the stored week, never leaving current.json on last week."""
    _history(env.store)
    live = LiveInputs(trading=frozenset(SYMBOLS), notices={})
    sel = select_universe(env.store, WEEK, _cfg().universe, _stops, live)
    save_selection(env.store, sel)
    stale = {"week": "2024-01-01", "pairs": ["ETH/USDT"], "sha256": "0" * 64}
    (env.root / "universe" / "current.json").write_text(json.dumps(stale))
    result = env.jobs()["universe"].run(NOW)
    assert result.ok, result.summary
    assert "published" in result.summary
    assert env.current()["week"] == "2024-01-08" and env.current()["sha256"] == sel.sha256
    [event] = env.events()
    assert event.payload["sha256"] == sel.sha256
    assert (env.reports / "2024-01-08.json").is_file()
    assert EXCHANGE_INFO_URL not in env.fetch.calls  # the stored week is not reselected
    # already recorded, only current.json lost: published again, not recorded twice
    (env.root / "universe" / "current.json").unlink()
    assert env.jobs()["universe"].run(NOW + timedelta(hours=1)).ok
    assert env.current()["sha256"] == sel.sha256 and len(env.events()) == 1


def test_universe_job_never_publishes_a_stored_past_selection(env: Env) -> None:
    _history(env.store)
    save_selection(env.store, select_universe(env.store, WEEK, _cfg().universe, _stops))
    result = env.jobs()["universe"].run(NOW)
    assert result.ok is False and "not a live selection" in result.summary
    assert [a.level for a in result.alerts] == ["critical"]
    assert env.events() == [] and not (env.root / "universe" / "current.json").exists()
    assert not env.reports.exists()


def test_universe_job_fetch_failure_publishes_nothing(env: Env) -> None:
    _history(env.store)
    del env.fetch.responses[EXCHANGE_INFO_URL]
    result = env.jobs()["universe"].run(NOW)
    assert result.ok is False and "exchangeInfo" in result.summary
    assert [a.level for a in result.alerts] == ["critical"]
    assert not (env.root / "universe").exists() and env.events() == []


def test_universe_job_reports_in_and_out_against_last_week(env: Env) -> None:
    _history(env.store)
    prev = WEEK - timedelta(days=7)
    old = select_universe(
        env.store, prev, _cfg().universe, _stops, LiveInputs(frozenset({"AAAUSDT"}), {})
    )
    save_selection(env.store, old)
    env.fetch.responses[EXCHANGE_INFO_URL] = json.dumps(
        {"symbols": [{"symbol": s, "status": "TRADING"} for s in ("BBBUSDT", "BTCUSDT")]}
    ).encode()
    result = env.jobs()["universe"].run(NOW)
    assert result.ok, result.summary
    [info] = result.alerts
    assert "in: BBB/USDT, BTC/USDT" in info.text and "out: AAA/USDT (not_trading)" in info.text


# --- archive job -------------------------------------------------------------------------


def _month(w: ArchiveWorld, symbol: str, interval: str, month: str, rows: int = 24) -> str:
    start = datetime.fromisoformat(month + "-01").replace(tzinfo=UTC)
    return w.add(
        symbol, interval, "monthly", month, kline_zip(symbol, interval, month, rows, start=start)
    )


def test_archive_update_syncs_1h_for_all_and_1m_for_members(env: Env) -> None:
    _month(env.fetch, "AAAUSDT", "1h", "2024-01")
    _month(env.fetch, "BBBUSDT", "1h", "2024-01")
    _month(env.fetch, "AAAUSDT", "1m", "2024-01")
    _month(env.fetch, "BBBUSDT", "1m", "2024-01")
    job = env.jobs()["archive_update"]
    first = job.run(NOW)
    assert first.ok, first.summary
    assert env.store.symbols("1h") == ["AAAUSDT", "BBBUSDT"]
    assert env.store.symbols("1m") == []  # no universe members yet
    assert "no universe members" in first.summary
    _history(env.store)
    live = LiveInputs(trading=frozenset({"AAAUSDT"}), notices={})
    save_selection(env.store, select_universe(env.store, WEEK, _cfg().universe, _stops, live))
    second = job.run(NOW + timedelta(hours=6))
    assert second.ok, second.summary
    assert env.store.symbols("1m") == ["AAAUSDT"]


def test_archive_update_reports_refusals_as_alert(env: Env) -> None:
    _month(env.fetch, "AAAUSDT", "1h", "2024-01")
    data = kline_zip("BBBUSDT", "1h", "2024-01", 24, start=datetime(2024, 1, 1, tzinfo=UTC))
    bad = env.fetch.add(
        "BBBUSDT", "1h", "monthly", "2024-01", data, checksum=b"0" * 64 + b"  x.zip\n"
    )
    result = env.jobs()["archive_update"].run(NOW)
    assert result.ok is False
    [alert] = result.alerts
    assert alert.level == "critical" and alert.key == "research.archive_update"
    assert bad in alert.text and "refused" in alert.text
    assert env.store.months("1h", "BBBUSDT") == []
    assert env.store.months("1h", "AAAUSDT") == ["2024-01"]  # the others still synced


def test_archive_update_listing_failure_is_critical(env: Env) -> None:
    result = env.jobs()["archive_update"].run(NOW)  # the archive lists no symbols at all
    assert result.ok is False
    [alert] = result.alerts
    assert alert.level == "critical" and "listing" in alert.text


def test_failed_listing_is_logged_and_asks_for_a_retry(env: Env) -> None:
    from structlog.testing import capture_logs

    with capture_logs() as logs:
        result = env.jobs()["archive_update"].run(NOW)
    assert result.retry_soon and not result.retry_next_tick
    assert [e["event"] for e in logs] == ["archive_listing_started", "archive_listing_failed"]
    assert logs[-1]["interval"] == "1h" and logs[-1]["error"] and logs[-1]["log_level"] == "warning"


def test_failed_listing_alerts_once_per_repeat_window_until_it_works_again(env: Env) -> None:
    job = env.jobs()["archive_update"]
    half_hour = timedelta(minutes=30)
    assert len(job.run(NOW).alerts) == 1
    assert not job.run(NOW + half_hour).alerts
    assert len(job.run(NOW + env.ops_cfg.alert_repeat).alerts) == 1
    listings = dict(env.fetch.responses)
    _month(env.fetch, "AAAUSDT", "1h", "2024-01")
    works = job.run(NOW + env.ops_cfg.alert_repeat + half_hour)
    assert works.ok and not works.retry_soon
    env.fetch.responses = listings
    assert len(job.run(NOW + env.ops_cfg.alert_repeat + 2 * half_hour).alerts) == 1


def test_archive_update_stops_at_the_budget(env: Env) -> None:
    _month(env.fetch, "AAAUSDT", "1h", "2024-01")
    md = env.ops_cfg.marketdata.model_copy(update={"budget_bytes": 10})
    tight = env.ops_cfg.model_copy(update={"marketdata": md})
    result = env.jobs(tight)["archive_update"].run(NOW)
    assert result.ok is False
    [alert] = result.alerts
    assert alert.level == "critical" and "budget" in alert.text
    assert env.store.symbols("1h") == []


def test_archive_update_symbol_error_is_reported(env: Env) -> None:
    _month(env.fetch, "AAAUSDT", "1h", "2024-01")
    _month(env.fetch, "BBBUSDT", "1h", "2024-01")
    from trading_system.research.data.archive import listing_url

    del env.fetch.responses[listing_url("data/spot/monthly/klines/BBBUSDT/1h/", delimiter=False)]
    result = env.jobs()["archive_update"].run(NOW)
    assert result.ok is False
    [alert] = result.alerts
    assert "BBBUSDT" in alert.text
    assert env.store.months("1h", "AAAUSDT") == ["2024-01"]


def test_research_scheduler_does_not_report_a_long_job_as_a_resume(env: Env) -> None:
    """archive_update can run for hours; the next tick must not warn "PC asleep"."""
    _history(env.store)
    clock = {"now": NOW}

    def slow(now: datetime) -> JobResult:
        clock["now"] = now + timedelta(hours=2)  # the job took two hours
        return JobResult(True, "slow")

    sched = build_research_scheduler(
        _cfg(),
        env.ops_cfg,
        env.store,
        env.ledger,
        env.fetch,
        _announcements,
        _stops,
        env.reports,
        env.alerts.append,
    )
    sched._jobs = [Job("slow", Every(timedelta(days=9)), slow)]  # noqa: SLF001
    sched.tick(NOW)
    sched.tick(clock["now"])
    assert env.alerts == [] and env.ledger.latest_event(["ops.resumed"]) is None


def test_universe_job_warns_once_when_archive_is_over_a_day_late(env: Env) -> None:
    _history(env.store, end=WEEK - timedelta(hours=3))
    universe = env.jobs()["universe"]
    early = universe.run(NOW)  # 4 h into the week: just waiting
    assert early.ok is False and not early.alerts
    late = NOW + timedelta(hours=21)  # 25 h into the week
    first = universe.run(late)
    [warn] = first.alerts
    assert first.ok is False and warn.level == "warning" and "2024-01-08" in warn.text
    again = universe.run(late + timedelta(minutes=30))
    assert again.ok is False and not again.alerts  # within the repeat window
    repeat = env.ops_cfg.alert_repeat
    assert [a.level for a in universe.run(late + repeat + timedelta(minutes=1)).alerts] == [
        "warning"
    ]


def test_universe_info_alert_gives_the_host_report_path(env: Env) -> None:
    _history(env.store)
    result = env.jobs()["universe"].run(NOW)
    [info] = result.alerts
    assert "./reports/universe/2024-01-08.md" in info.text
    assert str(env.reports) not in info.text


# --- final review: store lock, one disk walk per run, stragglers ---------------------------


def test_archive_update_is_busy_while_the_store_is_locked(env: Env) -> None:
    _month(env.fetch, "AAAUSDT", "1h", "2024-01")
    with env.store.lock():  # a manual `research data sync` holds the lock
        result = env.jobs()["archive_update"].run(NOW)
    assert result.ok is False and "busy" in result.summary and not result.alerts
    assert result.retry_next_tick and env.store.symbols("1h") == []
    assert env.jobs()["archive_update"].run(NOW + timedelta(minutes=1)).ok  # the next tick


def test_universe_job_is_busy_while_the_store_is_locked(env: Env) -> None:
    _history(env.store)
    with env.store.lock():
        result = env.jobs()["universe"].run(NOW)
    assert result.ok is False and "busy" in result.summary and not result.alerts
    assert result.retry_next_tick
    assert not (env.root / "universe").exists() and EXCHANGE_INFO_URL not in env.fetch.calls
    assert env.jobs()["universe"].run(NOW + timedelta(minutes=1)).ok


def test_archive_update_walks_the_store_once_per_run(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trading_system.ops import disk

    for month in ("2024-01", "2024-02", "2024-03"):
        _month(env.fetch, "AAAUSDT", "1h", month)
    walks: list[Path] = []
    real = disk.usage_bytes

    def counting(root: Path) -> int:
        walks.append(root)
        return real(root)

    monkeypatch.setattr(disk, "usage_bytes", counting)
    result = env.jobs()["archive_update"].run(NOW)
    assert result.ok, result.summary
    assert env.store.months("1h", "AAAUSDT") == ["2024-01", "2024-02", "2024-03"]
    assert walks == [env.root]


def test_archive_update_logs_progress(env: Env) -> None:
    from structlog.testing import capture_logs

    _month(env.fetch, "AAAUSDT", "1h", "2024-01")
    with capture_logs() as logs:
        env.jobs()["archive_update"].run(NOW)
    events = [(e["event"], e["interval"]) for e in logs]
    assert events == [
        ("archive_listing_started", "1h"),
        ("archive_sync_started", "1h"),
        ("archive_sync_finished", "1h"),
    ]
    assert logs[-1]["downloaded"] == 1 and logs[-1]["symbols"] == 1


def test_waiting_text_names_missing_archive_file(env: Env) -> None:
    _history(env.store, end=WEEK - timedelta(hours=3))
    result = env.jobs()["universe"].run(NOW)
    assert "no ingested archive file for 2024-01-07" in result.summary
    assert "complete 1h day" not in result.summary


def test_universe_job_selects_after_24h_with_stragglers_in_the_report(env: Env) -> None:
    for i in range(19):
        put_hourly(env.store, f"S{i:02d}USDT", START, WEEK)
        mark_ingested(env.store, [f"S{i:02d}USDT"])
    put_hourly(env.store, "LATEUSDT", START, WEEK - timedelta(hours=5))
    symbols = [f"S{i:02d}USDT" for i in range(19)] + ["LATEUSDT"]
    info = {"symbols": [{"symbol": s, "status": "TRADING"} for s in symbols]}
    env.fetch.responses[EXCHANGE_INFO_URL] = json.dumps(info).encode()
    universe = env.jobs()["universe"]
    waiting = universe.run(NOW)
    assert waiting.ok is False and "LATEUSDT" in waiting.summary
    done = universe.run(WEEK + timedelta(hours=25))
    assert done.ok, done.summary
    r = json.loads((env.reports / "2024-01-08.json").read_text())
    assert r["archive_stragglers"] == ["LATEUSDT"]
    assert "LATE/USDT" in (env.reports / "2024-01-08.md").read_text()


# --- governance job ----------------------------------------------------------------------

GOV_NOW = datetime(2025, 9, 1, 7, tzinfo=UTC)
ALLOWED = ["BTC/USDT", "ETH/USDT"]  # the pair allowlist the governance job is given
TREND = "trend-pullback"
BREAKOUT = "vol-breakout"
PATH = (
    StrategyStatus.SCREENED,
    StrategyStatus.CONFIRMED,
    StrategyStatus.PAPER,
    StrategyStatus.SUSPENDED,
)


def _to_status(ledger: Ledger, key: str, status: StrategyStatus) -> StrategyDefinition:
    """``key`` recorded from the registry and moved up to ``status``, an hour per step (by the
    rules: an owner suspension would be held against reinstatement)."""
    item = load_registry(ROOT / "config" / "strategies", START)[key]
    ledger.record(item.config_version)
    row = ledger.record(item.definition)
    for hours, to in enumerate(PATH[: PATH.index(status) + 1], 1):
        row = apply_transition(
            ledger,
            row,
            to,
            trigger="rules",
            rule="test.rule",
            reason="test",
            evidence={},
            stamp=RuleStamp(None, False, None),
            event_kind="strategy.changed",
            now=START + timedelta(hours=hours),
        )[0]
    return row


class Evidence:
    """Fake evidence producers that record what the real ones would."""

    def __init__(self, ledger: Ledger) -> None:
        anchor_end(ledger, GOV_NOW)
        self.ledger = ledger
        self.calls: list[tuple[str, str]] = []

    def _record(
        self, kind: Literal["one_slot_reference", "forward_test"], key: str, now: datetime
    ) -> GovernanceEvidence:
        self.calls.append((kind, key))
        row = self.ledger.latest(StrategyDefinition, strategy_key=key)
        assert row is not None
        start = START
        if kind == "forward_test":
            start = suspension_time(self.ledger, key)[1]
        return self.ledger.record(
            GovernanceEvidence(
                recorded_at=now,
                kind=kind,
                spec_hash=identity(self.ledger, row),
                strategy_key=key,
                version=row.version,
                data_from=start,
                data_to=now,
                costs={},
                pairs=list(ALLOWED),
                trades=[],
                trades_sha256=trades_digest([]),
                engine_version=REFERENCE_ENGINE,
            )
        )

    def reference(self, key: str, now: datetime) -> GovernanceEvidence:
        return self._record("one_slot_reference", key, now)

    def forward(self, key: str, now: datetime) -> GovernanceEvidence:
        return self._record("forward_test", key, now)

    def parity(self, key: str, now: datetime) -> ParityCheck:
        self.calls.append(("parity", key))
        row = self.ledger.latest(StrategyDefinition, strategy_key=key)
        assert row is not None
        return self.ledger.record(
            ParityCheck(
                recorded_at=now,
                spec_hash=identity(self.ledger, row),
                strategy_key=key,
                version=row.version,
                data_from=START,
                data_to=in_sample_end(self.ledger, now),
                passed=True,
                metrics={"pairs": list(ALLOWED)},  # the CLI default: the full allowlist
                report_path="r.json",
                report_sha256="0" * 64,
            )
        )

    def job(self, *keys: str, every_days: int = 7) -> Callable[[datetime], JobResult]:
        return governance_job(
            self.ledger,
            lambda: list(keys),
            self.reference,
            self.forward,
            self.parity,
            every_days,
            allowlist=lambda: ALLOWED,
        )


def test_job_records_missing_reference_for_confirmed_and_paper(ledger: Ledger) -> None:
    _to_status(ledger, TREND, StrategyStatus.CONFIRMED)
    _to_status(ledger, BREAKOUT, StrategyStatus.PAPER)
    ev = Evidence(ledger)
    job = ev.job(TREND, BREAKOUT, "never-recorded")
    result = job(GOV_NOW)
    assert result.ok and not result.alerts, result.summary
    assert ev.calls == [
        ("one_slot_reference", TREND),
        ("one_slot_reference", BREAKOUT),
        ("parity", BREAKOUT),
    ]
    assert job(GOV_NOW + timedelta(days=1)).ok
    assert len(ev.calls) == 3  # all there: nothing computed again


def test_job_ignores_draft(ledger: Ledger) -> None:
    item = load_registry(ROOT / "config" / "strategies", START)[TREND]
    ledger.record(item.config_version)
    ledger.record(item.definition)  # DRAFT
    ev = Evidence(ledger)
    assert ev.job(TREND)(GOV_NOW).ok and ev.calls == []


def test_job_records_full_parity_for_screened_once(ledger: Ledger) -> None:
    """Final review F6: a SCREENED strategy without a full-allowlist parity check gets one,
    so autonomous promotion does not stall at SCREENED; a narrowed check does not count."""
    row = _to_status(ledger, TREND, StrategyStatus.SCREENED)
    ev = Evidence(ledger)
    ledger.record(  # a manual check over one pair only
        ParityCheck(
            recorded_at=GOV_NOW - timedelta(days=1),
            spec_hash=identity(ledger, row),
            strategy_key=TREND,
            version=row.version,
            data_from=START,
            data_to=in_sample_end(ledger, GOV_NOW),
            passed=True,
            metrics={"pairs": ["BTC/USDT"]},
            report_path="r.json",
            report_sha256="0" * 64,
        )
    )
    ev.calls.clear()
    job = ev.job(TREND)
    assert job(GOV_NOW).ok and ev.calls == [("parity", TREND)]
    assert job(GOV_NOW + timedelta(days=200)).ok  # a full check exists: none again
    assert ev.calls == [("parity", TREND)]
    assert row.status is StrategyStatus.SCREENED


def test_job_records_reference_for_suspended(ledger: Ledger) -> None:
    """Final review F6: a SUSPENDED strategy without a reference gets one (reinstatement
    needs it), besides its forward test."""
    _to_status(ledger, TREND, StrategyStatus.SUSPENDED)
    ev = Evidence(ledger)
    job = ev.job(TREND)
    assert job(GOV_NOW).ok
    assert ev.calls == [("one_slot_reference", TREND), ("forward_test", TREND)]
    ev.calls.clear()
    assert job(GOV_NOW + timedelta(days=1)).ok and ev.calls == []


def test_job_replaces_a_reference_of_another_provenance(ledger: Ledger) -> None:
    """A reference of another engine or pair set is not usable for promotion or
    reinstatement (final review F3): the job computes a current one."""
    _to_status(ledger, TREND, StrategyStatus.CONFIRMED)
    ev = Evidence(ledger)
    stale = ev.reference(TREND, GOV_NOW - timedelta(days=1))
    newer = GOV_NOW - timedelta(hours=12)
    ledger.record(
        stale.model_copy(update={"id": uuid.uuid4(), "engine_version": "old", "recorded_at": newer})
    )
    ev.calls.clear()
    assert ev.job(TREND)(GOV_NOW).ok and ev.calls == [("one_slot_reference", TREND)]


def test_job_reruns_parity_after_quarter_roll(ledger: Ledger) -> None:
    _to_status(ledger, TREND, StrategyStatus.PAPER)
    ev = Evidence(ledger)
    job = ev.job(TREND)
    job(GOV_NOW)
    later = GOV_NOW + timedelta(days=100)
    assert in_sample_end(ledger, later) > in_sample_end(ledger, GOV_NOW)
    job(later)
    job(later + timedelta(days=1))
    assert [c for c in ev.calls if c[0] == "parity"] == [("parity", TREND)] * 2


def test_job_runs_forward_weekly_while_suspended(ledger: Ledger) -> None:
    _to_status(ledger, TREND, StrategyStatus.SUSPENDED)
    ev = Evidence(ledger)
    job = ev.job(TREND)
    ran = []
    # a few seconds earlier in the day on day 7 than on day 0 still counts as a week
    for day, seconds in ((0, 30), (3, 0), (7, 5)):
        ev.calls.clear()
        assert job(GOV_NOW + timedelta(days=day, seconds=seconds)).ok
        ran.append(list(ev.calls))
    first = [("one_slot_reference", TREND), ("forward_test", TREND)]
    assert ran == [first, [], [("forward_test", TREND)]]


def test_job_runs_forward_again_after_a_new_suspension(ledger: Ledger) -> None:
    row = _to_status(ledger, TREND, StrategyStatus.SUSPENDED)
    ev = Evidence(ledger)
    job = ev.job(TREND)
    job(GOV_NOW)
    for hours, to in enumerate((StrategyStatus.PAPER, StrategyStatus.SUSPENDED), 1):
        row = apply_transition(
            ledger,
            row,
            to,
            trigger="owner",
            rule="test.rule",
            reason="test",
            evidence={},
            stamp=RuleStamp(None, False, None),
            event_kind="strategy.changed",
            now=GOV_NOW + timedelta(hours=hours),
        )[0]
    ev.calls.clear()
    job(GOV_NOW + timedelta(days=1))
    assert ev.calls == [("forward_test", TREND)]


def test_job_never_writes_status(ledger: Ledger) -> None:
    # one live strategy at a time: BREAKOUT passes through PAPER before TREND enters it
    _to_status(ledger, BREAKOUT, StrategyStatus.SUSPENDED)
    _to_status(ledger, TREND, StrategyStatus.PAPER)
    ev = Evidence(ledger)

    def rows() -> tuple[int, int]:
        return (
            len(ledger.recorded_since(StrategyDefinition, START)),
            len(ledger.recorded_since(StrategyTransition, START)),
        )

    before = rows()
    assert ev.job(TREND, BREAKOUT)(GOV_NOW).ok and ev.calls
    assert rows() == before


def test_refusals_are_notes(ledger: Ledger) -> None:
    _to_status(ledger, TREND, StrategyStatus.PAPER)
    _to_status(ledger, BREAKOUT, StrategyStatus.CONFIRMED)

    def refuse(key: str, now: datetime) -> GovernanceEvidence:
        raise EvidenceRefused(f"{key} has 3 trades")

    def no_window(key: str, now: datetime) -> ParityCheck:
        raise ScreenRefused("no holdout anchor recorded yet")

    anchor_end(ledger, GOV_NOW)
    keys = lambda: [TREND, BREAKOUT]  # noqa: E731
    result = governance_job(ledger, keys, refuse, refuse, no_window, 7, allowlist=lambda: ALLOWED)(
        GOV_NOW
    )
    assert result.ok and not result.alerts
    for text in (f"{TREND} has 3 trades", f"{BREAKOUT} has 3 trades", "no holdout anchor"):
        assert text in result.summary


def test_a_failure_warns_and_the_rest_still_runs(ledger: Ledger) -> None:
    _to_status(ledger, TREND, StrategyStatus.PAPER)
    _to_status(ledger, BREAKOUT, StrategyStatus.CONFIRMED)
    ev = Evidence(ledger)

    def broken(key: str, now: datetime) -> GovernanceEvidence:
        if key == TREND:
            raise OSError("disk gone")
        return ev.reference(key, now)

    keys = lambda: [TREND, BREAKOUT]  # noqa: E731
    job = governance_job(ledger, keys, broken, ev.forward, ev.parity, 7, allowlist=lambda: ALLOWED)
    result = job(GOV_NOW)
    assert result.ok is False
    [alert] = result.alerts
    assert alert.level == "warning" and alert.key == "research.governance"
    assert f"{TREND} reference: OSError: disk gone" in alert.text
    assert ev.calls == [("parity", TREND), ("one_slot_reference", BREAKOUT)]


def test_an_unreadable_registry_warns(ledger: Ledger) -> None:
    ev = Evidence(ledger)

    def keys() -> list[str]:
        raise ValueError("bad strategy file")

    job = governance_job(
        ledger, keys, ev.reference, ev.forward, ev.parity, 7, allowlist=lambda: ALLOWED
    )
    result = job(GOV_NOW)
    assert result.ok is False and [a.key for a in result.alerts] == ["research.governance"]


def test_research_jobs_include_governance_last(env: Env) -> None:
    jobs = research_jobs(
        _cfg(),
        env.ops_cfg,
        env.store,
        env.ledger,
        env.fetch,
        _announcements,
        _stops,
        env.reports,
        inbox=lambda _now: JobResult(True, "inbox"),
        governance=lambda _now: JobResult(True, "governance"),
    )
    assert [j.name for j in jobs] == ["archive_update", "universe", "inbox", "governance"]
    assert jobs[-1].schedule == _cfg().schedules["governance"]


def test_under_store_lock_is_busy_while_locked(env: Env) -> None:
    job = under_store_lock(env.store, lambda _now: JobResult(True, "ran"))
    with env.store.lock():
        busy = job(GOV_NOW)
    assert busy.ok is False and busy.retry_next_tick and not busy.alerts
    assert job(GOV_NOW).summary == "ran"


# --- models job ----------------------------------------------------------------------------


class Trainer:
    """A fake ladder trainer that records the adoption the real one would."""

    def __init__(self, ledger: Ledger) -> None:
        anchor_end(ledger, GOV_NOW)
        self.ledger = ledger
        self.calls: list[str] = []

    def __call__(self, key: str, now: datetime) -> LadderResult:
        self.calls.append(key)
        row = self.ledger.latest(StrategyDefinition, strategy_key=key)
        assert row is not None
        adoption = self.adopt(key, identity(self.ledger, row), in_sample_end(self.ledger, now), now)
        return LadderResult(adoption=adoption, artefacts={})

    def adopt(self, key: str, spec: str, end: datetime, now: datetime) -> ModelAdoption:
        test_from = end - timedelta(days=1)
        fold = {
            "fold": 1,
            "train_to": (test_from - timedelta(hours=48)).isoformat(),
            "test_from": test_from.isoformat(),
            "test_to": end.isoformat(),
            "trades": [],
        }
        folds: list[dict[str, Any]] = [fold]
        return self.ledger.record(
            ModelAdoption(
                recorded_at=now,
                ladder_id=uuid.uuid4(),
                strategy_key=key,
                spec_hash=spec,
                use="trade_filter",
                data_from=START,
                data_to=end,
                embargo_hours=48,
                folds=folds,
                trades_sha256=folds_digest(folds),
                model_version_ids={"linear": str(uuid.uuid4())},
            )
        )

    def job(self, *keys: str) -> Callable[[datetime], JobResult]:
        return models_job(self.ledger, lambda: list(keys), self)


@pytest.mark.parametrize("status", [StrategyStatus.CONFIRMED, StrategyStatus.PAPER])
def test_models_job_trains_confirmed_and_paper_once_per_window(
    ledger: Ledger, status: StrategyStatus
) -> None:
    _to_status(ledger, TREND, status)
    trainer = Trainer(ledger)
    job = trainer.job(TREND, "never-recorded")
    result = job(GOV_NOW)
    assert result.ok and not result.alerts, result.summary
    assert trainer.calls == [TREND] and TREND in result.summary
    assert job(GOV_NOW + timedelta(days=1)).ok and trainer.calls == [TREND]
    later = GOV_NOW + timedelta(days=100)
    assert in_sample_end(ledger, later) > in_sample_end(ledger, GOV_NOW)
    assert job(later).ok and trainer.calls == [TREND, TREND]  # a new in-sample window


def test_models_job_trains_legacy_validated(ledger: Ledger) -> None:
    row = _to_status(ledger, TREND, StrategyStatus.SCREENED)
    ledger.record(
        row.model_copy(
            update={
                "id": uuid.uuid4(),
                "status": StrategyStatus.VALIDATED,
                "recorded_at": GOV_NOW - timedelta(days=1),
            }
        )
    )
    trainer = Trainer(ledger)
    assert trainer.job(TREND)(GOV_NOW).ok and trainer.calls == [TREND]


@pytest.mark.parametrize("status", [None, StrategyStatus.SCREENED, StrategyStatus.SUSPENDED])
def test_models_job_skips_draft_and_suspended(
    ledger: Ledger, status: StrategyStatus | None
) -> None:
    if status is None:  # DRAFT: as recorded from the registry
        item = load_registry(ROOT / "config" / "strategies", START)[TREND]
        ledger.record(item.config_version)
        ledger.record(item.definition)
    else:
        _to_status(ledger, TREND, status)
    trainer = Trainer(ledger)
    assert trainer.job(TREND)(GOV_NOW).ok and trainer.calls == []


def test_models_job_ignores_adoptions_of_another_window_or_spec(ledger: Ledger) -> None:
    row = _to_status(ledger, TREND, StrategyStatus.PAPER)
    trainer = Trainer(ledger)
    spec, end = identity(ledger, row), in_sample_end(ledger, GOV_NOW)
    trainer.adopt(TREND, spec, end - timedelta(days=7), GOV_NOW - timedelta(days=3))
    trainer.adopt(TREND, "e" * 64, end, GOV_NOW - timedelta(days=2))
    assert trainer.job(TREND)(GOV_NOW).ok and trainer.calls == [TREND]


def test_models_job_never_writes_status(ledger: Ledger) -> None:
    _to_status(ledger, TREND, StrategyStatus.PAPER)
    trainer = Trainer(ledger)

    def rows() -> tuple[int, int, int]:
        return (
            len(ledger.recorded_since(StrategyDefinition, START)),
            len(ledger.recorded_since(StrategyTransition, START)),
            len(ledger.recorded_since(ModelTransition, START)),
        )

    before = rows()
    assert trainer.job(TREND)(GOV_NOW).ok and trainer.calls
    assert rows() == before


@pytest.mark.parametrize("refusal", [LadderRefused, EvidenceRefused, ScreenRefused])
def test_models_refusals_are_notes(ledger: Ledger, refusal: type[Exception]) -> None:
    _to_status(ledger, TREND, StrategyStatus.PAPER)
    anchor_end(ledger, GOV_NOW)

    def refuse(key: str, now: datetime) -> LadderResult:
        raise refusal(f"{key} has 3 trades")

    result = models_job(ledger, lambda: [TREND], refuse)(GOV_NOW)
    assert result.ok and not result.alerts
    assert f"{TREND} has 3 trades" in result.summary


def test_models_job_without_holdout_anchor_is_a_note(ledger: Ledger) -> None:
    _to_status(ledger, TREND, StrategyStatus.PAPER)
    calls: list[str] = []

    def train(key: str, now: datetime) -> LadderResult:
        calls.append(key)
        raise AssertionError("trained without an in-sample end")

    result = models_job(ledger, lambda: [TREND], train)(GOV_NOW)
    assert result.ok and not result.alerts and calls == []
    assert "anchor" in result.summary


def test_a_models_failure_warns_and_the_rest_still_runs(ledger: Ledger) -> None:
    _to_status(ledger, TREND, StrategyStatus.PAPER)
    _to_status(ledger, BREAKOUT, StrategyStatus.CONFIRMED)
    trainer = Trainer(ledger)

    def broken(key: str, now: datetime) -> LadderResult:
        if key == TREND:
            raise OSError("disk gone")
        return trainer(key, now)

    result = models_job(ledger, lambda: [TREND, BREAKOUT], broken)(GOV_NOW)
    assert result.ok is False
    [alert] = result.alerts
    assert alert.level == "warning" and alert.key == "research.models"
    assert f"{TREND}: OSError: disk gone" in alert.text
    assert trainer.calls == [BREAKOUT]


def test_an_unreadable_registry_warns_for_models(ledger: Ledger) -> None:
    def keys() -> list[str]:
        raise ValueError("bad strategy file")

    result = models_job(ledger, keys, Trainer(ledger))(GOV_NOW)
    assert result.ok is False and [a.key for a in result.alerts] == ["research.models"]


def test_research_jobs_include_models_last(env: Env) -> None:
    jobs = research_jobs(
        _cfg(),
        env.ops_cfg,
        env.store,
        env.ledger,
        env.fetch,
        _announcements,
        _stops,
        env.reports,
        inbox=lambda _now: JobResult(True, "inbox"),
        governance=lambda _now: JobResult(True, "governance"),
        models=lambda _now: JobResult(True, "models"),
    )
    names = ["archive_update", "universe", "inbox", "governance", "models"]
    assert [j.name for j in jobs] == names
    assert jobs[-1].schedule == _cfg().schedules["models"]
