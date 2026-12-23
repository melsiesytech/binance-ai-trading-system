"""Single-process scheduler for the ops service.

Daily jobs record each run as an ``ops.job.<name>`` system event, so a restart never runs
one twice, and after a gap (a sleeping PC) an overdue job runs once, not once per missed
day. Interval jobs keep their last run in memory. A failed daily job (it raised or
reported not ok) is alerted and retried every ``retry_after`` until it succeeds; a job that
reports ``retry_next_tick`` (busy) is logged, not recorded, and runs again next tick; an
interval job that reports ``retry_soon`` runs again after ``retry_after``. The loop
never stops on a job error, and never on a ledger error either: while the ledger is down,
daily jobs wait (their last run is unknown) and interval jobs such as health keep running,
so the owner is told the database is down."""

from __future__ import annotations

import time as _time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import structlog

from trading_system.domain.events import SystemEvent
from trading_system.ops.alerts import Alert
from trading_system.ops.config import Daily, Schedule
from trading_system.persistence.ledger import Ledger

_log = structlog.get_logger("ops.scheduler")
SUMMARY_MAX = 300
RESUME_FACTOR = 3


@dataclass(frozen=True)
class JobResult:
    ok: bool
    summary: str
    alerts: Sequence[Alert] = field(default_factory=tuple)
    retry_next_tick: bool = False
    """The job could not start (a research job found the store lock held): it is logged,
    not recorded as run, and runs again on the next tick."""
    retry_soon: bool = False
    """The run could not do its work for a passing reason (the network): an interval job runs
    again after the scheduler's ``retry_after`` instead of its whole interval."""


@dataclass(frozen=True)
class Job:
    name: str
    schedule: Schedule
    run: Callable[[datetime], JobResult]


class Scheduler:
    def __init__(
        self,
        jobs: Sequence[Job],
        ledger: Ledger,
        notify: Callable[[Alert], object],
        tick: timedelta = timedelta(minutes=1),
        retry_after: timedelta = timedelta(minutes=30),
        detect_resume: bool = True,
    ) -> None:
        self._jobs = list(jobs)
        self._ledger = ledger
        self._notify = notify
        self._tick = tick
        self._retry = retry_after
        self._detect_resume = detect_resume  # off where one job may outlast several ticks
        self._memory: dict[str, datetime] = {}
        self._retry_soon: set[str] = set()
        self._last_tick: datetime | None = None

    def _record(self, event: SystemEvent) -> None:
        try:
            self._ledger.record(event)
        except Exception as exc:  # the ledger is down: health reports it; keep running
            _log.error("ops_record_failed", kind=event.kind, error=type(exc).__name__)

    def _due(self, job: Job, now: datetime) -> bool:
        if not isinstance(job.schedule, Daily):
            last = self._memory.get(job.name)
            if last is not None and job.name in self._retry_soon and now - last >= self._retry:
                return True
            return job.schedule.due(now, last)
        try:
            ev = self._ledger.latest_event([f"ops.job.{job.name}"])
        except Exception:
            return False  # last run unknown: wait rather than run twice
        if ev is None:
            return True
        if ev.payload.get("ok") is False and now - ev.recorded_at >= self._retry:
            return True
        return job.schedule.due(now, ev.recorded_at)

    def _resumed(self, now: datetime) -> None:
        last, self._last_tick = self._last_tick, now
        if last is None or now - last <= RESUME_FACTOR * self._tick:
            return
        gap = int((now - last).total_seconds())
        self._record(SystemEvent(recorded_at=now, kind="ops.resumed", payload={"gap_seconds": gap}))
        hours = gap / 3600
        self._notify(
            Alert(
                "warning",
                "ops.resumed",
                f"Ops resumed after {hours:.1f} h without running (PC asleep or off?). "
                "Overdue jobs run now; entries stay blocked until market data is fresh.",
            )
        )

    def start(self, now: datetime) -> None:
        self._record(SystemEvent(recorded_at=now, kind="ops.started"))

    def tick(self, now: datetime) -> list[JobResult]:
        if self._detect_resume:
            self._resumed(now)
        results = []
        for job in self._jobs:
            if not self._due(job, now):
                continue
            try:
                result = job.run(now)
            except Exception as exc:  # recorded and alerted; never stops the loop
                text = f"{type(exc).__name__}: {exc}"[:SUMMARY_MAX]
                result = JobResult(
                    False,
                    text,
                    [Alert("critical", f"job.{job.name}", f"{job.name} failed: {text}")],
                )
            results.append(result)
            if result.retry_next_tick:
                _log.info("job_busy", job=job.name, summary=result.summary[:SUMMARY_MAX])
            elif isinstance(job.schedule, Daily):
                self._record(
                    SystemEvent(
                        recorded_at=now,
                        kind=f"ops.job.{job.name}",
                        payload={"ok": result.ok, "summary": result.summary[:SUMMARY_MAX]},
                    )
                )
            else:
                self._memory[job.name] = now
                if result.retry_soon:
                    self._retry_soon.add(job.name)
                else:
                    self._retry_soon.discard(job.name)
            for alert in result.alerts:
                self._notify(alert)
        return results

    def run_forever(
        self,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] = _time.sleep,
    ) -> None:  # pragma: no cover - the loop; tick() is what the tests drive
        self.start(clock())
        while True:
            self.tick(clock())
            sleep(self._tick.total_seconds())
