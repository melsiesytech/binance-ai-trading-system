"""Wires the ops jobs together for ``python -m trading_system ops run``.

Paths are relative to the working directory (``/freqtrade`` in the image): the same code
runs on the owner's PC and on a server; only ``.env`` and the compose file differ."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import Engine

from trading_system.config.safety import SafetySettings
from trading_system.intelligence.fundamentals import FundamentalsError, announcements
from trading_system.intelligence.fundamentals.view import CACHE_NAME
from trading_system.ops.alerts import Alert, Alerter
from trading_system.ops.backup import backup_job
from trading_system.ops.config import OpsConfig
from trading_system.ops.governance import GovernancePaths, governance_job, governance_view
from trading_system.ops.monitor import HealthMonitor, OpsPaths, default_ping
from trading_system.ops.report import daily_report, render_markdown, telegram_summary
from trading_system.ops.scheduler import Job, JobResult, Scheduler
from trading_system.persistence.ledger import Ledger

FREQTRADE_DB = "db/tradesv3.dryrun.sqlite"
REPORTS_ROOT = Path("reports")
"""The default reports folder (relative to the working directory), as ``validate`` uses it."""


@dataclass(frozen=True)
class Layout:
    config_dir: Path
    user_data: Path
    backups: Path
    reports: Path
    marketdata: Path
    reports_root: Path = REPORTS_ROOT
    """Where ``validate`` writes (``reports_root / "validation"``); ``reports`` is the daily
    report folder."""

    @property
    def paths(self) -> OpsPaths:
        return OpsPaths(
            fundamentals_dir=self.config_dir / "fundamentals",
            announcements_cache=self.user_data / "fundamentals" / CACHE_NAME,
            backups_dir=self.backups,
            marketdata_dir=self.marketdata,
        )


def _keys(config_dir: Path) -> list[str]:
    from trading_system.strategies.registry import load_registry

    return sorted(load_registry(config_dir / "strategies"))


def build(
    cfg: OpsConfig,
    engine: Engine,
    ledger: Ledger,
    layout: Layout,
    safety: SafetySettings,
    alerter: Alerter,
    fetch: Callable[[], Mapping[str, Any]] = announcements.fetch_latest,
    ping: Callable[[str], bool] = default_ping,
) -> Scheduler:
    monitor = HealthMonitor(cfg, engine, ledger, layout.paths, safety, ping=ping)
    last_health: dict[str, Any] = {}

    governance_paths = GovernancePaths(layout.config_dir, layout.reports_root)

    def health(now: datetime) -> JobResult:
        states = monitor.check(now)
        last_health.clear()
        last_health.update(states)
        for key, state in states.items():
            alerter.observe(key, state, now)
        bad = sorted(k for k, s in states.items() if s.level != "ok")
        return JobResult(True, "all ok" if not bad else "issues: " + ", ".join(bad))

    def refresh(now: datetime) -> JobResult:
        from trading_system.integrations.freqtrade.guard import load_allowlist

        allow = load_allowlist(layout.config_dir / "freqtrade" / "pairs.json")
        try:
            out = announcements.refresh(fetch, layout.paths.announcements_cache, allow, now)
        except FundamentalsError as exc:
            text = f"delisting refresh failed: {exc}"[:300]
            return JobResult(False, text, [Alert("critical", "job.fundamentals_refresh", text)])
        return JobResult(True, f"{len(out.observations)} notices")

    def report(now: datetime) -> JobResult:
        day = (now.astimezone(cfg.timezone) - timedelta(days=1)).date()
        keys = _keys(layout.config_dir)
        library, header = governance_view(ledger, keys, governance_paths)
        r = daily_report(
            ledger,
            day,
            cfg.timezone,
            strategy_keys=keys,
            health=last_health or monitor.check(now),
            library=library,
            governance=header,
            now=now,
        )
        layout.reports.mkdir(parents=True, exist_ok=True)
        (layout.reports / f"{day}.md").write_text(render_markdown(r))
        (layout.reports / f"{day}.json").write_text(json.dumps(r.to_json(), indent=2, default=str))
        return JobResult(True, f"report {day}", [Alert("info", "report", telegram_summary(r))])

    s = cfg.schedules
    jobs = [
        Job("health", s["health"], health),
        Job("fundamentals_refresh", s["fundamentals_refresh"], refresh),
        Job(
            "backup",
            s["backup"],
            backup_job(layout.user_data / FREQTRADE_DB, layout.backups, cfg.backup_keep),
        ),
        Job("daily_report", s["daily_report"], report),
        Job(
            "governance",
            s["governance"],
            governance_job(
                ledger,
                lambda: _keys(layout.config_dir),
                governance_paths,
                observe=alerter.observe,
            ),
        ),
    ]

    def notify(alert: Alert) -> None:
        alerter.send(alert)

    return Scheduler(jobs, ledger, notify=notify, tick=cfg.tick)
