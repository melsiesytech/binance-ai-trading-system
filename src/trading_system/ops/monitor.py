"""Health checks for the running system. Every check returns a level and a plain-English
detail for the owner; a check that crashes is reported as critical, never raised.

What "critical" means here: new entries are blocked or the system is not running as it
should. "warning": worth knowing (an owner-set stop, an old backup, coverage ending soon)."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy import Engine, text

from trading_system.config.safety import SafetySettings
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.intelligence.fundamentals import load_sources
from trading_system.monitoring.health import check_health
from trading_system.ops.alerts import CheckState
from trading_system.ops.capture import capture_state
from trading_system.ops.config import OpsConfig
from trading_system.ops.disk import disk_state, usage_bytes
from trading_system.persistence.ledger import Ledger
from trading_system.risk import controls

BACKUP_KINDS = {"ledger": "ledger-*.dump", "freqtrade": "freqtrade-*.sqlite"}


@dataclass(frozen=True)
class OpsPaths:
    fundamentals_dir: Path
    announcements_cache: Path
    backups_dir: Path
    marketdata_dir: Path = Path("user_data/marketdata")


def default_ping(url: str) -> bool:  # pragma: no cover - network
    with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310 - local http only
        return bool(json.loads(resp.read().decode()).get("status") == "pong")


def _ok(detail: str = "") -> CheckState:
    return CheckState("ok", detail)


def _hours(td: object) -> str:
    return f"{td.total_seconds() / 3600:.1f} h"  # type: ignore[attr-defined]


class HealthMonitor:
    def __init__(
        self,
        cfg: OpsConfig,
        engine: Engine,
        ledger: Ledger,
        paths: OpsPaths,
        safety: SafetySettings,
        ping: Callable[[str], bool] = default_ping,
    ) -> None:
        self._cfg = cfg
        self._engine = engine
        self._ledger = ledger
        self._paths = paths
        self._safety = safety
        self._ping = ping
        self._failed_pings = 0

    def check(self, now: datetime) -> dict[str, CheckState]:
        checks: dict[str, Callable[[datetime], CheckState]] = {
            "health.bot": self._bot,
            "health.decisions": self._decisions,
            "health.state": self._state,
            "health.announcements": self._announcements,
            "health.unlocks": self._unlocks,
            "health.macro": self._macro,
            "health.emergency_stop": self._emergency_stop,
            "health.breaker": self._breaker,
            "health.backups": self._backups,
            "health.disk": self._disk,
            "health.capture": self._capture,
        }
        out = self._database()
        try:
            out["health.db_role"] = self._db_role()
        except Exception as exc:
            out["health.db_role"] = CheckState("critical", f"check failed: {type(exc).__name__}")
        for key, fn in checks.items():
            try:
                out[key] = fn(now)
            except Exception as exc:
                out[key] = CheckState("critical", f"check failed: {type(exc).__name__}")
        return out

    def _db_role(self) -> CheckState:
        """D-24: the bot and ops must run as the add-and-read app role. A role that can
        change ledger rows (the owner or a superuser) is flagged as critical."""
        if self._engine.dialect.name != "postgresql":
            return _ok("sqlite (no roles)")
        with self._engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT has_table_privilege(current_user, 'system_events', 'UPDATE'), "
                    "(SELECT rolsuper FROM pg_roles WHERE rolname = current_user)"
                )
            ).one()
        if row[0] or row[1]:
            return CheckState(
                "critical",
                "connected as a database role that can change ledger rows (D-24): set "
                "DATABASE_URL to the trading_app user (docker compose builds it from "
                "POSTGRES_APP_PASSWORD) and restart.",
            )
        return _ok()

    def _database(self) -> dict[str, CheckState]:
        report = check_health(self._engine, self._safety)
        db, schema = report.checks.get("database", "?"), report.checks.get("schema", "?")
        return {
            "health.database": _ok()
            if db == "ok"
            else CheckState("critical", f"ledger database: {db}. No entries until it is back."),
            "health.schema": _ok()
            if schema == "ok"
            else CheckState("critical", f"ledger schema {schema}: run the migrate service."),
        }

    def _bot(self, now: datetime) -> CheckState:
        try:
            alive = self._ping(self._cfg.health.freqtrade_ping_url)
        except Exception:
            alive = False
        self._failed_pings = 0 if alive else self._failed_pings + 1
        if self._failed_pings >= self._cfg.health.bot_down_after_failed_pings:
            return CheckState(
                "critical",
                f"Freqtrade has not answered {self._failed_pings} health checks in a row. "
                "Check Docker Desktop is running.",
            )
        return _ok()

    def _latest_snapshot(self) -> PortfolioSnapshot | None:
        return self._ledger.latest(PortfolioSnapshot)

    def _decisions(self, now: datetime) -> CheckState:
        s = self._latest_snapshot()
        if s is None:
            return CheckState("warning", "no portfolio snapshot recorded yet")
        age = now - s.recorded_at
        if age > self._cfg.health.snapshot_max_age:
            return CheckState(
                "critical", f"the bot has not measured the portfolio for {_hours(age)}."
            )
        return _ok()

    def _state(self, now: datetime) -> CheckState:
        s = self._latest_snapshot()
        if s is not None and not s.state_consistent:
            return CheckState(
                "critical", "ledger and Freqtrade disagree about the wallet: entries blocked."
            )
        return _ok()

    def _source_age(self, path: Path, max_age: object, now: datetime, what: str) -> CheckState:
        if not path.is_file():
            return CheckState("critical", f"{what} missing: entries blocked.")
        (src,) = load_sources([path])
        age = now - src.reviewed_at
        if age > max_age:  # type: ignore[operator]
            return CheckState("critical", f"{what} is {_hours(age)} old: entries blocked.")
        return _ok()

    def _announcements(self, now: datetime) -> CheckState:
        return self._source_age(
            self._paths.announcements_cache,
            self._cfg.health.announcements_max_age,
            now,
            "delisting announcements cache",
        )

    def _unlocks(self, now: datetime) -> CheckState:
        return self._source_age(
            self._paths.fundamentals_dir / "token-unlocks.yaml",
            self._cfg.health.unlocks_max_age,
            now,
            "token-unlocks.yaml (review weekly)",
        )

    def _macro(self, now: datetime) -> CheckState:
        (src,) = load_sources([self._paths.fundamentals_dir / "macro.yaml"])
        until = src.covers_until
        if until is None:
            return _ok()
        if now > until:
            return CheckState("critical", "macro calendar has ended: entries blocked.")
        if until - now < self._cfg.health.macro_coverage_warn:
            return CheckState(
                "warning", f"macro calendar ends {until:%Y-%m-%d}: add next year's dates."
            )
        return _ok()

    def _emergency_stop(self, now: datetime) -> CheckState:
        if controls.emergency_stop_active(self._ledger):
            return CheckState("warning", "emergency stop is on (set by you): no new entries.")
        return _ok()

    def _breaker(self, now: datetime) -> CheckState:
        if controls.breaker_latched(self._ledger):
            return CheckState(
                "critical", "drawdown breaker tripped: no new entries until you reset it."
            )
        return _ok()

    def _disk(self, now: datetime) -> CheckState:
        md = self._cfg.marketdata
        return disk_state(
            usage_bytes(self._paths.marketdata_dir), md.budget_bytes, md.warn_fraction
        )

    def _capture(self, now: datetime) -> CheckState:
        """The capture sidecar's status file (read-only volume); unreadable is critical."""
        path = self._paths.marketdata_dir / "capture" / "status.json"
        status = json.loads(path.read_text()) if path.is_file() else None
        return capture_state(status, now, self._cfg)

    def _backups(self, now: datetime) -> CheckState:
        problems = []
        for kind, pattern in BACKUP_KINDS.items():
            files = sorted(self._paths.backups_dir.glob(pattern))
            if not files:
                problems.append(f"no {kind} backup")
                continue
            newest = max(f.stat().st_mtime for f in files)
            age = now - datetime.fromtimestamp(newest, now.tzinfo)
            if age > self._cfg.health.backup_max_age:
                problems.append(f"{kind} backup {_hours(age)} old")
        return CheckState("warning", "; ".join(problems)) if problems else _ok()
