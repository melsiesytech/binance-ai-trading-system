"""Health checks. Never raises: every failure is reported as unhealthy."""

from __future__ import annotations

from dataclasses import dataclass

from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, text

from trading_system.config.safety import SafetySettings
from trading_system.persistence.db import alembic_config


@dataclass(frozen=True)
class HealthReport:
    healthy: bool
    checks: dict[str, str]


def check_health(engine: Engine, safety: SafetySettings) -> HealthReport:
    checks: dict[str, str] = {}
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            checks["database"] = "ok"
            current = MigrationContext.configure(conn).get_current_revision()
        head = ScriptDirectory.from_config(alembic_config("")).get_current_head()
        checks["schema"] = "ok" if current == head else f"behind (current={current}, head={head})"
    except Exception as exc:  # report, never raise; type name only so no URL leaks
        checks.setdefault("database", f"error: {type(exc).__name__}")
        checks.setdefault("schema", "unknown")
    checks["safety"] = safety.trading_mode
    healthy = checks["database"] == "ok" and checks["schema"] == "ok"
    return HealthReport(healthy=healthy, checks=checks)
