from pathlib import Path

from trading_system.config.safety import load_safety_settings
from trading_system.monitoring.health import HealthReport, check_health
from trading_system.persistence.db import make_engine, run_migrations


def test_healthy_after_migration(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'h.db'}"
    run_migrations(url)
    report = _check(url)
    assert report.healthy is True
    assert report.checks == {"database": "ok", "schema": "ok", "safety": "paper"}


def test_unmigrated_db_unhealthy(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'h.db'}"
    report = _check(url)
    assert report.healthy is False
    assert report.checks["schema"].startswith("behind")


def test_unreachable_db_unhealthy() -> None:
    url = "postgresql+psycopg://x:hunter2@127.0.0.1:1/none"
    report = _check(url)
    assert report.healthy is False
    assert report.checks["database"].startswith("error")
    assert "hunter2" not in str(report)


def _check(url: str) -> HealthReport:
    engine = make_engine(url)
    try:
        return check_health(engine, load_safety_settings({}))
    finally:
        engine.dispose()
