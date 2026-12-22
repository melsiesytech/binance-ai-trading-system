"""D-24: the running bot connects as a role that can only add and read ledger rows."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from test_ledger import build_chain

from trading_system.config.safety import load_safety_settings
from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.intelligence import StrategyDefinition, transition
from trading_system.monitoring.health import check_health
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.persistence.roles import ensure_app_role

pytestmark = pytest.mark.postgres
PG_URL = os.environ.get("TEST_DATABASE_URL", "")
ROLE, PASSWORD = "trading_app_test", "app-pw-test"


@pytest.fixture
def app_url(wipe: Callable[[str], None]) -> Iterator[str]:
    if not PG_URL:
        pytest.skip("TEST_DATABASE_URL not set")
    assert "test" in (make_url(PG_URL).database or ""), "tests wipe this database"
    wipe(PG_URL)
    run_migrations(PG_URL)
    owner = make_engine(PG_URL)
    ensure_app_role(owner, ROLE, PASSWORD)
    ensure_app_role(owner, ROLE, PASSWORD)  # idempotent
    owner.dispose()
    yield (
        make_url(PG_URL).set(username=ROLE, password=PASSWORD).render_as_string(hide_password=False)
    )
    wipe(PG_URL)


def test_app_role_can_insert_governance_rows(app_url: str) -> None:
    ledger = Ledger(make_engine(app_url))
    chain = build_chain()
    for record in chain.records():
        ledger.record(record)
    for record in (chain.transition, chain.governance_evidence):
        assert ledger.get(type(record), record.id) == record
    current = chain.strategy
    stored = ledger.record_all(
        [transition(current, StrategyStatus.SUSPENDED, current.recorded_at + timedelta(1))],
        newest_check=(StrategyDefinition, {"strategy_key": current.strategy_key}, current.id),
    )
    assert stored


def test_app_role_can_insert_model_rows(app_url: str) -> None:
    ledger = Ledger(make_engine(app_url))
    chain = build_chain()
    for record in chain.records():
        ledger.record(record)
    for record in (chain.regime, chain.artefact, chain.adoption, chain.model_transition):
        assert ledger.get(type(record), record.id) == record


def test_app_role_can_insert_and_select(app_url: str) -> None:
    ledger = Ledger(make_engine(app_url))
    e = ledger.record(SystemEvent(recorded_at=datetime.now(UTC), kind="ops.test"))
    assert ledger.get(SystemEvent, e.id) is not None


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE system_events SET kind = 'x'",
        "DELETE FROM system_events",
        "TRUNCATE system_events",
        "ALTER TABLE system_events DISABLE TRIGGER ALL",
        "DROP TABLE system_events",
        "CREATE TABLE sneaky (id int)",
        "UPDATE alembic_version SET version_num = 'x'",
    ],
)
def test_app_role_cannot_change_or_remove(app_url: str, sql: str) -> None:
    engine = make_engine(app_url)
    with (
        pytest.raises(Exception, match="(?i)permission denied|must be owner"),
        engine.begin() as conn,
    ):
        conn.execute(text(sql))
    engine.dispose()


def test_health_ok_as_app_role(app_url: str) -> None:
    engine = make_engine(app_url)
    report = check_health(engine, load_safety_settings({}))
    engine.dispose()
    assert report.checks["schema"] == "ok", report.checks


def test_bad_role_names_are_refused() -> None:
    engine = make_engine("sqlite://")
    for bad in ["x; DROP", "Upper", "", "a" * 64]:
        with pytest.raises(ValueError):
            ensure_app_role(engine, bad, "pw")
    ensure_app_role(engine, "trading_app", "pw")  # SQLite: no roles, no-op


def test_ops_health_flags_a_bot_running_as_the_owner(app_url: str) -> None:
    from pathlib import Path

    from trading_system.ops.config import load_ops_config
    from trading_system.ops.monitor import HealthMonitor, OpsPaths

    root = Path(__file__).resolve().parents[2]
    cfg = load_ops_config(root / "config/ops/ops.yaml")
    paths = OpsPaths(root, root / "missing.json", root / "missing", root / "md")

    def role_level(url: str) -> str:
        engine = make_engine(url)
        mon = HealthMonitor(cfg, engine, Ledger(engine), paths, load_safety_settings({}))
        level = mon.check(datetime.now(UTC))["health.db_role"].level
        engine.dispose()
        return level

    assert role_level(app_url) == "ok"
    assert role_level(PG_URL) == "critical"  # the owner/superuser can change ledger rows


def test_passwords_with_colons_and_quotes_work(app_url: str) -> None:
    tricky = "Ab1 :x9 'q%s%%\\z"
    owner = make_engine(PG_URL)
    ensure_app_role(owner, ROLE, tricky)
    owner.dispose()
    url = make_url(PG_URL).set(username=ROLE, password=tricky)
    engine = make_engine(url.render_as_string(hide_password=False))
    with engine.connect() as conn:
        assert conn.execute(text("SELECT current_user")).scalar_one() == ROLE
    engine.dispose()
