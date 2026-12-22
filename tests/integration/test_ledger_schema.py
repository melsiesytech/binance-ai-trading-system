"""Ledger schema: every table exists, matches the ORM, is append-only, and enforces
foreign keys, uniqueness and enum values in the database itself."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, insert, inspect, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from test_ledger import build_chain

from trading_system.persistence.db import downgrade_base, make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.persistence.models import LEDGER_TABLES, Base

T0 = datetime(2026, 1, 1, 12, tzinfo=UTC)
H = "a" * 64


@pytest.fixture
def engine(ledger_url: str) -> Iterator[Engine]:
    eng = make_engine(ledger_url)
    yield eng
    eng.dispose()


def test_all_ledger_tables_exist(engine: Engine) -> None:
    names = set(inspect(engine).get_table_names())
    assert set(LEDGER_TABLES) <= names
    assert "system_events" in LEDGER_TABLES
    assert len(LEDGER_TABLES) == 26


def test_orm_matches_migrated_schema(engine: Engine) -> None:
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []


def _config_version(conn: Any) -> uuid.UUID:
    cid = uuid.uuid4()
    conn.execute(
        insert(Base.metadata.tables["config_versions"]).values(
            id=cid, recorded_at=T0, kind="risk", config_hash=H, content={}
        )
    )
    return cid


def _triggers(engine: Engine) -> set[tuple[str, str]]:
    """(table, event) pairs guarded by an append-only trigger."""
    with engine.connect() as conn:
        if engine.dialect.name == "postgresql":
            rows = conn.execute(
                text(
                    "SELECT event_object_table, event_manipulation "
                    "FROM information_schema.triggers WHERE action_statement LIKE "
                    "'%ledger_append_only%'"
                )
            ).all()
            return {(t, e) for t, e in rows}
        rows = conn.execute(
            text("SELECT tbl_name, sql FROM sqlite_master WHERE type = 'trigger'")
        ).all()
        return {
            (t, e)
            for t, sql in rows
            for e in ("UPDATE", "DELETE")
            if f"BEFORE {e}" in sql and "append-only" in sql
        }


def test_every_table_has_update_and_delete_triggers(engine: Engine) -> None:
    guarded = _triggers(engine)
    for table in LEDGER_TABLES:
        assert (table, "UPDATE") in guarded, table
        assert (table, "DELETE") in guarded, table


def test_update_and_delete_refused_on_rows(engine: Engine) -> None:
    sid = uuid.uuid4()
    with engine.begin() as conn:
        _config_version(conn)
        conn.execute(
            insert(Base.metadata.tables["system_events"]).values(
                id=sid, occurred_at=T0, kind="startup", payload={}
            )
        )
    for table in ("config_versions", "system_events"):
        for stmt in (f"UPDATE {table} SET id = id", f"DELETE FROM {table}"):  # noqa: S608
            with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
                conn.execute(text(stmt))
    if engine.dialect.name == "postgresql":
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(text("TRUNCATE config_versions CASCADE"))
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM config_versions")).scalar() == 1
        assert conn.execute(text("SELECT count(*) FROM system_events")).scalar() == 1


def test_update_refused_even_when_rows_change(engine: Engine) -> None:
    with engine.begin() as conn:
        _config_version(conn)
    with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
        conn.execute(text("UPDATE config_versions SET kind = 'strategy'"))


def test_dangling_foreign_key_refused(engine: Engine) -> None:
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.execute(
            insert(Base.metadata.tables["risk_decisions"]).values(
                id=uuid.uuid4(),
                recorded_at=T0,
                proposal_id=uuid.uuid4(),
                config_version_id=uuid.uuid4(),
                engine_version="0.1.0",
                outcome="REJECTED",
                checks=[],
                approved_notional=None,
                inputs={},
            )
        )


def test_unknown_enum_value_refused(engine: Engine) -> None:
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.execute(
            insert(Base.metadata.tables["config_versions"]).values(
                id=uuid.uuid4(), recorded_at=T0, kind="live", config_hash=H, content={}
            )
        )


def test_duplicate_config_hash_refused(engine: Engine) -> None:
    with engine.begin() as conn:
        _config_version(conn)
    with pytest.raises(IntegrityError), engine.begin() as conn:
        _config_version(conn)


def test_downgrade_removes_ledger(ledger_url: str) -> None:
    downgrade_base(ledger_url)
    eng = make_engine(ledger_url)
    try:
        assert not set(LEDGER_TABLES) & set(inspect(eng).get_table_names())
    finally:
        eng.dispose()


def _db_check_values(engine: Engine, table: str, name: str) -> set[str]:
    import re

    with engine.connect() as conn:
        if engine.dialect.name == "postgresql":
            sql = conn.execute(
                text("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = :n"),
                {"n": name},
            ).scalar_one()
        else:
            table_sql = conn.execute(
                text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = :t"),
                {"t": table},
            ).scalar_one()
            sql = table_sql.split(f"CONSTRAINT {name} CHECK", 1)[1].split(")", 1)[0]
    return set(re.findall(r"'([^']+)'", sql))


def test_enum_checks_in_database_match_domain(engine: Engine) -> None:
    import re

    from sqlalchemy import CheckConstraint

    seen = 0
    for table in Base.metadata.tables.values():
        for c in table.constraints:
            if isinstance(c, CheckConstraint) and str(c.name).startswith("ck_"):
                expected = set(re.findall(r"'([^']+)'", str(c.sqltext)))
                assert _db_check_values(engine, table.name, str(c.name)) == expected, c.name
                seen += 1
    assert seen >= 10  # every enum/Literal column


NEW_TABLES = ("strategy_transitions", "governance_evidence")


def test_new_tables_append_only(ledger_url: str, engine: Engine) -> None:
    ledger = Ledger(engine)
    for record in build_chain().records():
        ledger.record(record)
    indexes = {i["name"] for t in NEW_TABLES for i in inspect(engine).get_indexes(t)}
    assert indexes == {
        "ix_strategy_transitions_strategy_key_recorded_at",
        "ix_strategy_transitions_spec_hash",
        "ix_governance_evidence_spec_hash_kind_recorded_at",
    }
    for table in NEW_TABLES:
        for stmt in (f"UPDATE {table} SET id = id", f"DELETE FROM {table}"):  # noqa: S608
            with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
                conn.execute(text(stmt))
        with engine.connect() as conn:
            assert conn.execute(text(f"SELECT count(*) FROM {table}")).scalar() == 1  # noqa: S608


def test_strategy_definitions_still_append_only_after_0008(engine: Engine) -> None:
    ledger = Ledger(engine)
    for record in build_chain().records():
        ledger.record(record)
    for stmt in (
        "UPDATE strategy_definitions SET status = 'PAPER'",
        "DELETE FROM strategy_definitions",
    ):
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(text(stmt))
    guarded = _triggers(engine)
    assert {("strategy_definitions", "UPDATE"), ("strategy_definitions", "DELETE")} <= guarded


MODEL_TABLES = ("model_artefacts", "model_adoptions", "model_transitions")


def test_model_tables_append_only(engine: Engine) -> None:
    ledger = Ledger(engine)
    for record in build_chain().records():
        ledger.record(record)
    indexes = {i["name"] for t in MODEL_TABLES for i in inspect(engine).get_indexes(t)}
    assert indexes == {
        "ix_model_artefacts_spec_hash_use",
        "ix_model_adoptions_spec_hash_use_data_to",
        "ix_model_transitions_strategy_key_recorded_at",
        "ix_model_transitions_model_version_id_recorded_at",
    }
    assert set(MODEL_TABLES) <= {table for table, _ in _triggers(engine)}
    for table in (*MODEL_TABLES, "regime_classifications"):
        for stmt in (f"UPDATE {table} SET id = id", f"DELETE FROM {table}"):  # noqa: S608
            with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
                conn.execute(text(stmt))
        with engine.connect() as conn:
            assert conn.execute(text(f"SELECT count(*) FROM {table}")).scalar() == 1  # noqa: S608


def test_model_tables_refuse_truncate(engine: Engine) -> None:
    """PostgreSQL only (SQLite has no TRUNCATE): the three model tables refuse it too."""
    if engine.dialect.name != "postgresql":
        pytest.skip("TRUNCATE exists only on PostgreSQL")
    ledger = Ledger(engine)
    for record in build_chain().records():
        ledger.record(record)
    for table in MODEL_TABLES:
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(text(f"TRUNCATE {table} CASCADE"))
        with engine.connect() as conn:
            assert conn.execute(text(f"SELECT count(*) FROM {table}")).scalar() == 1  # noqa: S608
