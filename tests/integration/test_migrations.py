import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from alembic import command
from sqlalchemy import Engine, insert, inspect, text
from sqlalchemy.exc import DBAPIError
from test_ledger import Chain, build_chain

from trading_system.domain.enums import RegimeLabel, StrategyStatus
from trading_system.domain.intelligence import RegimeClassification, StrategyDefinition
from trading_system.domain.types import Record
from trading_system.persistence.db import (
    alembic_config,
    downgrade_base,
    make_engine,
    run_migrations,
)
from trading_system.persistence.ledger import Ledger, to_row
from trading_system.persistence.models import Base


def _url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'test.db'}"


def test_upgrade_creates_system_events(tmp_path: Path) -> None:
    url = _url(tmp_path)
    run_migrations(url)
    run_migrations(url)  # second run is a no-op
    engine = make_engine(url)
    cols = {c["name"] for c in inspect(engine).get_columns("system_events")}
    engine.dispose()
    assert cols == {"id", "occurred_at", "kind", "payload"}


def test_downgrade_base_then_upgrade(tmp_path: Path) -> None:
    url = _url(tmp_path)
    run_migrations(url)
    downgrade_base(url)
    assert "system_events" not in _tables(url)
    run_migrations(url)
    assert "system_events" in _tables(url)


def _tables(url: str) -> list[str]:
    engine = make_engine(url)
    try:
        return inspect(engine).get_table_names()
    finally:
        engine.dispose()


def _health(url: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "DATABASE_URL": url}
    return subprocess.run(
        [sys.executable, "-m", "trading_system", "health"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_exit_codes(tmp_path: Path) -> None:
    url = _url(tmp_path)
    unmigrated = _health(url)
    assert unmigrated.returncode == 1, unmigrated.stdout + unmigrated.stderr
    run_migrations(url)
    healthy = _health(url)
    assert healthy.returncode == 0, healthy.stdout + healthy.stderr
    assert '"healthy": true' in healthy.stdout


def test_cli_refuses_unsafe_config(tmp_path: Path) -> None:
    url = _url(tmp_path)
    run_migrations(url)
    env = {**os.environ, "DATABASE_URL": url, "ALLOW_FUTURES": "true"}
    r = subprocess.run(
        [sys.executable, "-m", "trading_system", "health"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r.returncode == 1
    assert "ALLOW_FUTURES" in r.stdout + r.stderr


@pytest.mark.parametrize("url", ["postgresql://u:pw@host:notaport/db", "", "mysql://u:pw9z@h/db"])
def test_cli_bad_url_reports_unhealthy(url: str) -> None:
    r = _health(url)
    assert r.returncode == 1
    assert "Traceback" not in r.stderr
    assert '"healthy": false' in r.stdout
    assert "pw9z" not in r.stdout + r.stderr


def _parity_row(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO parity_checks (id, recorded_at, spec_hash, strategy_key, version, "
                "data_from, data_to, passed, metrics, report_path, report_sha256) VALUES "
                "(:id, :at, :h, 'trend-pullback', '1.0.0', :at, :at, 1, '{}', 'r.json', :h)"
            ),
            {"id": uuid.uuid4().hex, "at": "2026-01-01 00:00:00.000000", "h": "a" * 64},
        )


def test_parity_checks_table_is_append_only(tmp_path: Path) -> None:
    url = _url(tmp_path)
    run_migrations(url)
    engine = make_engine(url)
    try:
        assert "parity_checks" in inspect(engine).get_table_names()
        indexes = {i["name"] for i in inspect(engine).get_indexes("parity_checks")}
        assert "ix_parity_checks_spec_hash" in indexes
        _parity_row(engine)
        for stmt in ("UPDATE parity_checks SET passed = 0", "DELETE FROM parity_checks"):
            with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
                conn.execute(text(stmt))
        with engine.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM parity_checks")).scalar() == 1
    finally:
        engine.dispose()
    downgrade_base(url)
    assert "parity_checks" not in _tables(url)
    run_migrations(url)  # up again after down
    assert "parity_checks" in _tables(url)


def _hypothesis_row(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                'INSERT INTO hypotheses (id, recorded_at, "commit", path, status, reasons, '
                "sources) VALUES (:id, :at, :c, 'hypotheses/x', 'accepted', '[]', '[]')"
            ),
            {"id": uuid.uuid4().hex, "at": "2026-01-01 00:00:00.000000", "c": "c" * 40},
        )


def test_hypotheses_table_is_append_only(tmp_path: Path) -> None:
    url = _url(tmp_path)
    run_migrations(url)
    engine = make_engine(url)
    try:
        assert "hypotheses" in inspect(engine).get_table_names()
        indexes = {i["name"] for i in inspect(engine).get_indexes("hypotheses")}
        assert {"ix_hypotheses_commit", "ix_hypotheses_spec_hash"} <= indexes
        _hypothesis_row(engine)
        for stmt in ("UPDATE hypotheses SET status = 'rejected'", "DELETE FROM hypotheses"):
            with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
                conn.execute(text(stmt))
        with pytest.raises(DBAPIError), engine.begin() as conn:  # the status check constraint
            conn.execute(
                text(
                    'INSERT INTO hypotheses (id, recorded_at, "commit", path, status, reasons, '
                    "sources) VALUES (:id, :at, 'c', 'p', 'maybe', '[]', '[]')"
                ),
                {"id": uuid.uuid4().hex, "at": "2026-01-01 00:00:00.000000"},
            )
        with engine.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM hypotheses")).scalar() == 1
    finally:
        engine.dispose()
    downgrade_base(url)
    assert "hypotheses" not in _tables(url)
    run_migrations(url)
    assert "hypotheses" in _tables(url)


def _before_0008(chain: Chain) -> list[Record]:
    """The records that exist without the 0008 and 0009 tables."""
    later = (
        chain.transition,
        chain.governance_evidence,
        chain.artefact,
        chain.adoption,
        chain.model_transition,
    )
    return [r for r in chain.records() if r not in later]


def _record_at_0007(ledger: Ledger, engine: Engine, record: Record) -> None:
    if not isinstance(record, RegimeClassification):
        ledger.record(record)
        return
    row = to_row(record)
    del row["volatility"]  # the column arrives with 0009
    with engine.begin() as conn:
        conn.execute(insert(Base.metadata.tables["regime_classifications"]).values(**row))


def test_migration_0008_upgrade_downgrade(ledger_url: str) -> None:
    cfg = alembic_config(ledger_url)
    command.downgrade(cfg, "0007")  # round trip on an empty ledger
    assert "strategy_transitions" not in _tables(ledger_url)
    assert "governance_evidence" not in _tables(ledger_url)
    run_migrations(ledger_url)
    assert {"strategy_transitions", "governance_evidence"} <= set(_tables(ledger_url))

    # a populated ledger: rows in other tables reference strategy_definitions, so the
    # SQLite table rebuild must keep them
    command.downgrade(cfg, "0007")
    engine = make_engine(ledger_url)
    try:
        ledger = Ledger(engine)
        chain = build_chain()
        old = _before_0008(chain)
        for record in old:
            _record_at_0007(ledger, engine, record)
        run_migrations(ledger_url)
        for record in old:
            assert ledger.get(type(record), record.id) == record
        with engine.connect() as conn:
            if engine.dialect.name == "sqlite":
                assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
                assert conn.execute(text("PRAGMA foreign_key_check")).all() == []

        command.downgrade(cfg, "0007")  # legacy statuses only: allowed, rows kept
        assert ledger.get(StrategyDefinition, chain.strategy.id) == chain.strategy
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(text("DELETE FROM strategy_definitions"))
        run_migrations(ledger_url)

        paper = chain.strategy.model_copy(
            update={"id": uuid.uuid4(), "status": StrategyStatus.PAPER}
        )
        ledger.record(paper)
        with pytest.raises(RuntimeError, match="cannot downgrade.*PAPER"):
            command.downgrade(cfg, "0007")
        assert ledger.get(StrategyDefinition, paper.id) == paper
        assert "strategy_transitions" in _tables(ledger_url)
    finally:
        engine.dispose()


@pytest.mark.parametrize("table", ["strategy_transitions", "governance_evidence"])
def test_migration_0008_downgrade_refused_with_governance_rows(ledger_url: str, table: str) -> None:
    engine = make_engine(ledger_url)
    try:
        ledger = Ledger(engine)
        chain = build_chain()
        # legacy statuses only: the governance row alone must stop the downgrade
        for record in _before_0008(chain):
            ledger.record(record)
        row = chain.transition if table == "strategy_transitions" else chain.governance_evidence
        ledger.record(row)
        with pytest.raises(
            RuntimeError, match=f"cannot downgrade.*{table}.*never changed or removed"
        ):
            command.downgrade(alembic_config(ledger_url), "0007")
        assert ledger.get(type(row), row.id) == row
        assert {"strategy_transitions", "governance_evidence"} <= set(_tables(ledger_url))
    finally:
        engine.dispose()


MODEL_TABLES = {"model_artefacts", "model_adoptions", "model_transitions"}


def _columns(url: str, table: str) -> set[str]:
    engine = make_engine(url)
    try:
        return {c["name"] for c in inspect(engine).get_columns(table)}
    finally:
        engine.dispose()


@pytest.mark.parametrize("held", ["artefact", "adoption", "model_transition", "volatility"])
def test_migration_0009_upgrade_downgrade(ledger_url: str, held: str) -> None:
    cfg = alembic_config(ledger_url)
    command.downgrade(cfg, "0008")  # round trip on an empty ledger
    assert not MODEL_TABLES & set(_tables(ledger_url))
    assert "volatility" not in _columns(ledger_url, "regime_classifications")
    run_migrations(ledger_url)
    assert set(_tables(ledger_url)) >= MODEL_TABLES
    assert "volatility" in _columns(ledger_url, "regime_classifications")

    engine = make_engine(ledger_url)
    try:
        ledger = Ledger(engine)
        chain = build_chain()
        for record in (chain.config, chain.model, chain.observation, chain.features):
            ledger.record(record)
        if held == "volatility":
            row: Record = chain.regime.model_copy(update={"volatility": RegimeLabel.LOW_VOLATILITY})
            named = "volatility"
        else:
            ledger.record(chain.regime)  # a regime row without volatility does not block
            row = getattr(chain, held)
            named = {
                "artefact": "model_artefacts",
                "adoption": "model_adoptions",
                "model_transition": "model_transitions",
            }[held]
        ledger.record(row)
        with pytest.raises(RuntimeError, match=f"cannot downgrade below 0009.*{named}"):
            command.downgrade(cfg, "0008")
        assert ledger.get(type(row), row.id) == row
        assert set(_tables(ledger_url)) >= MODEL_TABLES
    finally:
        engine.dispose()
