"""Trial registry and holdout access records live in the append-only ledger."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError

from trading_system.domain.research import HoldoutAccess, ResearchTrial
from trading_system.evidence.trials import (
    import_legacy_reports,
    register_trial,
    selecting_trials,
    spec_hash,
)
from trading_system.persistence.db import downgrade_base, make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.persistence.roles import ensure_app_role

T0 = datetime(2026, 1, 1, 12, tzinfo=UTC)
H = "a" * 64


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    eng = make_engine(ledger_url)
    yield Ledger(eng)
    eng.dispose()


def _trial(family: str = "fam", *, selecting: bool = True, key: str = "s1") -> ResearchTrial:
    return ResearchTrial(
        recorded_at=T0,
        spec_hash=spec_hash(key, "1.0.0", H, H),
        strategy_key=key,
        version="1.0.0",
        config_hash=H,
        family=family,
        data_from=T0,
        data_to=T0,
        engine="freqtrade",
        selecting=selecting,
        metrics={"trades": 3},
    )


def test_spec_hash_is_sha256_of_joined_values() -> None:
    import hashlib

    assert spec_hash("a", "1.0.0", "b", "c") == hashlib.sha256(b"a\n1.0.0\nb\nc").hexdigest()


def test_register_and_list_trials(ledger: Ledger) -> None:
    a = register_trial(ledger, _trial("fam-a", key="s1"))
    b = register_trial(ledger, _trial("fam-b", key="s2"))
    assert {t.id for t in selecting_trials(ledger)} == {a.id, b.id}
    assert [t.id for t in selecting_trials(ledger, "fam-a")] == [a.id]
    assert selecting_trials(ledger, "nope") == []


def test_non_selecting_trials_excluded(ledger: Ledger) -> None:
    keep = register_trial(ledger, _trial(key="s1"))
    register_trial(ledger, _trial(selecting=False, key="s2"))
    assert [t.id for t in selecting_trials(ledger)] == [keep.id]


def test_holdout_access_round_trip(ledger: Ledger) -> None:
    rec = ledger.record(
        HoldoutAccess(
            recorded_at=T0, spec_hash=H, window_start=T0, window_end=T0, granted=False, reason="x"
        )
    )
    assert ledger.get(HoldoutAccess, rec.id) == rec


def _report(
    d: Path, key: str, ver: str, day: str, in_sample: str = "20240101-20251231", **extra: object
) -> None:
    body = {
        "strategy": key,
        "version": ver,
        "config_hash": H,
        "code_hash": "b" * 64,
        "in_sample": in_sample,
        "generated_at": "2026-12-01T00:00:00+00:00",
        "base": {"trades": 42, "expectancy_r": 0.1},
    } | extra
    (d / f"{key}-{ver}-{day}.json").write_text(json.dumps(body))


def test_import_counts_each_legacy_report_once(ledger: Ledger, tmp_path: Path) -> None:
    _report(tmp_path, "alpha", "1.0.0", "20261201")
    _report(tmp_path, "beta", "2.0.0", "20261202")
    (tmp_path / "evidence.json").write_text("{}")
    (tmp_path / "holdout-log.jsonl").write_text("{}\n")
    (tmp_path / "junk-1.0.0-20261201.json").write_text("not json")
    assert import_legacy_reports(ledger, tmp_path, T0) == 2
    assert import_legacy_reports(ledger, tmp_path, T0) == 0
    trials = selecting_trials(ledger)
    assert len(trials) == 2
    alpha = next(t for t in trials if t.strategy_key == "alpha")
    assert alpha.engine == "imported"
    assert alpha.family == "alpha"
    assert alpha.data_from == datetime(2024, 1, 1, tzinfo=UTC)
    assert alpha.data_to == datetime(2025, 12, 31, tzinfo=UTC)
    assert alpha.metrics == {
        "report": "alpha-1.0.0-20261201.json",
        "trades": 42,
        "expectancy_r": 0.1,
    }


@pytest.mark.parametrize("schema", [2, 3])
def test_import_skips_schema_2_reports(ledger: Ledger, tmp_path: Path, schema: int) -> None:
    """A Phase 8 report already registered its own trials when validate ran: importing it
    again would double count it as an extra selecting trial."""
    _report(tmp_path, "alpha", "1.0.0", "20261201", schema=schema)
    assert import_legacy_reports(ledger, tmp_path, T0) == 0
    assert selecting_trials(ledger) == []


def test_import_skips_per_run_report_names(ledger: Ledger, tmp_path: Path) -> None:
    _report(tmp_path, "alpha", "1.0.0", "20261201T153000", schema=2)
    _report(tmp_path, "beta", "1.0.0", "20261201T153000")  # new name form: not legacy
    assert import_legacy_reports(ledger, tmp_path, T0) == 0


def test_import_same_spec_new_report_file_is_a_new_trial(ledger: Ledger, tmp_path: Path) -> None:
    _report(tmp_path, "alpha", "1.0.0", "20261201")
    _report(tmp_path, "alpha", "1.0.0", "20261202")
    assert import_legacy_reports(ledger, tmp_path, T0) == 2


def test_migration_0005_up_down(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'm.db'}"
    run_migrations(url)
    eng = make_engine(url)
    assert {"research_trials", "holdout_accesses"} <= set(inspect(eng).get_table_names())
    eng.dispose()
    downgrade_base(url)
    eng = make_engine(url)
    assert "research_trials" not in set(inspect(eng).get_table_names())
    eng.dispose()
    run_migrations(url)  # up again after down


def test_sqlite_trials_are_append_only(ledger: Ledger) -> None:
    register_trial(ledger, _trial())
    ledger.record(
        HoldoutAccess(
            recorded_at=T0, spec_hash=H, window_start=T0, window_end=T0, granted=True, reason="x"
        )
    )
    for sql in ("UPDATE research_trials SET family = 'x'", "DELETE FROM holdout_accesses"):
        with ledger._engine.begin() as conn, pytest.raises(DBAPIError):  # noqa: SLF001
            conn.execute(text(sql))


PG_URL = os.environ.get("TEST_DATABASE_URL", "")
ROLE, PASSWORD = "trading_app_test", "app-pw-test"


@pytest.fixture
def app_url() -> Iterator[str]:
    if not PG_URL:
        pytest.skip("TEST_DATABASE_URL not set")
    assert "test" in (make_url(PG_URL).database or ""), "tests wipe this database"
    downgrade_base(PG_URL)
    run_migrations(PG_URL)
    owner = make_engine(PG_URL)
    ensure_app_role(owner, ROLE, PASSWORD)
    owner.dispose()
    yield (
        make_url(PG_URL).set(username=ROLE, password=PASSWORD).render_as_string(hide_password=False)
    )
    downgrade_base(PG_URL)


@pytest.mark.postgres
def test_app_role_cannot_update_trials(app_url: str) -> None:
    engine = make_engine(app_url)
    ledger = Ledger(engine)
    register_trial(ledger, _trial())  # INSERT and SELECT are granted
    assert len(selecting_trials(ledger)) == 1
    for sql in (
        "UPDATE research_trials SET family = 'x'",
        "DELETE FROM research_trials",
        "TRUNCATE research_trials",
        "UPDATE holdout_accesses SET granted = true",
        "DELETE FROM holdout_accesses",
    ):
        with (
            pytest.raises(Exception, match="(?i)permission denied|must be owner"),
            engine.begin() as conn,
        ):
            conn.execute(text(sql))
    engine.dispose()
