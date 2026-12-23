"""Database fixtures. `ledger_url` runs each test on a fresh SQLite file and, when
TEST_DATABASE_URL points at PostgreSQL (CI `postgres` job), on PostgreSQL as well."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import structlog
from sqlalchemy import text

from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.models import Base


@pytest.fixture(autouse=True)
def _default_logging() -> Iterator[None]:
    """Commands run in-process bind the logger to pytest's captured stderr, which is closed
    after the test: later tests must not log to it."""
    yield
    structlog.reset_defaults()


def checked_test_url(url: str) -> str:
    """These fixtures drop the whole schema: refuse unless the database name says test."""
    from sqlalchemy.engine import make_url

    name = make_url(url).database or ""
    if "test" not in name.lower():
        raise pytest.UsageError(
            f"TEST_DATABASE_URL must name a test database (got {name!r}); the tests wipe it"
        )
    return url


PG_URL = os.environ.get("TEST_DATABASE_URL", "")


def wipe_database(url: str) -> None:
    """Drop every ledger table. Not ``downgrade_base``: migration 0008 refuses to downgrade
    a ledger that holds a SCREENED, CONFIRMED or PAPER row, which tests leave behind."""
    engine = make_engine(checked_test_url(url))
    try:
        Base.metadata.drop_all(engine)
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
            if engine.dialect.name == "postgresql":
                conn.execute(text("DROP FUNCTION IF EXISTS ledger_append_only()"))
    finally:
        engine.dispose()


@pytest.fixture
def wipe() -> Callable[[str], None]:
    """``wipe_database`` for test modules: ``conftest`` is not a unique module name."""
    return wipe_database


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=pytest.mark.postgres),
    ]
)
def ledger_url(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[str]:
    if request.param == "sqlite":
        url = f"sqlite:///{tmp_path / 'ledger.db'}"
        run_migrations(url)
        yield url
        return
    if not PG_URL:
        pytest.skip("TEST_DATABASE_URL not set")
    wipe_database(PG_URL)
    run_migrations(PG_URL)
    yield PG_URL
    wipe_database(PG_URL)
