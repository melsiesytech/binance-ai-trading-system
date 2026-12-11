"""Database fixtures. `ledger_url` runs each test on a fresh SQLite file and, when
TEST_DATABASE_URL points at PostgreSQL (CI `postgres` job), on PostgreSQL as well."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from trading_system.persistence.db import downgrade_base, run_migrations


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
    checked_test_url(PG_URL)
    downgrade_base(PG_URL)
    run_migrations(PG_URL)
    yield PG_URL
    downgrade_base(PG_URL)
