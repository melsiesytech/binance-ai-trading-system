"""The PostgreSQL fixtures drop the whole schema, so they must refuse any database that
is not clearly a test database."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "ledger_conftest", Path(__file__).parent / "conftest.py"
)
assert _spec is not None and _spec.loader is not None
conftest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conftest)


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+psycopg://u:p@db:5432/trading",
        "postgresql+psycopg://u:p@db:5432/ledger",
        "postgresql+psycopg://u:p@db:5432/",
    ],
)
def test_non_test_database_refused(url: str) -> None:
    with pytest.raises(pytest.UsageError, match="test"):
        conftest.checked_test_url(url)


def test_test_database_accepted() -> None:
    url = "postgresql+psycopg://u:p@127.0.0.1:5432/ledger_test"
    assert conftest.checked_test_url(url) == url
