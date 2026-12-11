"""`python -m trading_system db setup`: migrate as the owner, then (PostgreSQL) make sure
the app role exists with its grants. Refuses without the owner URL or the app password,
and refuses an app password that is weak, not URL-safe or the same as the owner's."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import inspect

from trading_system.__main__ import main
from trading_system.persistence.db import make_engine

GOOD = "Abcdefghij0123456789xyz"  # letters and digits, 23 characters


def test_db_setup_migrates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", url)
    monkeypatch.setenv("POSTGRES_APP_PASSWORD", GOOD)
    assert main(["db", "setup"]) == 0
    assert json.loads(capsys.readouterr().out) == {"migrated": True, "app_role": "trading_app"}
    assert "system_events" in inspect(make_engine(url)).get_table_names()


@pytest.mark.parametrize("missing", ["MIGRATION_DATABASE_URL", "POSTGRES_APP_PASSWORD"])
def test_db_setup_refuses_without_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any, missing: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", f"sqlite:///{tmp_path / 'x.db'}")
    monkeypatch.setenv("POSTGRES_APP_PASSWORD", GOOD)
    monkeypatch.delenv(missing)
    assert main(["db", "setup"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert missing in out["error"] and GOOD not in json.dumps(out)


@pytest.mark.parametrize(
    ("password", "reason"),
    [
        ("change-me-too", "letters and digits"),
        ("Abc123@def456ghi789jkl", "letters and digits"),
        ("Ünïcödé0123456789abcdef", "letters and digits"),
        ("Short123", "at least 20"),
        ("OwnerPassword0123456789", "differ from POSTGRES_PASSWORD"),
    ],
)
def test_db_setup_refuses_unusable_app_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any, password: str, reason: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(
        "MIGRATION_DATABASE_URL",
        "postgresql+psycopg://trading:OwnerPassword0123456789@127.0.0.1:1/trading",
    )
    monkeypatch.setenv("POSTGRES_APP_PASSWORD", password)
    assert main(["db", "setup"]) == 1  # refused before any connection is tried
    out = json.dumps(json.loads(capsys.readouterr().out))
    assert reason in out
    assert password not in out and "OwnerPassword" not in out
