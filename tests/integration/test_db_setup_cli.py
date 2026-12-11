"""`python -m trading_system db setup`: migrate as the owner, then (PostgreSQL) make sure
the app role exists with its grants. Refuses without the owner URL or the app password."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import inspect

from trading_system.__main__ import main
from trading_system.persistence.db import make_engine


def test_db_setup_migrates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", url)
    monkeypatch.setenv("POSTGRES_APP_PASSWORD", "pw")
    assert main(["db", "setup"]) == 0
    assert json.loads(capsys.readouterr().out) == {"migrated": True, "app_role": "trading_app"}
    assert "system_events" in inspect(make_engine(url)).get_table_names()


@pytest.mark.parametrize("missing", ["MIGRATION_DATABASE_URL", "POSTGRES_APP_PASSWORD"])
def test_db_setup_refuses_without_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any, missing: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", f"sqlite:///{tmp_path / 'x.db'}")
    monkeypatch.setenv("POSTGRES_APP_PASSWORD", "pw")
    monkeypatch.delenv(missing)
    assert main(["db", "setup"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert missing in out["error"] and "pw" not in json.dumps(out)
