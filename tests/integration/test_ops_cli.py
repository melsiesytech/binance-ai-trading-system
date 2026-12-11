"""`python -m trading_system ops status | report`: one-off checks the owner can run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trading_system.__main__ import main
from trading_system.persistence.db import run_migrations


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_status_reports_checks_and_alert_channel(env: Path, capsys: Any) -> None:
    assert main(["ops", "status", "--no-ping"]) == 1  # no backups, no cache: not all ok
    out = json.loads(capsys.readouterr().out)
    assert out["alerts"] == "off (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env)"
    assert out["checks"]["health.database"]["level"] == "ok"
    assert out["checks"]["health.announcements"]["level"] == "critical"


def test_report_for_a_day(env: Path, capsys: Any) -> None:
    assert main(["ops", "report", "--date", "2026-12-10"]) == 0
    out = json.loads(capsys.readouterr().out)
    path = Path(out["report"])
    assert path.name == "2026-12-10.md" and "Paper-trading report" in path.read_text()


def test_bad_database_url_is_reported_without_the_url(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:hunter2@nowhere.invalid:1/x")
    assert main(["ops", "status", "--no-ping"]) == 1
    assert "hunter2" not in capsys.readouterr().out
