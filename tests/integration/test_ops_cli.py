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


def test_disk_check_measures_the_configured_marketdata_root(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """ops.yaml marketdata.root is what health.disk measures (not a hard-coded default)."""
    import shutil

    import trading_system.integrations.freqtrade.launch as launch

    src = Path(__file__).resolve().parents[2] / "config"
    cfg_dir = env / "config"
    shutil.copytree(src, cfg_dir)
    ops = cfg_dir / "ops" / "ops.yaml"
    custom = env / "elsewhere"
    text = ops.read_text().replace("root: user_data/marketdata", f"root: {custom}")
    ops.write_text(text.replace("budget_gb: 50 ", "budget_gb: 0.000000001 "))
    monkeypatch.setattr(launch, "_config_dir", lambda: cfg_dir)
    (env / "user_data" / "marketdata").mkdir(parents=True)  # the old default: empty
    main(["ops", "status", "--no-ping"])
    disk = json.loads(capsys.readouterr().out)["checks"]["health.disk"]
    assert disk["level"] == "ok"
    custom.mkdir()
    (custom / "f").write_bytes(b"x" * 10)
    main(["ops", "status", "--no-ping"])
    disk = json.loads(capsys.readouterr().out)["checks"]["health.disk"]
    assert disk["level"] == "critical", disk
