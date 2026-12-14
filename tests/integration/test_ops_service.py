"""The ops service end to end on one tick: every job runs against real files and a real
ledger, the owner gets the right messages, and nothing it does can place a trade."""

from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from trading_system.config.safety import load_safety_settings
from trading_system.ops.alerts import Alert, Alerter
from trading_system.ops.config import load_ops_config
from trading_system.ops.service import Layout, build
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests/fixtures/announcements/list.json"
NOW = datetime(2026, 12, 11, 4, 0, tzinfo=UTC)  # 06:00 Cairo


class Sink:
    def __init__(self) -> None:
        self.sent: list[Alert] = []

    def send(self, alert: Alert) -> bool:
        self.sent.append(alert)
        return True


@pytest.fixture
def layout(tmp_path: Path) -> Layout:
    config = tmp_path / "config"
    shutil.copytree(ROOT / "config", config)
    user = tmp_path / "user_data"
    (user / "db").mkdir(parents=True)
    con = sqlite3.connect(user / "db/tradesv3.dryrun.sqlite")
    con.execute("CREATE TABLE trades (id INTEGER)")
    con.commit()
    con.close()
    return Layout(config, user, tmp_path / "backups", tmp_path / "reports", tmp_path / "md")


def test_one_tick_runs_every_job(layout: Layout, tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    ledger = Ledger(engine)
    sink = Sink()
    sched = build(
        load_ops_config(ROOT / "config/ops/ops.yaml"),
        engine,
        ledger,
        layout,
        load_safety_settings({}),
        Alerter(sink, timedelta(hours=6)),
        Decimal("0.0025"),
        fetch=lambda: json.loads(FIX.read_text()),
        ping=lambda url: False,
    )
    results = sched.tick(NOW)
    assert [r.ok for r in results] == [True] * 5, [r.summary for r in results]
    assert (layout.user_data / "fundamentals/announcements.json").is_file()
    assert list(layout.backups.glob("freqtrade-*.sqlite"))
    md = (layout.reports / "2026-12-10.md").read_text()
    assert "Paper-trading report 2026-12-10" in md
    keys = [a.key for a in sink.sent]
    assert "report" in keys and "health.backups" in keys  # no ledger dump yet
    report = next(a for a in sink.sent if a.key == "report")
    assert "dry-run clock not started" in report.text
    # The ops service never writes trading records: only ops/job events.
    from trading_system.domain.decisions import RiskDecision, TradeProposal

    assert ledger.latest(TradeProposal) is None and ledger.latest(RiskDecision) is None


def test_failed_refresh_alerts_and_keeps_running(layout: Layout, tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    sink = Sink()

    def down() -> Any:
        raise OSError("no route")

    sched = build(
        load_ops_config(ROOT / "config/ops/ops.yaml"),
        engine,
        Ledger(engine),
        layout,
        load_safety_settings({}),
        Alerter(sink, timedelta(hours=6)),
        Decimal("0.0025"),
        fetch=down,
        ping=lambda url: True,
    )
    results = sched.tick(NOW)
    assert [r.ok for r in results] == [True, False, True, True, True]
    assert any(a.key == "job.fundamentals_refresh" and a.level == "critical" for a in sink.sent)
