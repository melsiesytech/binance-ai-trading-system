from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from trading_system.dashboard.sources import ledger_reader, paper_trades, validation_results
from trading_system.dashboard.state import Dashboard
from trading_system.persistence.db import run_migrations

COLUMNS = (
    "id INTEGER, pair TEXT, enter_tag TEXT, is_open INTEGER, open_date TEXT, close_date TEXT, "
    "open_rate REAL, close_rate REAL, amount REAL, stake_amount REAL, fee_open REAL, "
    "fee_close REAL, close_profit_abs REAL, exit_reason TEXT"
)


def trade_db(path: Path, *, wal: bool = False) -> None:
    con = sqlite3.connect(path)
    if wal:
        con.execute("PRAGMA journal_mode=WAL")
    con.execute(f"CREATE TABLE trades ({COLUMNS})")
    rows = [
        (1, "ETH/USDT", "trend-pullback", 0, "2026-01-02 10:00:00.000000", "2026-01-03 04:00:00",
         100.0, 90.0, 0.1, 10.0, 0.001, 0.001, -1.019, "stop_loss"),
        (2, "BTC/USDT", None, 1, "2026-01-04 10:00:00", None,
         50.0, None, 0.2, 10.0, 0.001, 0.001, None, None),
    ]  # fmt: skip
    con.executemany("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


@pytest.mark.parametrize("wal", [False, True])
def test_paper_trades(tmp_path: Path, wal: bool) -> None:
    db = tmp_path / "db.sqlite"
    trade_db(db, wal=wal)
    out = paper_trades(db, 100.0)
    assert out["mode"] == "paper"
    (closed,) = out["trades"]
    assert closed["profit"] == -1.019 and closed["closed"] == "2026-01-03T04:00:00+00:00"
    assert closed["fees"] == pytest.approx(0.001 * 10 + 0.001 * 0.1 * 90)
    assert out["summary"]["net"] == pytest.approx(-1.019)
    (still,) = out["open"]
    assert still["pair"] == "BTC/USDT" and still["profit"] is None
    assert still["strategy"] == "unknown"


def test_no_database_means_no_trades(tmp_path: Path) -> None:
    out = paper_trades(tmp_path / "none.sqlite", 100.0)
    assert out["trades"] == [] and out["open"] == []
    assert not (tmp_path / "none.sqlite").exists()  # reading never creates it


def report(at: str, verdict: str) -> dict[str, Any]:
    return {
        "strategy": "s-one",
        "generated_at": at,
        "in_sample": "20240101-20250101",
        "gate_v2": {"verdict": verdict},
        "in_sample_checks": {"passed": ["a"], "failed": ["b", "c"]},
        "base": {"trades": 9, "net_return": -0.05},
    }


def test_newest_validation_report_wins_and_others_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text(json.dumps(report("2026-01-02T00:00:00+00:00", "FAIL")))
    (tmp_path / "b.json").write_text(json.dumps(report("2026-01-01T00:00:00+00:00", "PASS")))
    (tmp_path / "evidence.json").write_text('{"entries": []}')
    (tmp_path / "c.json").write_text("[1]")
    out = validation_results(tmp_path)
    assert list(out) == ["s-one"] and out["s-one"]["verdict"] == "FAIL"
    assert (out["s-one"]["passed"], out["s-one"]["failed"]) == (1, 2)


def test_ledger_reader_on_an_empty_ledger(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'ledger.sqlite'}"
    run_migrations(url)
    assert ledger_reader(url)() == {"statuses": {}, "tried": {}}


def test_a_failing_source_is_named_without_its_message(tmp_path: Path) -> None:
    (tmp_path / "db.sqlite").write_text("this is not a database, but it is long enough")

    def broken() -> dict[str, Any]:
        raise RuntimeError("postgresql://user:hunter2@db/trading")

    dash = Dashboard(tmp_path, tmp_path / "db.sqlite", 100.0, ledger=broken)
    state = dash.state()
    assert state["paper"] is None and state["ledger"] is None and state["runs"] == []
    assert len(state["problems"]) == 2
    assert "hunter2" not in json.dumps(state)


def test_ledger_is_read_at_most_once_a_minute(tmp_path: Path) -> None:
    now, reads = [0.0], []

    def read() -> dict[str, Any]:
        reads.append(1)
        return {"statuses": {}, "tried": {}}

    dash = Dashboard(tmp_path, tmp_path / "x", 100.0, ledger=read, clock=lambda: now[0])
    dash.state()
    now[0] = 59.0
    dash.state()
    assert len(reads) == 1
    now[0] = 61.0
    dash.state()
    assert len(reads) == 2
