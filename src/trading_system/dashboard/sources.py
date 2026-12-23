"""What the dashboard reads besides run files: paper trades (Freqtrade's dry-run database),
validation verdicts (report files) and strategy statuses (the ledger). Read-only, and each
source fails on its own: the page then says which one could not be read."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trading_system.dashboard.runs import summarise

_TRADES = """
SELECT id, pair, enter_tag, is_open, open_date, close_date, open_rate, close_rate, amount,
       stake_amount, fee_open, fee_close, close_profit_abs, exit_reason
FROM trades ORDER BY id
"""


def _utc(text: str) -> str:
    """Freqtrade stores naive UTC timestamps."""
    at = datetime.fromisoformat(text)
    return (at if at.tzinfo else at.replace(tzinfo=UTC)).astimezone(UTC).isoformat()


def _connect(path: Path) -> sqlite3.Connection:
    """Read-only. After the bot stops, its write-ahead files are gone and SQLite cannot
    recreate them on a read-only mount: the file is then complete and opened as immutable."""
    wal = path.with_name(path.name + "-wal")
    mode = "mode=ro" if wal.exists() else "immutable=1"
    return sqlite3.connect(f"{path.resolve().as_uri()}?{mode}", uri=True, timeout=5)


def paper_trades(path: Path, start_equity: float) -> dict[str, Any]:
    """The live bot's paper trades. No database file yet means no trades."""
    rows: list[dict[str, Any]] = []
    if path.is_file():
        with closing(_connect(path)) as db:
            db.row_factory = sqlite3.Row
            rows = [dict(r) for r in db.execute(_TRADES)]
    closed, still_open = [], []
    for r in rows:
        entry_fee = (r["fee_open"] or 0.0) * r["stake_amount"]
        trade = {
            "pair": r["pair"],
            "strategy": r["enter_tag"] or "unknown",
            "opened": _utc(r["open_date"]),
            "closed": None,
            "entry": r["open_rate"],
            "exit": None,
            "amount": r["amount"],
            "stake": r["stake_amount"],
            "profit": None,
            "fees": entry_fee,
            "slippage": None,  # paper fills already come from the order book
            "r": None,
            "reason": None,
            "regime": None,
        }
        if r["is_open"]:
            still_open.append(trade)
            continue
        trade |= {
            "closed": _utc(r["close_date"]),
            "exit": r["close_rate"],
            "profit": r["close_profit_abs"] or 0.0,
            "fees": entry_fee + (r["fee_close"] or 0.0) * r["amount"] * (r["close_rate"] or 0.0),
            "reason": r["exit_reason"],
        }
        closed.append(trade)
    closed.sort(key=lambda t: (t["closed"], t["opened"]))
    return {
        "mode": "paper",
        "start_equity": start_equity,
        "summary": summarise(closed, start_equity),
        "trades": closed,
        "open": still_open,
    }


def validation_results(folder: Path) -> dict[str, dict[str, Any]]:
    """The newest ``validate`` report per strategy: its verdict and its own figures. Files
    that are not such a report are skipped."""
    newest: dict[str, dict[str, Any]] = {}
    for path in sorted(folder.glob("*.json")):
        try:
            d = json.loads(path.read_bytes())
            checks = d["in_sample_checks"]
            row = {
                "generated_at": d["generated_at"],
                "verdict": d["gate_v2"]["verdict"],
                "passed": len(checks["passed"]),
                "failed": len(checks["failed"]),
                "range": d["in_sample"],
                "trades": d["base"]["trades"],
                "net_return": d["base"]["net_return"],
            }
            key = str(d["strategy"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if key not in newest or row["generated_at"] > newest[key]["generated_at"]:
            newest[key] = row
    return newest


def ledger_reader(url: str) -> Callable[[], dict[str, Any]]:
    """Strategy statuses and how many ideas were tried, from the ledger. On PostgreSQL every
    transaction is opened read-only, so the server itself refuses a write."""
    from sqlalchemy import create_engine, text

    connect_args: dict[str, Any] = {}
    if url.startswith("postgresql"):
        connect_args = {"connect_timeout": 3, "options": "-c default_transaction_read_only=on"}
    engine = create_engine(url, pool_pre_ping=True, pool_size=1, connect_args=connect_args)

    def read() -> dict[str, Any]:
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT strategy_key, status FROM strategy_definitions ORDER BY recorded_at")
            )
            statuses = {str(r.strategy_key): str(r.status) for r in rows}  # the newest wins
            tried = conn.execute(
                text(
                    "SELECT strategy_key, COUNT(*) AS n FROM research_trials "
                    "WHERE selecting GROUP BY strategy_key"
                )
            )
            return {"statuses": statuses, "tried": {str(r.strategy_key): int(r.n) for r in tried}}

    return read
