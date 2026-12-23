"""The one-slot trades of a screened variant as a run file for the dashboard.

The screener measures trades in R and has no wallet. For the page each trade gets a size by
the bot's sizing rule: risk ``RISK_PER_TRADE`` of the balance to the stop, at most
``MAX_ALLOCATION`` of it in one coin. The risk engine itself did not run (no loss brake, no
cooldown), which the file says. For display only: nothing reads it back."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog

from trading_system.dashboard.runs import run_document, write_run
from trading_system.research.screener.engine import SimTrade

# config/risk/provisional.yaml; a test compares them
RISK_PER_TRADE = 0.0025
MAX_ALLOCATION = 0.25
WALLET = 100.0
SIZING = (
    "worked out for this page from the bot's sizing rule; the risk engine, with its loss "
    "brake, did not run in this quick test"
)
_log = structlog.get_logger(__name__)


def sized(trades: Sequence[SimTrade], fee_per_side: float) -> list[dict[str, Any]]:
    """One-slot trades (never two at once) in order, each sized on the balance before it."""
    balance = WALLET
    rows = []
    for t in trades:
        distance = t.risk_per_unit / t.entry_price
        stake = balance * min(RISK_PER_TRADE / distance, MAX_ALLOCATION)
        amount = stake / t.entry_price
        profit = t.r * t.risk_per_unit * amount  # R is already net of fees and spread
        balance += profit
        rows.append(
            {
                "pair": t.pair,
                "strategy": t.strategy_key,
                "regime": t.regime,
                "opened": t.entry_at,
                "closed": t.exit_at,
                "entry": t.entry_price,
                "exit": t.exit_price,
                "amount": amount,
                "stake": stake,
                "profit": profit,
                "fees": fee_per_side * amount * (t.entry_price + t.exit_price),
                "slippage": None,  # inside the fill prices
                "r": t.r,
                "reason": t.exit_reason,
            }
        )
    return rows


def write_display_run(
    folder: Path,
    *,
    key: str,
    version: str,
    params: Mapping[str, float],
    trades: Sequence[SimTrade],
    fee_per_side: float,
    start: datetime,
    end: datetime,
    now: datetime,
) -> Path | None:
    """Never raises: the trial is already recorded, and a missing display file must not make
    a finished screen look failed."""
    try:
        doc = run_document(
            kind="screener",
            strategy=key,
            version=version,
            params=params,
            start=start,
            end=end,
            trades=sized(trades, fee_per_side),
            start_equity=WALLET,
            generated_at=now,
            sizing=SIZING,
        )
        return write_run(folder, doc)
    except Exception as exc:
        _log.warning("dashboard_run_not_written", strategy=key, error=str(exc)[:200])
        return None
