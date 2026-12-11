"""Freqtrade-backed views for the pipeline: the wallet and open trades as plain values.

Freqtrade's trade records are the source of truth for positions (ADR-0001); the ledger
mirrors them, and the pipeline flags any disagreement as an inconsistent state."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from typing import Any

import pandas as pd
from freqtrade.persistence import Trade

from trading_system.portfolio.snapshot import ClosedTrade, MarkedPosition


def _dec(value: float | None) -> Decimal:
    return Decimal(repr(float(value or 0.0)))


class FreqtradeWallet:
    def __init__(
        self,
        wallets: Any,
        stake_currency: str,
        frames: Callable[[str], pd.DataFrame | None],
    ) -> None:
        self._wallets = wallets
        self._stake = stake_currency
        self._frames = frames

    def cash(self) -> Decimal:
        return _dec(self._wallets.get_free(self._stake))

    def _mark(self, pair: str, now: datetime, fallback: float) -> float:
        frame = self._frames(pair)
        if frame is None or frame.empty:
            return fallback
        closed = frame[frame["date"] + pd.Timedelta(hours=1) <= pd.Timestamp(now)]
        return fallback if closed.empty else float(closed["close"].iloc[-1])

    def open_positions(self, now: datetime) -> list[MarkedPosition]:
        return [
            MarkedPosition(
                pair=t.pair,
                amount=_dec(t.amount),
                avg_entry_price=_dec(t.open_rate),
                mark_price=_dec(self._mark(t.pair, now, t.open_rate)),
                opened_at=t.open_date_utc,
            )
            for t in Trade.get_trades_proxy(is_open=True)
        ]

    def closed_trades(self) -> list[ClosedTrade]:
        return [
            ClosedTrade(
                pair=t.pair, closed_at=t.close_date_utc, realised_pnl=_dec(t.close_profit_abs)
            )
            for t in Trade.get_trades_proxy(is_open=False)
        ]

    def fees_paid(self) -> Decimal:
        trades = Trade.get_trades_proxy(is_open=True) + Trade.get_trades_proxy(is_open=False)
        return sum((_dec(t.fee_open_cost) + _dec(t.fee_close_cost) for t in trades), Decimal(0))

    def open_trade_ids(self) -> set[int]:
        return {int(t.id) for t in Trade.get_trades_proxy(is_open=True)}
