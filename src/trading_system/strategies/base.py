"""Shared strategy interface and rules (docs/STRATEGY_BASELINES.md, "Rules common to all")."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import pandas as pd

from trading_system.domain.enums import RegimeLabel

MAX_STOP_DISTANCE = 0.045
"""A setup whose stop is more than 4.5% below the entry emits no signal: at 100 USDT and
a 0.25% risk budget it would size below the exchange minimum."""

Params = Mapping[str, float]
Row = Mapping[str, Any]


@dataclass(frozen=True)
class TradeView:
    """What a strategy may know about its own open trade."""

    entry_price: float
    stop: float
    target: float | None
    hours_open: float
    highest_close: float


class StrategySpec(Protocol):
    key: str
    regimes: frozenset[RegimeLabel]

    def signals(self, features: pd.DataFrame, params: Params) -> pd.DataFrame:
        """Per row: ``entry`` (bool, on the closed candle), ``stop`` and ``target`` (price
        or NaN), plus any columns ``exit_reason`` reads. Causal: row t uses rows ≤ t."""
        ...

    def exit_reason(self, trade: TradeView, row: Row, params: Params) -> str | None: ...

    def trailing_stop(self, trade: TradeView, row: Row, params: Params) -> float | None: ...


def tradeable(entry: pd.Series, stop: pd.Series) -> pd.Series:
    distance = (entry - stop) / entry
    return (stop > 0) & (stop < entry) & (distance <= MAX_STOP_DISTANCE)


def time_stop(trade: TradeView, params: Params) -> bool:
    return trade.hours_open >= params["max_hours"]
