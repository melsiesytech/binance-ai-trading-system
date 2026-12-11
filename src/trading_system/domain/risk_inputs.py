"""Inputs to the risk engine besides the proposal and the portfolio snapshot
(RISK_MANAGEMENT_SPECIFICATION.md, "Mandatory checks")."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from trading_system.domain.enums import DataQualityStatus
from trading_system.domain.intelligence import RegimeClassification, StrategyDefinition
from trading_system.domain.market import TradingPair
from trading_system.domain.types import (
    Amount,
    Money,
    Pair,
    Price,
    Ratio,
    Timeframe,
    UtcDatetime,
    Value,
)

FundamentalFlag = Literal["CLEAR", "BLOCK", "UNKNOWN"]
Correlation = Annotated[Money, Field(ge=-1, le=1)]


class MarketSnapshot(Value):
    """What the market looked like for the proposal's pair at decision time."""

    pair: TradingPair
    timeframe: Timeframe
    quality: DataQualityStatus
    last_closed_candle_open: UtcDatetime
    bid: Price
    ask: Price
    est_slippage: Ratio
    fundamental_flags: dict[str, FundamentalFlag]

    @model_validator(mode="after")
    def _book(self) -> MarketSnapshot:
        if self.ask < self.bid:
            raise ValueError("ask cannot be below bid")
        return self


class OpenTrade(Value):
    pair: Pair
    notional: Amount
    strategy_key: str


class ClosedResult(Value):
    closed_at: UtcDatetime
    pnl: Money


class RiskContext(Value):
    """Facts the checks need that are not in the proposal, portfolio or market."""

    trading_mode: str
    emergency_stop: bool
    breaker_latched: bool
    allowlist: frozenset[str]
    strategy: StrategyDefinition
    regime: RegimeClassification
    open_trades: list[OpenTrade]
    existing_proposal_keys: frozenset[str]
    recent_results: list[ClosedResult]
    """Newest first."""
    correlations: dict[str, Correlation]
    """Correlation of each other pair with the proposal's pair."""
    research: bool = False
    """Historical backtest only (owner decision 2026-12-11): DRAFT and BACKTESTED
    strategies may pass STRATEGY_ELIGIBLE. Never set outside a backtest."""

    @model_validator(mode="after")
    def _newest_first(self) -> RiskContext:
        times = [r.closed_at for r in self.recent_results]
        if times != sorted(times, reverse=True):
            raise ValueError("recent_results must be newest first")
        return self


__all__ = [
    "ClosedResult",
    "Correlation",
    "FundamentalFlag",
    "MarketSnapshot",
    "OpenTrade",
    "RiskContext",
]
