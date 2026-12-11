"""Portfolio state and performance (PORTFOLIO_MANAGEMENT_SPECIFICATION.md)."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import Field, model_validator

from trading_system.domain.types import Amount, Money, Ratio, Record, UtcDatetime


class PortfolioSnapshot(Record):
    as_of: UtcDatetime
    cash: Amount
    positions_value: Amount
    equity: Amount
    available_cash: Amount
    realised_pnl: Money
    unrealised_pnl: Money
    fees_paid: Amount
    peak_equity: Amount
    day_start_equity: Amount
    week_start_equity: Amount
    open_positions: int = Field(ge=0)
    state_consistent: bool  # False = ledger and Freqtrade disagree: no new entries

    @model_validator(mode="after")
    def _invariants(self) -> PortfolioSnapshot:
        if self.equity != self.cash + self.positions_value:
            raise ValueError("equity must equal cash + positions_value")
        if self.available_cash > self.cash:
            raise ValueError("available_cash cannot exceed cash")
        if self.peak_equity < self.equity:
            raise ValueError("peak_equity cannot be below equity")
        return self


class PerformanceRecord(Record):
    strategy_definition_id: uuid.UUID
    period_start: UtcDatetime
    period_end: UtcDatetime
    trades: int = Field(ge=0)
    net_pnl: Money
    fees: Amount
    max_drawdown: Ratio
    metrics: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _period(self) -> PerformanceRecord:
        if self.period_end <= self.period_start:
            raise ValueError("period_end must be after period_start")
        return self
