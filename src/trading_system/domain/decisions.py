"""Opportunities, trade proposals and risk decisions (RISK_MANAGEMENT_SPECIFICATION.md)."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import Field, model_validator

from trading_system.domain.enums import OrderSide, RiskOutcome
from trading_system.domain.types import (
    Money,
    Pair,
    Price,
    Record,
    Timeframe,
    UtcDatetime,
    Value,
)


class Opportunity(Record):
    evaluation_id: uuid.UUID
    pair: Pair
    rank: int = Field(ge=1)
    expected_edge_bps: Money
    reasons: list[str] = Field(default_factory=list)


class TradeProposal(Record):
    """A long-only entry proposal. ``idempotency_key`` makes a retried callback for the
    same strategy, pair and candle the same proposal."""

    opportunity_id: uuid.UUID
    strategy_definition_id: uuid.UUID
    pair: Pair
    timeframe: Timeframe
    side: Literal[OrderSide.BUY] = OrderSide.BUY
    candle_open_time: UtcDatetime
    entry_price: Price
    stop_price: Price
    proposed_notional: Price
    idempotency_key: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _stop_below_entry(self) -> TradeProposal:
        if self.stop_price >= self.entry_price:
            raise ValueError("stop_price must be below entry_price for a long entry")
        return self

    @staticmethod
    def key_for(
        strategy_key: str,
        strategy_version: str,
        pair: str,
        timeframe: str,
        candle_open_time: datetime,
        side: OrderSide = OrderSide.BUY,
    ) -> str:
        if candle_open_time.tzinfo is None or candle_open_time.utcoffset() is None:
            raise ValueError("candle_open_time must have a timezone (UTC)")
        parts = [
            strategy_key,
            strategy_version,
            pair,
            timeframe,
            candle_open_time.astimezone(UTC).isoformat(),
            side.value,
        ]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()


class RiskCheckResult(Value):
    code: str = Field(pattern=r"^[A-Z][A-Z0-9_]{1,63}$")
    passed: bool
    measured: Money | None = None
    limit: Money | None = None
    detail: str = ""


class RiskDecision(Record):
    proposal_id: uuid.UUID
    config_version_id: uuid.UUID
    engine_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    outcome: RiskOutcome
    checks: list[RiskCheckResult]
    approved_notional: Price | None = None
    inputs: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> RiskDecision:
        failed = [c for c in self.checks if not c.passed]
        if self.outcome is RiskOutcome.APPROVED:
            if not self.checks or failed:
                raise ValueError("APPROVED requires checks, all passed")
            if self.approved_notional is None:
                raise ValueError("APPROVED requires approved_notional")
        else:
            if not failed:
                raise ValueError(f"{self.outcome} requires at least one failed check")
            if self.approved_notional is not None:
                raise ValueError(f"{self.outcome} must not carry approved_notional")
        return self
