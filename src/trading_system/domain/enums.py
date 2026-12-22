"""Enumerations shared by domain records. Values are stored verbatim in the ledger."""

from __future__ import annotations

from enum import StrEnum

from trading_system.data.quality import DataStatus as DataQualityStatus


class RegimeLabel(StrEnum):
    TREND_UP = "TREND_UP"
    TREND_DOWN = "TREND_DOWN"
    RANGE = "RANGE"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    LOW_VOLATILITY = "LOW_VOLATILITY"
    BREAKOUT = "BREAKOUT"
    STRESS = "STRESS"
    LOW_LIQUIDITY = "LOW_LIQUIDITY"
    UNCERTAIN = "UNCERTAIN"  # the classifier abstained


class StrategyStatus(StrEnum):
    DRAFT = "DRAFT"
    # Legacy (Phase 6). Stored rows are append-only, so the values stay readable; no
    # transition enters them once Phase 11 is complete.
    BACKTESTED = "BACKTESTED"
    VALIDATED = "VALIDATED"
    SCREENED = "SCREENED"
    CONFIRMED = "CONFIRMED"
    PAPER = "PAPER"
    SUSPENDED = "SUSPENDED"
    RETIRED = "RETIRED"


class RiskOutcome(StrEnum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    DEFERRED = "DEFERRED"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(StrEnum):
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class PositionStatus(StrEnum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


__all__ = [
    "DataQualityStatus",
    "OrderSide",
    "OrderStatus",
    "PositionStatus",
    "RegimeLabel",
    "RiskOutcome",
    "StrategyStatus",
]
