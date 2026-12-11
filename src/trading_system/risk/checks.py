"""Catalogue of risk checks and their severity. The decision outcome is the most severe
failed check: REVIEW (owner action) > REJECT > DEFER (retry later)."""

from __future__ import annotations

from enum import IntEnum

from trading_system.domain.enums import RiskOutcome


class Severity(IntEnum):
    DEFER = 1
    REJECT = 2
    REVIEW = 3


OUTCOME_FOR = {
    Severity.DEFER: RiskOutcome.DEFERRED,
    Severity.REJECT: RiskOutcome.REJECTED,
    Severity.REVIEW: RiskOutcome.REQUIRES_REVIEW,
}

_R, _D, _V = Severity.REJECT, Severity.DEFER, Severity.REVIEW
CHECKS: dict[str, Severity] = {
    "TRADING_MODE": _R,
    "EMERGENCY_STOP": _R,
    "DATA_STATUS": _D,
    "DATA_FRESH": _D,
    "ALLOWLIST": _R,
    "STRATEGY_ELIGIBLE": _R,
    "FUNDAMENTAL_BLOCK": _R,
    "REGIME_CONFIDENT": _R,
    "DUPLICATE_PROPOSAL": _R,
    "PAIR_ALREADY_OPEN": _R,
    "MAX_POSITIONS": _R,
    "PER_ASSET_CAP": _R,
    "TOTAL_EXPOSURE": _R,
    "DAILY_LOSS": _R,
    "WEEKLY_LOSS": _R,
    "DRAWDOWN_BREAKER": _V,
    "CONSECUTIVE_LOSS_COOLDOWN": _R,
    "SPREAD": _R,
    "SLIPPAGE": _R,
    "PRECISION": _R,
    "MIN_NOTIONAL": _R,
    "AVAILABLE_BALANCE": _R,
    "CORRELATED_EXPOSURE": _R,
    "STATE_CONSISTENT": _R,
    "RISK_ENGINE_FAULT": _R,
}
