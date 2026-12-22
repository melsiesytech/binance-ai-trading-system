"""Features, regimes and the strategy registry (AI_INTELLIGENCE_SPECIFICATION.md,
STRATEGY_ENGINE_SPECIFICATION.md)."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import Field, model_validator

from trading_system.domain.enums import VOLATILITY_LABELS, RegimeLabel, StrategyStatus
from trading_system.domain.types import Money, Pair, Ratio, Record, Timeframe, UtcDatetime
from trading_system.domain.versions import SemVer, Sha256Hex, Slug

# May trade in dry-run when enabled (VALIDATED is the legacy name of PAPER).
LIVE_STATUSES = frozenset({StrategyStatus.PAPER, StrategyStatus.VALIDATED})
# Entering one of these is a promotion step: never allowed for a spec that was retired.
FORWARD_STATUSES = frozenset(
    {StrategyStatus.SCREENED, StrategyStatus.CONFIRMED, StrategyStatus.PAPER}
)


class InvalidTransition(ValueError):
    """A lifecycle change that the rules do not allow."""


class FeatureSnapshot(Record):
    observation_id: uuid.UUID
    pair: Pair
    timeframe: Timeframe
    as_of: UtcDatetime  # close time of the observed candle: nothing later may be used
    features: dict[str, Money]
    feature_set_version: SemVer


class RegimeClassification(Record):
    feature_snapshot_id: uuid.UUID
    model_version_id: uuid.UUID
    label: RegimeLabel
    confidence: Ratio
    supporting: dict[str, Money] = Field(default_factory=dict)
    valid_until: UtcDatetime
    volatility: RegimeLabel | None = None  # None: recorded before migration 0009

    @property
    def abstained(self) -> bool:
        return self.label is RegimeLabel.UNCERTAIN

    @model_validator(mode="after")
    def _validity(self) -> RegimeClassification:
        if self.valid_until <= self.recorded_at:
            raise ValueError("valid_until must be after recorded_at")
        return self

    @model_validator(mode="after")
    def _volatility_axis(self) -> RegimeClassification:
        allowed = VOLATILITY_LABELS | {RegimeLabel.UNCERTAIN}
        if self.volatility is not None and self.volatility not in allowed:
            raise ValueError(f"volatility cannot be {self.volatility.value}")
        return self


class StrategyDefinition(Record):
    """One row per version and status change; the newest row for a key is current."""

    strategy_key: Slug
    name: str = Field(min_length=1, max_length=100)
    version: SemVer
    category: Slug
    description: str = Field(max_length=2000)
    supported_regimes: list[RegimeLabel]
    timeframes: list[Timeframe]
    parameters: dict[str, Any]
    code_hash: Sha256Hex
    status: StrategyStatus
    enabled: bool
    config_version_id: uuid.UUID

    @property
    def eligible(self) -> bool:
        return self.status in LIVE_STATUSES and self.enabled


_S = StrategyStatus
ALLOWED_TRANSITIONS: frozenset[tuple[StrategyStatus, StrategyStatus]] = frozenset(
    {
        (_S.VALIDATED, _S.SUSPENDED),
        (_S.DRAFT, _S.RETIRED),
        (_S.BACKTESTED, _S.RETIRED),
        (_S.VALIDATED, _S.RETIRED),
        (_S.SUSPENDED, _S.RETIRED),
        (_S.DRAFT, _S.SCREENED),
        (_S.BACKTESTED, _S.SCREENED),
        (_S.SCREENED, _S.CONFIRMED),
        (_S.CONFIRMED, _S.PAPER),
        (_S.PAPER, _S.SUSPENDED),
        (_S.SUSPENDED, _S.PAPER),
        (_S.SCREENED, _S.RETIRED),
        (_S.CONFIRMED, _S.RETIRED),
        (_S.PAPER, _S.RETIRED),
    }
)


def _successor(current: StrategyDefinition, at: UtcDatetime, **changes: Any) -> StrategyDefinition:
    if at <= current.recorded_at:
        raise InvalidTransition("a new strategy row must be later than the current one")
    data = current.model_dump() | changes | {"id": uuid.uuid4(), "recorded_at": at}
    return StrategyDefinition.model_validate(data)


def transition(
    current: StrategyDefinition, to: StrategyStatus, at: UtcDatetime
) -> StrategyDefinition:
    """Return the next status row. Promotion evidence is checked by the caller (Phase 6);
    this only enforces the allowed order."""
    if (current.status, to) not in ALLOWED_TRANSITIONS:
        raise InvalidTransition(f"{current.status} -> {to} is not allowed")
    return _successor(current, at, status=to)


def revise(current: StrategyDefinition, at: UtcDatetime, **changes: Any) -> StrategyDefinition:
    """Any change to code, parameters, version or regimes resets the status to DRAFT."""
    if not changes:
        raise ValueError("revise needs at least one changed field")
    if "status" in changes:
        raise ValueError("use transition() to change status")
    if all(current.model_dump().get(k) == v for k, v in changes.items()):
        raise ValueError("revise changed nothing")
    return _successor(current, at, status=StrategyStatus.DRAFT, **changes)


class StrategyEvaluation(Record):
    strategy_definition_id: uuid.UUID
    regime_id: uuid.UUID
    pair: Pair
    eligible: bool
    score: Money
    reasons: list[str] = Field(default_factory=list)
