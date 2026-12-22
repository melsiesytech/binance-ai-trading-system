"""The governance rule set (config/intelligence/governance.yaml), its hash and signature.

The rules are signed only when the file's ``approved_sha256`` is the hash of its current
values and the newest ``governance.signed`` ledger event is for that same hash. That event
also holds the signed rule set, which suspension and retirement keep using while the file
is unsigned or unusable. Promotion is open only when ``freeze_reasons`` is empty. Nothing
here writes the file or the ledger."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from trading_system.evidence.gate import GateConfig
from trading_system.governance.states import RuleStamp
from trading_system.persistence.ledger import Ledger
from trading_system.strategies import promotion

# Version of the code that applies the rules. Bump it whenever the meaning of a rule changes:
# it is inside the rules hash, so a code change voids the signature.
GOVERNANCE_CODE_VERSION = "11.0"
SIGNED = "governance.signed"
_APPROVED = "approved_sha256"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScreenRule(_Strict):
    min_trades: int = Field(ge=1, strict=True)
    min_expectancy_r: Decimal


class SuspensionRule(_Strict):
    min_dry_run_trades: int = Field(ge=1, strict=True)
    percentile: Decimal = Field(gt=0, le=Decimal("0.5"))
    bootstrap_samples: int = Field(ge=100, strict=True)
    seed: int = Field(ge=0, strict=True)


class ReinstatementRule(_Strict):
    min_forward_trades: int = Field(ge=1, strict=True)
    lower_bound_confidence: Decimal = Field(ge=Decimal("0.5"), lt=1)
    min_lower_bound_r: Decimal
    bootstrap_samples: int = Field(ge=100, strict=True)
    seed: int = Field(ge=0, strict=True)
    forward_every_days: int = Field(ge=1, strict=True)


class RetirementRule(_Strict):
    max_suspensions: int = Field(ge=1, strict=True)
    max_suspended_days: int = Field(ge=1, strict=True)


class ReplayTargets(_Strict):
    runs: int = Field(ge=1, strict=True)
    seed: int = Field(ge=0, strict=True)
    years: int = Field(ge=1, strict=True)
    trades_per_week: int = Field(ge=1, strict=True)
    win_r: Decimal = Field(gt=0)
    loss_r: Decimal = Field(lt=0)
    reference_edge_r: Decimal
    decayed_edge_r: Decimal
    decay_after_trades: int = Field(ge=1, strict=True)
    max_trades_to_suspend: int = Field(ge=1, strict=True)
    min_detections: int = Field(ge=1, strict=True)
    max_false_suspensions: int = Field(ge=0, strict=True)

    @model_validator(mode="after")
    def _edges_between_outcomes(self) -> ReplayTargets:
        for name in ("reference_edge_r", "decayed_edge_r"):
            if not self.loss_r < getattr(self, name) < self.win_r:
                raise ValueError(f"{name} must be between loss_r and win_r")
        return self


class GovernanceRules(_Strict):
    approved_sha256: str | None = None
    screen: ScreenRule
    suspension: SuspensionRule
    reinstatement: ReinstatementRule
    retirement: RetirementRule
    replay: ReplayTargets

    def rules_sha256(self) -> str:
        """sha256 over every value except ``approved_sha256``, plus
        ``GOVERNANCE_CODE_VERSION``."""
        block = self.model_dump(mode="json", exclude={_APPROVED})
        block["governance_code_version"] = GOVERNANCE_CODE_VERSION
        return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()


def load_rules(path: Path) -> GovernanceRules:
    return GovernanceRules.model_validate(yaml.safe_load(path.read_text()))


@dataclass(frozen=True)
class RuleState:
    """``current``: the file's rules, or None with ``error``. ``signed_snapshot``: the rules
    stored in the newest ``governance.signed`` event, only if they still hash to what that
    event says. ``signed``: file and newest event both carry the current hash."""

    current: GovernanceRules | None
    error: str | None
    signed_snapshot: GovernanceRules | None
    signed: bool


def rule_state(path: Path, ledger: Ledger) -> RuleState:
    """An unusable file is reported in the state; an unreadable ledger raises."""
    current: GovernanceRules | None = None
    error: str | None = None
    try:
        current = load_rules(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    event = ledger.latest_event([SIGNED])
    stored_hash = None if event is None else event.payload.get("rules_sha256")
    snapshot: GovernanceRules | None = None
    if event is not None:
        try:
            stored = GovernanceRules.model_validate(event.payload.get("rules"))
        except ValueError:
            pass
        else:
            if stored.rules_sha256() == stored_hash:
                snapshot = stored
    signed = (
        current is not None and current.approved_sha256 == current.rules_sha256() == stored_hash
    )
    return RuleState(current, error, snapshot, signed)


def stamp(state: RuleState, gate: GateConfig | None) -> RuleStamp:
    """The current file's rules and gate thresholds, as recorded with a status change."""
    return RuleStamp(
        rules_sha256=None if state.current is None else state.current.rules_sha256(),
        rules_signed=state.signed,
        gate_thresholds_sha256=None if gate is None else gate.thresholds_sha256(),
    )


def freeze_reasons(
    state: RuleState,
    gate: GateConfig | None,
    risk_max_drawdown: Decimal,
    risk_per_trade: Decimal,
    kill_switch_on: bool,
) -> list[str]:
    """Every reason no strategy may be promoted; empty means promotion is open."""
    reasons: list[str] = []
    if state.current is None:
        reasons.append(f"governance rules unusable: {state.error}")
    elif not state.signed:
        current = state.current.rules_sha256()
        if state.current.approved_sha256 != current:
            reasons.append(
                "governance rules not signed (approved_sha256 does not match the current rules)"
            )
        if state.signed_snapshot is None or state.signed_snapshot.rules_sha256() != current:
            reasons.append("no governance.signed ledger event for the current rules")
    if gate is None or not (
        gate.owner_approved and gate.calibrated_for(risk_max_drawdown, risk_per_trade)
    ):
        reasons.append(promotion.UNSIGNED)
    if kill_switch_on:
        reasons.append("kill switch is on")
    return reasons


def promotion_open(
    state: RuleState,
    gate: GateConfig | None,
    risk_max_drawdown: Decimal,
    risk_per_trade: Decimal,
    kill_switch_on: bool,
) -> bool:
    return not freeze_reasons(state, gate, risk_max_drawdown, risk_per_trade, kill_switch_on)
