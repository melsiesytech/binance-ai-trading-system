"""The governance rule set (config/intelligence/governance.yaml), its hash and signature.

The rules are signed only when the file's ``approved_sha256`` is the hash of its current
values and the newest ``governance.signed`` ledger event is for that same hash. That event
(``signed_payload``) also holds the signed rule set and the code version it was signed with,
which suspension and retirement keep using while the file is unsigned or unusable, also after
a code upgrade. Promotion is open only when ``freeze_reasons`` is empty. The gate
thresholds hash the event records (``gate_thresholds_sha256``) must also still be gate.yaml's,
or promotion is frozen; suspension and retirement are unaffected. Nothing here writes the file
or the ledger."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from trading_system.evidence.gate import GateConfig
from trading_system.evidence.regime_cells import CellParams
from trading_system.governance.states import RuleStamp
from trading_system.persistence.ledger import Ledger
from trading_system.strategies import promotion

# Version of the code that applies the rules. Bump it whenever the meaning of a rule changes:
# it is inside the rules hash, so a code change voids the signature.
GOVERNANCE_CODE_VERSION = "13.0"
SIGNED = "governance.signed"
_APPROVED = "approved_sha256"
UNUSABLE_SNAPSHOT = "last signed rules unusable: re-sign required"
GATE_CHANGED = "gate thresholds changed since governance signing"
SECTIONS_MISSING = "governance rules lack the regime_cells or models section"


def snapshot_sha256(rules: dict[str, Any], code_version: str) -> str:
    """The rules hash of a raw rules dict under ``code_version``: sha256 over every value
    except ``approved_sha256``, plus the version. A stored snapshot is checked with the
    version it was signed with, not the current one."""
    block = {key: value for key, value in rules.items() if key != _APPROVED}
    block["governance_code_version"] = code_version
    return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScreenRule(_Strict):
    min_trades: int = Field(ge=1, strict=True)
    min_expectancy_r: Decimal


class SuspensionRule(_Strict):
    """The CUSUM shortfall rule (D-82): suspend once the running shortfall of the dry-run
    trades against ``bar_r`` exceeds ``threshold_sd`` times the reference's trade SD."""

    min_dry_run_trades: int = Field(ge=1, strict=True)
    method: Literal["cusum"]
    bar_r: Decimal = Field(ge=-1, le=1)
    threshold_sd: Decimal = Field(gt=0, le=100)
    min_reference_trades: int = Field(ge=2, strict=True)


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


class RegimeCellRule(_Strict):
    confidence: Decimal = Field(ge=Decimal("0.5"), lt=1)
    min_cell_trades: int = Field(ge=2, strict=True)

    def params(self) -> CellParams:
        return CellParams(self.confidence, self.min_cell_trades)


class AdoptionCalibrationTargets(_Strict):
    runs: int = Field(ge=1, strict=True)
    seed: int = Field(ge=0, strict=True)
    trades_per_fold: int = Field(ge=1, strict=True)
    weeks_per_fold: int = Field(ge=2, strict=True)
    win_r: Decimal = Field(gt=0)
    loss_r: Decimal = Field(lt=0)
    planted_edge_r: Decimal = Field(gt=0)
    planted_accuracy: Decimal = Field(gt=Decimal("0.5"), le=1)
    keep_share: Decimal = Field(gt=0, lt=1)
    max_null_adoptions: int = Field(ge=0, strict=True)
    min_power_adoptions: int = Field(ge=1, strict=True)

    @model_validator(mode="after")
    def _edge_between_outcomes(self) -> AdoptionCalibrationTargets:
        if not (self.planted_edge_r < self.win_r and -self.planted_edge_r > self.loss_r):
            raise ValueError("planted_edge_r and its negative must be between loss_r and win_r")
        return self


class ModelRule(_Strict):
    folds: int = Field(ge=1, strict=True)
    min_folds_improved: int = Field(ge=1, strict=True)
    embargo_hours: int = Field(ge=0, strict=True)
    min_fold_trades: int = Field(ge=1, strict=True)
    lower_bound_confidence: Decimal = Field(ge=Decimal("0.5"), lt=1)
    pooled_confidence: Decimal = Field(ge=Decimal("0.5"), lt=1)
    bootstrap_samples: int = Field(ge=100, strict=True)
    seed: int = Field(ge=0, strict=True)
    max_ladders_per_window: int = Field(ge=1, strict=True)
    calibration: AdoptionCalibrationTargets

    @model_validator(mode="after")
    def _folds_suffice(self) -> ModelRule:
        if self.min_folds_improved > self.folds:
            raise ValueError("min_folds_improved must be at most folds")
        return self


class GovernanceRules(_Strict):
    approved_sha256: str | None = None
    screen: ScreenRule
    suspension: SuspensionRule
    reinstatement: ReinstatementRule
    retirement: RetirementRule
    replay: ReplayTargets
    # Optional so that a rule set signed under 11.0 still validates for suspension and
    # retirement; a current file without them freezes promotion.
    regime_cells: RegimeCellRule | None = None
    models: ModelRule | None = None

    def rules_sha256(self) -> str:
        """sha256 over every value except ``approved_sha256``, plus
        ``GOVERNANCE_CODE_VERSION``."""
        return snapshot_sha256(self.model_dump(mode="json"), GOVERNANCE_CODE_VERSION)


def signed_payload(rules: GovernanceRules) -> dict[str, Any]:
    """The rule part of a ``governance.signed`` event's payload (the signing command may add
    further keys)."""
    return {
        "rules_sha256": rules.rules_sha256(),
        "governance_code_version": GOVERNANCE_CODE_VERSION,
        "rules": rules.model_dump(mode="json", exclude={_APPROVED}),
    }


def _snapshot(payload: dict[str, Any]) -> GovernanceRules | None:
    """The rules stored in a signed event, or None if they do not hash to what the event
    says under its own code version, or no longer validate."""
    raw, version = payload.get("rules"), payload.get("governance_code_version")
    if not isinstance(raw, dict) or not isinstance(version, str):
        return None
    if snapshot_sha256(raw, version) != payload.get("rules_sha256"):
        return None
    try:
        return GovernanceRules.model_validate(raw)
    except ValueError:
        return None


def load_rules(path: Path) -> GovernanceRules:
    return GovernanceRules.model_validate(yaml.safe_load(path.read_text()))


@dataclass(frozen=True)
class RuleState:
    """``current``: the file's rules, or None with ``error``. ``signed_snapshot``: the rules
    stored in the newest ``governance.signed`` event (``approved_sha256`` is None there), only
    if intact and still valid. ``signed``: file and newest event both carry the current hash
    and the snapshot is usable. ``snapshot_unusable``: a signed event exists but its snapshot
    is not usable. ``signed_sha256``: the hash that event names. ``signed_event``: a signed event
    exists; ``signed_gate_sha256``: the gate thresholds hash it records."""

    current: GovernanceRules | None
    error: str | None
    signed_snapshot: GovernanceRules | None
    signed: bool
    snapshot_unusable: bool
    signed_sha256: str | None
    signed_event: bool = False
    signed_gate_sha256: str | None = None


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
    if not isinstance(stored_hash, str):
        stored_hash = None
    snapshot = None if event is None else _snapshot(event.payload)
    signed = (
        current is not None
        and snapshot is not None
        and current.approved_sha256 == current.rules_sha256() == stored_hash
    )
    unusable = event is not None and snapshot is None
    gate_hash = None if event is None else event.payload.get("gate_thresholds_sha256")
    if not isinstance(gate_hash, str):
        gate_hash = None
    return RuleState(
        current, error, snapshot, signed, unusable, stored_hash, event is not None, gate_hash
    )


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
        if state.signed_sha256 != current:
            reasons.append("no governance.signed ledger event for the current rules")
    if state.snapshot_unusable:
        reasons.append(UNUSABLE_SNAPSHOT)
    if state.current is not None and (
        state.current.regime_cells is None or state.current.models is None
    ):
        reasons.append(SECTIONS_MISSING)
    # an event without the hash counts as changed (fail closed)
    if (
        state.signed_event
        and gate is not None
        and state.signed_gate_sha256 != gate.thresholds_sha256()
    ):
        reasons.append(GATE_CHANGED)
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
