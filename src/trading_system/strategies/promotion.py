"""Owner-controlled strategy status changes (BACKTESTING_AND_VALIDATION.md; the Phase 8
evidence gate replaces D-31).

Nothing here runs by itself: every change is an owner command with a reason, written to the
ledger as a new strategy row plus a ``strategy.*`` system event. Promotion to VALIDATED is
refused unless the evidence gate (config/intelligence/gate.yaml) is signed by the owner and
calibrated for the current risk settings, the report (schema 2) belongs to exactly the
current strategy version, config and code, the ledger holds a granted holdout access for
that spec whose window is the report's holdout (every holdout trade inside it), the
perturbation runs are exactly those of the current parameters, and the gate, recomputed
here from the report's raw per-trade R and the trial registry, passes. The report's own
verdict is never trusted. The holdout evidence stored with the promotion is what dry-run
ranking uses; a changed strategy goes back to DRAFT and loses it."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.intelligence import InvalidTransition, StrategyDefinition, transition
from trading_system.domain.research import HoldoutAccess
from trading_system.domain.versions import ConfigVersion
from trading_system.evidence.gate import GateConfig, Verdict, evaluate_gate
from trading_system.evidence.inputs import (
    LEGACY_REPORT,
    SCHEMA,
    ReportRefused,
    gate_inputs_from,
    report_spec_hash,
    require_inside,
    trades_r,
)
from trading_system.intelligence.selection import Evidence, EvidenceEntry
from trading_system.persistence.ledger import Ledger

FIRST_USE = "holdout (first use)"
_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
PROMOTED = "strategy.promoted"
UNSIGNED = "gate not signed or not calibrated for the current risk settings"
NO_HOLDOUT_ACCESS = "no granted holdout access for this spec in the ledger"


class PromotionRefused(ValueError):
    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def check_promotion(
    report: dict[str, Any],
    current: StrategyDefinition,
    config_hash: str,
    cfg: GateConfig,
    ledger: Ledger,
    risk_max_drawdown: Decimal,
    risk_per_trade: Decimal,
) -> list[str]:
    """Every reason the report cannot promote ``current``; empty means it may. The gate is
    re-evaluated from the report's raw trades and the ledger; ``gate_v2`` is ignored."""
    if report.get("schema") != SCHEMA:
        return [LEGACY_REPORT]
    reasons: list[str] = []
    if not (cfg.owner_approved and cfg.calibrated_for(risk_max_drawdown, risk_per_trade)):
        reasons.append(UNSIGNED)
    if current.status is not StrategyStatus.BACKTESTED:
        reasons.append(f"status is {current.status.value}; only BACKTESTED can be promoted")
    for field, expected in (
        ("strategy", current.strategy_key),
        ("version", current.version),
        ("config_hash", config_hash),
        ("code_hash", current.code_hash),
    ):
        if report.get(field) != expected:
            label = field.replace("_", " ")
            reasons.append(f"report {label} does not match the current strategy")
    hold = report.get("holdout")
    if not hold:
        reasons.append("no holdout run in the report")
    else:
        if hold.get("label") != FIRST_USE:
            reasons.append(f"holdout is not a first use ({hold.get('label')})")
        if not hold.get("evidence"):
            reasons.append("holdout evidence is missing")
    params = current.parameters.get("values")
    if not isinstance(params, dict):
        reasons.append("the current strategy has no parameter values")
        return reasons
    try:
        spec = report_spec_hash(report)
        access = ledger.latest(HoldoutAccess, spec_hash=spec, granted=True)
        if access is None:
            reasons.append(NO_HOLDOUT_ACCESS)
        else:
            reasons += _holdout_window_reasons(report, access)
        inputs = gate_inputs_from(report, ledger, cfg, risk_max_drawdown, params=params)
        result = evaluate_gate(inputs, cfg, risk_max_drawdown)
    except NotImplementedError as exc:  # fail closed until Phase 11
        reasons.append(str(exc))
        return reasons
    except ReportRefused as exc:
        reasons.append(str(exc))
        return reasons
    except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError) as exc:
        reasons.append(f"report is malformed: {type(exc).__name__}: {exc}")
        return reasons
    if result.verdict is not Verdict.PASS:
        failing = [str(c["check"]) for c in result.checks if not c["passed"]]
        reasons.append(
            f"evidence gate verdict {result.verdict.value}; failing checks: {', '.join(failing)}"
        )
    return reasons


def _holdout_window_reasons(report: dict[str, Any], access: HoldoutAccess) -> list[str]:
    """The report's holdout must be the window the ledger granted for this spec, and every
    holdout trade must close inside it."""
    lo, hi = access.window_start, access.window_end
    granted = f"{lo:%Y%m%d}-{hi:%Y%m%d}"
    reasons = []
    shown = (report.get("holdout") or {}).get("range")
    if shown != granted:
        reasons.append(f"report holdout range {shown} is not the granted window {granted}")
    rows = report["trades_r"]["holdout_stressed"]
    if rows is not None:
        try:
            require_inside(trades_r(rows), lo, hi, "holdout", "granted holdout window")
        except ReportRefused as exc:
            reasons.append(str(exc))
    return reasons


# --- ledger commands (owner only) -------------------------------------------------------


def _current(ledger: Ledger, key: str) -> StrategyDefinition:
    row = ledger.latest(StrategyDefinition, strategy_key=key)
    if row is None:
        raise PromotionRefused([f"unknown strategy {key!r} in the ledger (start the bot once)"])
    return row


def _config_hash(ledger: Ledger, row: StrategyDefinition) -> str:
    cv = ledger.get(ConfigVersion, row.config_version_id)
    if cv is None:
        raise PromotionRefused(["the strategy's config version is missing from the ledger"])
    return cv.config_hash


def _read_report(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PromotionRefused([f"report is not valid JSON: {exc}"]) from exc
    if not isinstance(data, dict):
        raise PromotionRefused(["report is not a JSON object"])
    return data, hashlib.sha256(raw).hexdigest()


def _require_reason(reason: str) -> str:
    if not reason.strip():
        raise PromotionRefused(["a reason is required"])
    return reason.strip()


def _change(
    ledger: Ledger,
    row: StrategyDefinition,
    to: StrategyStatus,
    kind: str,
    payload: dict[str, Any],
    now: datetime,
) -> StrategyDefinition:
    try:
        new = transition(row, to, now)
    except InvalidTransition as exc:
        raise PromotionRefused([str(exc)]) from exc
    new = ledger.record(new)
    ledger.record(
        SystemEvent(
            recorded_at=now,
            kind=kind,
            payload={
                "strategy": row.strategy_key,
                "version": row.version,
                "from": row.status.value,
                "to": to.value,
                "definition_id": str(new.id),
                **payload,
            },
        )
    )
    return new


def mark_backtested(
    ledger: Ledger, key: str, report_path: Path, reason: str, now: datetime
) -> StrategyDefinition:
    """DRAFT → BACKTESTED: a validation report exists for exactly this version."""
    why = _require_reason(reason)
    row = _current(ledger, key)
    report, digest = _read_report(report_path)
    mismatched = [
        f
        for f, v in (
            ("strategy", row.strategy_key),
            ("version", row.version),
            ("config_hash", _config_hash(ledger, row)),
            ("code_hash", row.code_hash),
        )
        if report.get(f) != v
    ]
    if mismatched:
        raise PromotionRefused([f"report {', '.join(mismatched)} do not match the strategy"])
    payload = {"report": report_path.name, "report_sha256": digest, "reason": why}
    return _change(ledger, row, StrategyStatus.BACKTESTED, "strategy.backtested", payload, now)


def promote(
    ledger: Ledger,
    key: str,
    report_path: Path,
    reason: str,
    cfg: GateConfig,
    risk_max_drawdown: Decimal,
    risk_per_trade: Decimal,
    now: datetime,
) -> StrategyDefinition:
    """BACKTESTED → VALIDATED, only through ``check_promotion``. Stores the holdout
    evidence with the event; dry-run ranking reads it from there."""
    why = _require_reason(reason)
    row = _current(ledger, key)
    report, digest = _read_report(report_path)
    refused = check_promotion(
        report, row, _config_hash(ledger, row), cfg, ledger, risk_max_drawdown, risk_per_trade
    )
    if refused:
        raise PromotionRefused(refused)
    evidence = [
        EvidenceEntry.model_validate(e).model_dump(mode="json")
        for e in report["holdout"]["evidence"]
        if e.get("strategy_key") == key
    ]
    if not evidence:
        raise PromotionRefused(["holdout evidence has no entry for this strategy"])
    payload = {
        "report": report_path.name,
        "report_sha256": digest,
        "reason": why,
        "evidence": evidence,
        "holdout_metrics": report["holdout"].get("metrics", {}),
        "gate_thresholds_sha256": cfg.thresholds_sha256(),
        "thresholds": cfg.model_dump(mode="json"),
    }
    return _change(ledger, row, StrategyStatus.VALIDATED, PROMOTED, payload, now)


def suspend(ledger: Ledger, key: str, reason: str, now: datetime) -> StrategyDefinition:
    why = _require_reason(reason)
    row = _current(ledger, key)
    return _change(
        ledger, row, StrategyStatus.SUSPENDED, "strategy.suspended", {"reason": why}, now
    )


def retire(ledger: Ledger, key: str, reason: str, now: datetime) -> StrategyDefinition:
    why = _require_reason(reason)
    row = _current(ledger, key)
    return _change(ledger, row, StrategyStatus.RETIRED, "strategy.retired", {"reason": why}, now)


def evidence_for(ledger: Ledger, definitions: list[StrategyDefinition]) -> Evidence:
    """Holdout evidence of each VALIDATED, enabled definition, from the promotion event
    that created exactly that ledger row. Anything else contributes nothing."""
    entries: list[EvidenceEntry] = []
    for d in definitions:
        if not d.eligible:
            continue
        event = _promotion_event(ledger, d)
        if event is not None:
            entries += [EvidenceEntry.model_validate(e) for e in event.payload["evidence"]]
    return Evidence(entries=tuple(entries), basis="holdout")


def promoted_at(ledger: Ledger, d: StrategyDefinition) -> datetime | None:
    """When this exact version, config and code was promoted: the start of its dry-run."""
    event = _promotion_event(ledger, d)
    return None if event is None else event.recorded_at


def _promotion_event(ledger: Ledger, d: StrategyDefinition) -> SystemEvent | None:
    """The newest promotion of this exact version, config and code. A SUSPENDED →
    VALIDATED return keeps the evidence of that original promotion."""
    same = {
        str(r.id)
        for r in ledger.recorded_since(StrategyDefinition, _EPOCH, strategy_key=d.strategy_key)
        if r.status is StrategyStatus.VALIDATED
        and (r.version, r.code_hash, r.config_version_id)
        == (d.version, d.code_hash, d.config_version_id)
    }
    events = ledger.recorded_since(SystemEvent, _EPOCH, kind=PROMOTED)
    matching = [e for e in events if e.payload.get("definition_id") in same]
    return matching[0] if matching else None  # newest first
