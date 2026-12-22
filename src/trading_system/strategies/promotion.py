"""Owner-controlled strategy status changes (BACKTESTING_AND_VALIDATION.md; the Phase 8
evidence gate replaces D-31).

Nothing here runs by itself: every change is an owner command with a reason, written as one
ledger transaction of a new strategy row, its ``StrategyTransition`` and a ``strategy.*``
system event (``governance.states``). Promotion is CONFIRMED -> PAPER and is refused unless
the evidence gate (config/intelligence/gate.yaml) is signed by the owner and calibrated for
the current risk settings, the report (schema 2) belongs to exactly the current strategy
version, config and code, its stressed in-sample trades carry the regime and volatility of
each trade (the regime cells), the ledger holds a granted holdout access for that spec whose
window is the report's holdout (every holdout trade inside it) and a one-slot reference for
it (computed by the current engine over the current pair allowlist), the perturbation runs are
exactly those of the current parameters, and the gate, recomputed here from the report's raw
per-trade R, the trial registry and the newest full-allowlist parity check, passes. The
report's own verdict is never trusted. The owner's command also needs the governance rules
signed (``governance sign``), as every move into PAPER does, and the kill switch off. The
regime cells stored with the promotion (from the in-sample stressed trades) are what dry-run
ranking uses; a changed strategy goes back to DRAFT and loses them."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.governance import GovernanceEvidence
from trading_system.domain.intelligence import LIVE_STATUSES, StrategyDefinition
from trading_system.domain.research import HoldoutAccess
from trading_system.domain.versions import ConfigVersion
from trading_system.evidence.gate import GateConfig, Verdict, evaluate_gate
from trading_system.evidence.inputs import (
    LEGACY_REPORT,
    SCHEMA,
    ReportRefused,
    gate_inputs_from,
    latest_full_parity,
    report_spec_hash,
    require_inside,
    trades_r,
)
from trading_system.evidence.regime_cells import CellMap, CellParams, cell_trades, regime_cells
from trading_system.evidence.trials import selecting_trials, spec_hash
from trading_system.governance.provenance import reference_mismatch
from trading_system.governance.states import RuleStamp, TransitionRefused, apply_transition
from trading_system.intelligence.selection import CELLS_BASIS, Evidence, EvidenceEntry
from trading_system.persistence.ledger import Ledger
from trading_system.risk import controls

FIRST_USE = "holdout (first use)"
_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
PROMOTED = "strategy.promoted"
UNSIGNED = "gate not signed or not calibrated for the current risk settings"
NO_HOLDOUT_ACCESS = "no granted holdout access for this spec in the ledger"
NO_REFERENCE = "no one-slot reference for this spec (research governance reference)"
KILL_SWITCH = "kill switch is on"
GOVERNANCE_UNSIGNED = "governance rules are not signed (governance sign)"
NO_CELLS = (
    "report has no regime cells (stressed in-sample rows need regime and volatility; "
    "run validate again)"
)
NO_CELL_RULE = "governance rules lack regime_cells"
NO_REFERENCE_RULE = "governance rules unusable: the one-slot reference length cannot be checked"
_MALFORMED = (KeyError, TypeError, ValueError, AttributeError, ArithmeticError)
_REASON_MAX = 500  # StrategyTransition.reason


class PromotionRefused(ValueError):
    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def cells_for(report: dict[str, Any], cfg: GateConfig, params: CellParams) -> CellMap:
    """The regime cells of the report's stressed in-sample trades, bounded as the gate bounds
    its in-sample expectancy. A report without usable rows raises."""
    trades = cell_trades(report["trades_r"]["stressed"])
    if not trades:
        raise ValueError("no stressed in-sample trades")
    return regime_cells(
        trades,
        params,
        bound_confidence=cfg.in_sample.lower_bound_confidence,
        n_boot=cfg.bootstrap.samples,
        seed=cfg.bootstrap.seed,
    )


def _cells_or_refusal(
    report: dict[str, Any], cfg: GateConfig, params: CellParams | None
) -> tuple[list[dict[str, Any]], str | None]:
    if params is None:
        return [], NO_CELL_RULE
    try:
        return cells_for(report, cfg, params).to_json(), None
    except _MALFORMED as exc:  # the cause is shown: what to fix in the report
        return [], f"{NO_CELLS}: {type(exc).__name__}: {exc}"[:_REASON_MAX]


def check_promotion(
    report: dict[str, Any],
    current: StrategyDefinition,
    config_hash: str,
    cfg: GateConfig,
    ledger: Ledger,
    risk_max_drawdown: Decimal,
    risk_per_trade: Decimal,
    *,
    allowlist: Sequence[str],
    cell_params: CellParams | None,
    min_reference_trades: int | None,
) -> list[str]:
    """Every reason the report cannot promote ``current``; empty means it may. The gate is
    re-evaluated from the report's raw trades and the ledger; ``gate_v2`` is ignored.
    ``allowlist`` is the full pair allowlist: the reference must cover exactly it, and the
    gate's parity item judges the newest check over exactly it. ``cell_params`` is the signed
    rules' ``regime_cells`` section (None: the rules have none). ``min_reference_trades`` is
    the largest ``suspension.min_reference_trades`` of the rule sets suspension runs with
    (None: no usable rules, refused)."""
    if report.get("schema") != SCHEMA:
        return [LEGACY_REPORT]
    reasons: list[str] = []
    if not (cfg.owner_approved and cfg.calibrated_for(risk_max_drawdown, risk_per_trade)):
        reasons.append(UNSIGNED)
    if current.status is not StrategyStatus.CONFIRMED:
        reasons.append(f"status is {current.status.value}; only CONFIRMED can be promoted")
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
    try:
        _, missing = usable_reference(
            ledger, _spec_of(current, config_hash), allowlist, min_reference_trades
        )
        if missing is not None:
            reasons.append(missing)
    except ValueError as exc:  # a stored row that no longer validates: fail closed
        reasons.append(f"one-slot reference unusable: {type(exc).__name__}: {exc}")
    _, no_cells = _cells_or_refusal(report, cfg, cell_params)
    if no_cells is not None:
        reasons.append(no_cells)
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
        inputs = gate_inputs_from(
            report, ledger, cfg, risk_max_drawdown, params=params, allowlist=allowlist
        )
        result = evaluate_gate(inputs, cfg, risk_max_drawdown)
    except NotImplementedError as exc:  # no system comparison yet (D-44): fail closed
        reasons.append(str(exc))
        return reasons
    except ReportRefused as exc:
        reasons.append(str(exc))
        return reasons
    except _MALFORMED as exc:
        reasons.append(f"report is malformed: {type(exc).__name__}: {exc}")
        return reasons
    if result.verdict is not Verdict.PASS:
        failing = [str(c["check"]) for c in result.checks if not c["passed"]]
        reasons.append(
            f"evidence gate verdict {result.verdict.value}; failing checks: {', '.join(failing)}"
        )
    return reasons


def _spec_of(current: StrategyDefinition, config_hash: str) -> str:
    return spec_hash(current.strategy_key, current.version, config_hash, current.code_hash)


def usable_reference(
    ledger: Ledger, spec: str, allowlist: Sequence[str], min_reference_trades: int | None
) -> tuple[GovernanceEvidence | None, str | None]:
    """The newest one-slot reference of exactly this spec, if the current engine computed it
    over exactly ``allowlist`` and it has at least ``min_reference_trades`` trades (the
    governance rules' ``suspension.min_reference_trades``: a shorter one would suspend the
    strategy at once, D-76); else None and why. A mismatching or short newest one counts as
    missing (``research governance reference`` computes a new one). ``min_reference_trades``
    None (no usable rules) refuses: fail closed."""
    if min_reference_trades is None:
        return None, NO_REFERENCE_RULE
    ref = ledger.latest(GovernanceEvidence, kind="one_slot_reference", spec_hash=spec)
    if ref is None:
        return None, NO_REFERENCE
    why = reference_mismatch(ref, allowlist)
    if why is not None:
        return None, f"{NO_REFERENCE}; the newest one was {why}"
    if len(ref.trades) < min_reference_trades:
        return None, (
            f"{NO_REFERENCE}; the newest one has {len(ref.trades)} trades, the governance "
            f"rules need at least {min_reference_trades}"
        )
    return ref, None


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


def read_report(path: Path) -> tuple[dict[str, Any], str]:
    """The report as a JSON object and the sha256 of its bytes."""
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PromotionRefused([f"report is not valid JSON: {exc}"]) from exc
    if not isinstance(data, dict):
        raise PromotionRefused(["report is not a JSON object"])
    return data, hashlib.sha256(raw).hexdigest()


def _require_reason(reason: str) -> str:
    why = reason.strip()
    if not why:
        raise PromotionRefused(["a reason is required"])
    if len(why) > _REASON_MAX:
        raise PromotionRefused([f"the reason is longer than {_REASON_MAX} characters"])
    return why


def _change(
    ledger: Ledger,
    row: StrategyDefinition,
    to: StrategyStatus,
    *,
    rule: str,
    reason: str,
    evidence: dict[str, Any],
    stamp: RuleStamp,
    kind: str,
    now: datetime,
    payload: dict[str, Any] | None = None,
) -> StrategyDefinition:
    try:
        new, _ = apply_transition(
            ledger,
            row,
            to,
            trigger="owner",
            rule=rule,
            reason=reason,
            evidence=evidence,
            stamp=stamp,
            event_kind=kind,
            now=now,
            event_payload=payload,
        )
    except TransitionRefused as exc:
        raise PromotionRefused(exc.reasons) from exc
    return new


def promotion_payload(
    report: dict[str, Any],
    digest: str,
    report_name: str,
    key: str,
    cfg: GateConfig,
    reference_id: uuid.UUID,
    *,
    cells: list[dict[str, Any]],
) -> dict[str, Any]:
    """What a ``strategy.promoted`` event carries besides the transition itself. The regime
    cells in it are what dry-run ranking reads; the holdout evidence is the record of the
    holdout look."""
    if not cells:
        raise PromotionRefused([NO_CELLS])
    evidence = [
        EvidenceEntry.model_validate(e).model_dump(mode="json")
        for e in report["holdout"]["evidence"]
        if e.get("strategy_key") == key
    ]
    if not evidence:
        raise PromotionRefused(["holdout evidence has no entry for this strategy"])
    return {
        "report": report_name,
        "report_sha256": digest,
        "evidence": evidence,
        "cells": cells,
        "holdout_metrics": report["holdout"].get("metrics", {}),
        "gate_thresholds_sha256": cfg.thresholds_sha256(),
        "thresholds": cfg.model_dump(mode="json"),
        "reference_id": str(reference_id),
    }


def promotion_record(
    ledger: Ledger,
    row: StrategyDefinition,
    spec: str,
    report: dict[str, Any],
    digest: str,
    report_name: str,
    cfg: GateConfig,
    *,
    allowlist: Sequence[str],
    cell_params: CellParams | None,
    min_reference_trades: int | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The transition evidence and the ``strategy.promoted`` event payload of a promotion that
    ``check_promotion`` allowed. ``parity_id`` names the newest parity check over exactly the
    full pair ``allowlist`` (as ``confirm.parity`` uses it), never a narrowed one."""
    reference, missing = usable_reference(ledger, spec, allowlist, min_reference_trades)
    if reference is None:  # checked by check_promotion; the ledger is append-only
        raise PromotionRefused([missing or NO_REFERENCE])
    cells, no_cells = _cells_or_refusal(report, cfg, cell_params)
    if no_cells is not None:
        raise PromotionRefused([no_cells])
    payload = promotion_payload(
        report, digest, report_name, row.strategy_key, cfg, reference.id, cells=cells
    )
    parity = latest_full_parity(ledger, spec, allowlist)
    trials = selecting_trials(ledger)
    evidence = {
        "report": report_name,
        "report_sha256": digest,
        "reference_id": str(reference.id),
        "parity_id": None if parity is None else str(parity.id),
        "trial_ids": [str(t.id) for t in trials if t.spec_hash == spec],
        "selecting_trials": len(trials),
        "holdout_metrics": payload["holdout_metrics"],
    }
    return evidence, payload


def promote(
    ledger: Ledger,
    key: str,
    report_path: Path,
    reason: str,
    cfg: GateConfig,
    risk_max_drawdown: Decimal,
    risk_per_trade: Decimal,
    now: datetime,
    *,
    stamp: RuleStamp,
    allowlist: Sequence[str],
    cell_params: CellParams | None,
    min_reference_trades: int | None,
) -> StrategyDefinition:
    """CONFIRMED -> PAPER, only through ``check_promotion``, with the governance rules signed
    and the kill switch off. ``stamp`` is the rule state in force (``governance.rules.stamp``):
    its ``rules_signed`` needs the file and the newest ``governance.signed`` event to agree
    and that event's snapshot to be usable. Without the signature an unsigned edit could
    loosen the suspension rules for the strategy entering PAPER. ``allowlist`` is the full
    pair allowlist (``config/freqtrade/pairs.json``). The write itself re-checks that no
    strategy is live and the kill switch is off (``governance.states.apply_transition``)."""
    why = _require_reason(reason)
    row = _current(ledger, key)
    report, digest = read_report(report_path)
    config_hash = _config_hash(ledger, row)
    refused = check_promotion(
        report,
        row,
        config_hash,
        cfg,
        ledger,
        risk_max_drawdown,
        risk_per_trade,
        allowlist=allowlist,
        cell_params=cell_params,
        min_reference_trades=min_reference_trades,
    )
    if not stamp.rules_signed:
        refused.append(GOVERNANCE_UNSIGNED)
    if controls.emergency_stop_active(ledger):  # an unreadable ledger counts as on
        refused.append(KILL_SWITCH)
    if refused:
        raise PromotionRefused(refused)
    evidence, payload = promotion_record(
        ledger,
        row,
        _spec_of(row, config_hash),
        report,
        digest,
        report_path.name,
        cfg,
        allowlist=allowlist,
        cell_params=cell_params,
        min_reference_trades=min_reference_trades,
    )
    return _change(
        ledger,
        row,
        StrategyStatus.PAPER,
        rule="owner.promote",
        reason=why,
        evidence=evidence,
        stamp=stamp,
        kind=PROMOTED,
        now=now,
        payload=payload,
    )


def evidence_for(ledger: Ledger, definitions: list[StrategyDefinition]) -> Evidence:
    """The regime cells of each live (PAPER, legacy VALIDATED), enabled definition, from the
    promotion event of exactly that spec. Anything else, including a promotion recorded
    without cells, contributes nothing."""
    entries: list[EvidenceEntry] = []
    for d in definitions:
        if not d.eligible:
            continue
        event = _promotion_event(ledger, d)
        if event is None:
            continue
        entries += [
            EvidenceEntry(
                strategy_key=d.strategy_key,
                regime=c["trend"],
                volatility=c["volatility"],
                expectancy_r=c["mean_r"],
                trades=c["trades"],
                lower_bound_r=c["lower_bound_r"],
            )
            for c in event.payload.get("cells", [])
        ]
    return Evidence(entries=tuple(entries), basis=CELLS_BASIS)


def promoted_at(ledger: Ledger, d: StrategyDefinition) -> datetime | None:
    """When this exact version, config and code was promoted: the start of its dry-run."""
    event = _promotion_event(ledger, d)
    return None if event is None else event.recorded_at


def _promotion_event(ledger: Ledger, d: StrategyDefinition) -> SystemEvent | None:
    """The newest promotion of this exact version, config and code. A SUSPENDED -> PAPER
    return keeps the evidence of that original promotion."""
    same = {
        str(r.id)
        for r in ledger.recorded_since(StrategyDefinition, _EPOCH, strategy_key=d.strategy_key)
        if r.status in LIVE_STATUSES
        and (r.version, r.code_hash, r.config_version_id)
        == (d.version, d.code_hash, d.config_version_id)
    }
    events = ledger.recorded_since(SystemEvent, _EPOCH, kind=PROMOTED)
    matching = [e for e in events if e.payload.get("definition_id") in same]
    return matching[0] if matching else None  # newest first
