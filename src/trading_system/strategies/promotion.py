"""Owner-controlled strategy status changes (BACKTESTING_AND_VALIDATION.md, D-31).

Nothing here runs by itself: every change is an owner command with a reason, written to the
ledger as a new strategy row plus a ``strategy.*`` system event. Promotion to VALIDATED is
refused unless the owner has approved the gate thresholds, the report belongs to exactly the
current strategy version, config and code, the in-sample gate passes, and the first use of
the holdout passes too. The holdout evidence stored with the promotion is what dry-run
ranking uses; a changed strategy goes back to DRAFT and loses it."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.intelligence import InvalidTransition, StrategyDefinition, transition
from trading_system.domain.versions import ConfigVersion
from trading_system.intelligence.selection import Evidence, EvidenceEntry
from trading_system.persistence.ledger import Ledger

FIRST_USE = "holdout (first use)"
_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
PROMOTED = "strategy.promoted"


class PromotionRefused(ValueError):
    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InSampleGate(_Strict):
    min_profit_factor_stressed: Decimal = Field(gt=0)
    max_drawdown: Decimal = Field(gt=0, le=1)
    min_trades: int = Field(ge=1)
    min_positive_windows: int = Field(ge=0)
    max_trade_share: Decimal = Field(gt=0, le=1)


class HoldoutGate(_Strict):
    min_profit_factor_stressed: Decimal = Field(gt=0)
    max_drawdown: Decimal = Field(gt=0, le=1)
    min_expectancy_r: Decimal


class PromotionConfig(_Strict):
    """``approved_sha256`` is the owner's sign-off on these exact thresholds: any later
    change to them, however small, withdraws the approval until the owner signs again."""

    approved_sha256: str | None = None
    in_sample: InSampleGate
    holdout: HoldoutGate

    def thresholds_sha256(self) -> str:
        block = self.model_dump(mode="json", include={"in_sample", "holdout"})
        return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()

    @property
    def owner_approved(self) -> bool:
        return self.approved_sha256 == self.thresholds_sha256()


def load_promotion(path: Path) -> PromotionConfig:
    return PromotionConfig.model_validate(yaml.safe_load(path.read_text()))


def _num(value: Any) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def _gt(value: Any, limit: Decimal) -> bool:
    v = _num(value)
    return v is not None and v > limit


def _lt(value: Any, limit: Decimal) -> bool:
    v = _num(value)
    return v is not None and v < limit


def check_promotion(
    report: dict[str, Any],
    current: StrategyDefinition,
    config_hash: str,
    cfg: PromotionConfig,
) -> list[str]:
    """Every reason the report cannot promote ``current``; empty means it may. Measured
    values are re-checked here against ``cfg``, never taken from the report's own verdict."""
    reasons: list[str] = []
    if not cfg.owner_approved:
        reasons.append(
            "promotion thresholds (D-31) are not approved by the owner, or changed since"
        )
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
    try:
        g, h = cfg.in_sample, cfg.holdout
        base, stressed = report["base"], report["stressed"]
        positive = sum(1 for w in report["windows"] if (w.get("expectancy_r") or 0) > 0)
        checks = [
            (
                "profit_factor_stressed",
                _gt(stressed["profit_factor"], g.min_profit_factor_stressed),
            ),
            ("max_drawdown", _lt(stressed["max_drawdown"], g.max_drawdown)),
            ("min_trades", int(base["trades"]) >= g.min_trades),
            ("positive_windows", positive >= g.min_positive_windows),
            (
                "max_trade_share",
                (s := _num(base["max_trade_share"])) is not None and s <= g.max_trade_share,
            ),
        ]
        reasons += [f"in-sample {name} fails the gate" for name, ok in checks if not ok]
        hold = report.get("holdout")
        if not hold:
            reasons.append("no holdout run in the report")
            return reasons
        if hold.get("label") != FIRST_USE:
            reasons.append(f"holdout is not a first use ({hold.get('label')})")
        hs, hm = hold["stressed"], hold["metrics"]
        if not _gt(hs["profit_factor"], h.min_profit_factor_stressed):
            reasons.append("holdout profit_factor_stressed fails the gate")
        if not _lt(hs["max_drawdown"], h.max_drawdown):
            reasons.append("holdout max_drawdown fails the gate")
        if not _gt(hm["expectancy_r"], h.min_expectancy_r):
            reasons.append("holdout expectancy fails the gate")
        if not hold.get("evidence"):
            reasons.append("holdout evidence is missing")
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        reasons.append(f"report is malformed: {type(exc).__name__}: {exc}")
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
    cfg: PromotionConfig,
    now: datetime,
) -> StrategyDefinition:
    """BACKTESTED → VALIDATED, only through ``check_promotion``. Stores the holdout
    evidence with the event; dry-run ranking reads it from there."""
    why = _require_reason(reason)
    row = _current(ledger, key)
    report, digest = _read_report(report_path)
    refused = check_promotion(report, row, _config_hash(ledger, row), cfg)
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
