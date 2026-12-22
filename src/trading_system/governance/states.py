"""The one writer of status changes that carry evidence. Each change is one ledger
transaction of three rows: the new strategy row, its ``StrategyTransition`` and a system
event. Anything doubtful refuses (fail closed)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.governance import StrategyTransition
from trading_system.domain.intelligence import (
    FORWARD_STATUSES,
    LIVE_STATUSES,
    InvalidTransition,
    StrategyDefinition,
    transition,
)
from trading_system.domain.versions import ConfigVersion
from trading_system.evidence.trials import spec_hash
from trading_system.persistence.ledger import Ledger, LiveGuard, OwnerHold, StaleState
from trading_system.risk.controls import STOP_CLEARED, STOP_SET

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
FORCED = "governance.forced"
RELEASED = "governance.released"


@dataclass(frozen=True)
class RuleStamp:
    """The rule set and gate thresholds in force when a change was decided."""

    rules_sha256: str | None
    rules_signed: bool
    gate_thresholds_sha256: str | None


class TransitionRefused(ValueError):
    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def identity(ledger: Ledger, d: StrategyDefinition) -> str:
    """The spec hash of a strategy row, as ``validate`` and ``research parity`` compute it."""
    # Transitions out of FORWARD_STATUSES (suspension, retirement) need the identity too.
    # The refusal below cannot block them for a stored row: the foreign key on
    # config_version_id guarantees that the config version exists.
    config = ledger.get(ConfigVersion, d.config_version_id)
    if config is None:
        raise TransitionRefused(
            [f"config version {d.config_version_id} of {d.strategy_key} is missing"]
        )
    return spec_hash(d.strategy_key, d.version, config.config_hash, d.code_hash)


def ever_retired(ledger: Ledger, spec: str) -> bool:
    """Whether any strategy row with this spec hash was ever RETIRED. Read from the
    strategy rows, which every way of retiring writes."""
    retired = ledger.recorded_since(StrategyDefinition, _EPOCH, status=StrategyStatus.RETIRED)
    return any(identity(ledger, row) == spec for row in retired)


def apply_transition(
    ledger: Ledger,
    current: StrategyDefinition,
    to: StrategyStatus,
    *,
    trigger: Literal["rules", "owner"],
    rule: str,
    reason: str,
    evidence: Mapping[str, Any],
    stamp: RuleStamp,
    event_kind: str,
    now: datetime,
    event_payload: Mapping[str, Any] | None = None,
) -> tuple[StrategyDefinition, StrategyTransition]:
    """Move ``current`` to ``to``. Refused when the order is not allowed, when a retired
    spec would advance, or when ``current`` is no longer the newest row of its strategy.
    Entering PAPER is also refused, inside the same write, while another strategy is live
    or the kill switch is on: two promotions can never both reach PAPER. Leaving SUSPENDED
    for PAPER is refused, inside the same write, while the owner holds the suspension
    (``governance.owner.owner_forced``), so a force recorded after the caller's own read
    still wins."""
    try:
        row = transition(current, to, now)
    except InvalidTransition as exc:
        raise TransitionRefused([str(exc)]) from exc
    spec = identity(ledger, current)
    if to in FORWARD_STATUSES and ever_retired(ledger, spec):
        raise TransitionRefused(
            [f"spec {spec[:8]} was retired: a retired spec is never re-promoted"]
        )
    record = StrategyTransition(
        recorded_at=now,
        strategy_key=current.strategy_key,
        version=current.version,
        spec_hash=spec,
        definition_id=row.id,
        previous_definition_id=current.id,
        from_status=current.status,
        to_status=to,
        trigger=trigger,
        rule=rule,
        reason=reason,
        rules_sha256=stamp.rules_sha256,
        rules_signed=stamp.rules_signed,
        gate_thresholds_sha256=stamp.gate_thresholds_sha256,
        evidence=dict(evidence),
    )
    core = {
        "strategy": current.strategy_key,
        "version": current.version,
        "from": current.status.value,
        "to": to.value,
        "definition_id": str(row.id),
        "transition_id": str(record.id),
        "rule": rule,
        "reason": reason,
    }
    extra = dict(event_payload or {})
    overlap = sorted(core.keys() & extra.keys())
    if overlap:
        raise ValueError(f"event_payload must not overwrite core event keys: {', '.join(overlap)}")
    event = SystemEvent(recorded_at=now, kind=event_kind, payload={**core, **extra})
    guard = None
    if to in LIVE_STATUSES:
        hold = None
        if current.status is StrategyStatus.SUSPENDED:
            hold = OwnerHold(current.id, FORCED, RELEASED)
        guard = LiveGuard((STOP_SET, STOP_CLEARED), hold)
    try:
        ledger.record_all(
            [row, record, event],
            newest_check=(StrategyDefinition, {"strategy_key": current.strategy_key}, current.id),
            live_guard=guard,
        )
    except StaleState as exc:
        raise TransitionRefused([str(exc)]) from exc
    return row, record
