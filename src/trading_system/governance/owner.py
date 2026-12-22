"""The owner's risk commands: the kill switch, forced demotion and release (spec 6.5), and
the retirement of a model (spec 6.6; replacing an ACTIVE model is only the owner's).

They work signed or unsigned and with the kill switch on, because they only reduce risk;
``release`` hands a strategy back to the rules, which still need forward evidence and open
promotion to reinstate it. None of them changes a limit, a signature or a config file.

A suspension is *owner-forced* (never reinstated automatically) when the owner made it, or
forced an existing rule suspension (``governance.forced``), and has not released it since
(``governance.released``). Both events name the SUSPENDED row by ``definition_id``."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal

from trading_system.domain.enums import ModelStatus, StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.governance import StrategyTransition
from trading_system.domain.intelligence import LIVE_STATUSES, StrategyDefinition
from trading_system.domain.models import ModelArtefact, ModelTransition
from trading_system.domain.versions import ModelVersion
from trading_system.governance.models import apply_model_transition
from trading_system.governance.states import (
    FORCED,
    RELEASED,
    RuleStamp,
    TransitionRefused,
    apply_transition,
)
from trading_system.models.registry import model_status
from trading_system.persistence.ledger import Ledger, StaleState
from trading_system.risk import controls

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_US = timedelta(microseconds=1)
_REASON_MAX = 500  # StrategyTransition.reason
_KINDS = {
    StrategyStatus.SUSPENDED: "strategy.suspended",
    StrategyStatus.RETIRED: "strategy.retired",
}


def kill_switch(ledger: Ledger, on: bool, reason: str, now: datetime) -> SystemEvent:
    """The emergency stop under its governance name (D-83): the same ``risk.emergency_stop.*``
    events, which the risk engine already reads."""
    return controls.set_emergency_stop(ledger, on, reason, now)


def _require_reason(reason: str) -> str:
    why = reason.strip()
    if not why:
        raise TransitionRefused(["a reason is required"])
    if len(why) > _REASON_MAX:
        raise TransitionRefused([f"the reason is longer than {_REASON_MAX} characters"])
    return why


def _current(ledger: Ledger, key: str) -> StrategyDefinition:
    row = ledger.latest(StrategyDefinition, strategy_key=key)
    if row is None:
        raise TransitionRefused([f"unknown strategy {key!r} in the ledger (start the bot once)"])
    return row


def _marks(ledger: Ledger, kind: str, d: StrategyDefinition) -> list[datetime]:
    """When each ``kind`` event of exactly this row was recorded."""
    return [
        e.recorded_at
        for e in ledger.recorded_since(SystemEvent, _EPOCH, kind=kind)
        if e.payload.get("definition_id") == str(d.id)
    ]


def owner_forced(ledger: Ledger, d: StrategyDefinition) -> bool:
    """Whether ``d``'s SUSPENDED row is held by the owner: the newest transition into it was
    the owner's, or a ``governance.forced`` event names it, and no release came after."""
    if d.status is not StrategyStatus.SUSPENDED:
        return False
    forced = _marks(ledger, FORCED, d)
    into = next(  # newest first
        (
            t
            for t in ledger.recorded_since(StrategyTransition, _EPOCH, strategy_key=d.strategy_key)
            if t.definition_id == d.id and t.to_status is StrategyStatus.SUSPENDED
        ),
        None,
    )
    if into is not None and into.trigger == "owner":
        forced.append(into.recorded_at)
    if not forced:
        return False
    return not any(at > max(forced) for at in _marks(ledger, RELEASED, d))


def _mark(
    ledger: Ledger, kind: str, d: StrategyDefinition, reason: str, now: datetime
) -> SystemEvent:
    """Record a force or release of ``d``, only while ``d`` is still the newest row of its
    strategy. It is later than every earlier mark, so "newest wins" stays unambiguous."""
    earlier = [d.recorded_at, *_marks(ledger, FORCED, d), *_marks(ledger, RELEASED, d)]
    event = SystemEvent(
        recorded_at=max(now, max(earlier) + _US),
        kind=kind,
        payload={"definition_id": str(d.id), "reason": reason},
    )
    try:
        ledger.record_all(
            [event],
            newest_check=(StrategyDefinition, {"strategy_key": d.strategy_key}, d.id),
        )
    except StaleState as exc:
        raise TransitionRefused([str(exc)]) from exc
    return event


def demote(
    ledger: Ledger,
    key: str,
    to: Literal["SUSPENDED", "RETIRED"],
    reason: str,
    now: datetime,
    stamp: RuleStamp,
) -> StrategyTransition | SystemEvent:
    """Forced demotion: SUSPENDED from PAPER or VALIDATED, RETIRED from anything but
    RETIRED. On a strategy that is already SUSPENDED, ``to="SUSPENDED"`` writes no
    transition: it records and returns a ``governance.forced`` ``SystemEvent``, so the rules
    never reinstate it until ``release``. Refusals raise ``TransitionRefused``."""
    why = _require_reason(reason)
    row = _current(ledger, key)
    target = StrategyStatus(to)
    if target is StrategyStatus.SUSPENDED:
        if row.status is StrategyStatus.SUSPENDED:
            return _mark(ledger, FORCED, row, why, now)
        if row.status not in LIVE_STATUSES:
            raise TransitionRefused(
                [f"status is {row.status.value}; only PAPER or VALIDATED can be suspended"]
            )
    _, change = apply_transition(
        ledger,
        row,
        target,
        trigger="owner",
        rule=f"owner.{to.lower()}",
        reason=why,
        evidence={},
        stamp=stamp,
        event_kind=_KINDS[target],
        now=max(now, row.recorded_at + _US),
    )
    return change


def release(ledger: Ledger, key: str, reason: str, now: datetime) -> SystemEvent:
    """Hand an owner-forced suspension back to the rules; reinstatement then needs forward
    evidence, like any suspension."""
    why = _require_reason(reason)
    row = _current(ledger, key)
    if not owner_forced(ledger, row):
        raise TransitionRefused(
            [f"{key} is {row.status.value}, not an owner-forced SUSPENDED: nothing to release"]
        )
    return _mark(ledger, RELEASED, row, why, now)


_OWNER_STAMP = RuleStamp(rules_sha256=None, rules_signed=False, gate_thresholds_sha256=None)


def retire_model(
    ledger: Ledger,
    name: str,
    version: str,
    reason: str,
    now: datetime,
    stamp: RuleStamp | None = None,
) -> ModelTransition:
    """RETIRED for the model ``name`` at ``version``, from any other status, signed or not
    (rule ``owner.retired``). ``stamp``: the rule set in force, recorded with the change
    (default: none recorded). Refusals raise ``TransitionRefused``."""
    why = _require_reason(reason)
    model = ledger.latest(ModelVersion, name=name, version=version)
    if model is None:
        raise TransitionRefused([f"unknown model {name}@{version} in the ledger"])
    artefacts = ledger.recorded_since(ModelArtefact, _EPOCH, model_version_id=model.id)
    if len(artefacts) != 1:
        raise TransitionRefused([f"{name}@{version} has {len(artefacts)} artefact records"])
    if model_status(ledger, model.id) is ModelStatus.RETIRED:
        raise TransitionRefused([f"{name}@{version} is already RETIRED"])
    return apply_model_transition(
        ledger,
        model,
        artefacts[0],
        ModelStatus.RETIRED,
        trigger="owner",
        rule="owner.retired",
        reason=why,
        evidence={},
        stamp=stamp or _OWNER_STAMP,
        now=now,
    )
