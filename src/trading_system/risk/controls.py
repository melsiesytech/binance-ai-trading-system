"""Owner controls: the global emergency stop and the latched drawdown breaker
(SECURITY_SPECIFICATION.md, RISK_MANAGEMENT_SPECIFICATION.md "Fail-safe behaviour").

State is the newest ``SystemEvent`` of each pair of kinds; the ledger is append-only,
so every change is a logged event with a reason and the state survives restarts.
Fail closed: if the ledger cannot be read, the stop counts as set and the breaker as
latched.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from trading_system.domain.events import SystemEvent
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.persistence.ledger import Ledger

STOP_SET = "risk.emergency_stop.set"
STOP_CLEARED = "risk.emergency_stop.cleared"
BREAKER_TRIPPED = "risk.breaker.tripped"
BREAKER_RESET = "risk.breaker.reset"

_STOP = (STOP_SET, STOP_CLEARED)
_BREAKER = (BREAKER_TRIPPED, BREAKER_RESET)


class ControlError(ValueError):
    """A control command was refused (no reason, or nothing to reset)."""


def _is(ledger: Ledger, kinds: tuple[str, str]) -> bool:
    event = ledger.latest_event(kinds)
    return event is not None and event.kind == kinds[0]


def emergency_stop_active(ledger: Ledger) -> bool:
    try:
        return _is(ledger, _STOP)
    except Exception:  # unreadable ledger: fail closed
        return True


def breaker_latched(ledger: Ledger) -> bool:
    try:
        return _is(ledger, _BREAKER)
    except Exception:  # unreadable ledger: fail closed
        return True


def status(ledger: Ledger) -> dict[str, bool]:
    try:
        return {
            "readable": True,
            "emergency_stop": _is(ledger, _STOP),
            "breaker_latched": _is(ledger, _BREAKER),
        }
    except Exception:
        return {"readable": False, "emergency_stop": True, "breaker_latched": True}


def _write(
    ledger: Ledger,
    kind: str,
    kinds: tuple[str, str],
    reason: str,
    now: datetime,
    extra: dict[str, Any] | None = None,
) -> SystemEvent:
    if not reason.strip():
        raise ControlError("a reason is required")
    latest = ledger.latest_event(kinds)
    # keep "newest wins" unambiguous even when two commands share a clock reading
    at = (
        now
        if latest is None or now > latest.recorded_at
        else latest.recorded_at + timedelta(microseconds=1)
    )
    event = SystemEvent(recorded_at=at, kind=kind, payload={**(extra or {}), "reason": reason})
    return ledger.record(event)


def set_emergency_stop(ledger: Ledger, on: bool, reason: str, now: datetime) -> SystemEvent:
    return _write(ledger, STOP_SET if on else STOP_CLEARED, _STOP, reason, now)


def trip_breaker(
    ledger: Ledger, reason: str, now: datetime, details: dict[str, str]
) -> SystemEvent:
    return _write(ledger, BREAKER_TRIPPED, _BREAKER, reason, now, details)


def reset_breaker(ledger: Ledger, reason: str, now: datetime) -> SystemEvent:
    """Owner decision D-27: the reset makes current equity the new peak. Current equity is
    the newest ``PortfolioSnapshot`` in the ledger, stored as ``peak_baseline``; with no
    snapshot there is nothing to measure from, so the reset is refused."""
    if not reason.strip():
        raise ControlError("a reason is required")
    if not _is(ledger, _BREAKER):
        raise ControlError("the breaker is not tripped")
    snapshot = ledger.latest(PortfolioSnapshot)
    if snapshot is None:
        raise ControlError("no portfolio snapshot to take the new peak from")
    return _write(
        ledger,
        BREAKER_RESET,
        _BREAKER,
        reason,
        now,
        {"peak_baseline": format(snapshot.equity.normalize(), "f")},
    )


def peak_baseline_after(ledger: Ledger, after: datetime | None) -> Decimal | None:
    """The newest reset's ``peak_baseline`` if that reset is later than ``after`` (the
    previous snapshot's time), else None. Pass the result to ``build_snapshot``."""
    event = ledger.latest_event((BREAKER_RESET,))
    if event is None or (after is not None and event.recorded_at <= after):
        return None
    raw = event.payload.get("peak_baseline")  # resets recorded before D-27 carry none
    return None if raw is None else Decimal(str(raw))
