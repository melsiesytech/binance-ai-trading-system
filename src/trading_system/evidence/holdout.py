"""Holdout guard (spec 6.4): the untouched holdout window and who may look at it.

The window is the most recent ``span`` of data before a fixed anchor, rolled forward in
whole quarters (``roll``) as time passes. The anchor is recorded once in the ledger as a
``holdout.anchored`` system event, so the window cannot be moved by re-running anything.
A strategy specification (spec hash) gets at most one granted access, ever; a window gets
at most ``max_per_window`` granted accesses across all specs. A strategy that has
used data inside the window, in any version, in-sample or in a holdout look, is refused until
the window has rolled past that data (D-42, D-97). Every request, granted or refused, is an
append-only ``HoldoutAccess`` row."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from trading_system.domain.events import SystemEvent
from trading_system.domain.research import HoldoutAccess, ResearchTrial
from trading_system.evidence.trials import spec_hash
from trading_system.persistence.ledger import Ledger

ANCHOR_KIND = "holdout.anchored"
LEGACY_CODE_HASH = "legacy"
LEGACY_REASON = "imported from holdout-log.jsonl"
# The one holdout length for validate, the screener, model training and governance: gate.yaml
# must name the same values (gate.HoldoutGate refuses others), or research would read holdout
# data. Four rolls of 91 days, about 12 months (D-42).
SPAN = timedelta(days=364)
ROLL = timedelta(days=91)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class HoldoutWindow:
    start: datetime
    end: datetime


class HoldoutRefused(ValueError):
    """The holdout may not be looked at; the refusal is already recorded."""


def current_window(
    anchor_end: datetime, now: datetime, span: timedelta = SPAN, roll: timedelta = ROLL
) -> HoldoutWindow:
    """The window in force at ``now``: its end is ``anchor_end`` plus the number of whole
    ``roll`` periods elapsed since (never before the anchor), its start ``span`` earlier."""
    k = max(0, (now - anchor_end) // roll)
    end = anchor_end + k * roll
    return HoldoutWindow(start=end - span, end=end)


def _day(at: datetime) -> datetime:
    at = at.astimezone(UTC)
    return datetime(at.year, at.month, at.day, tzinfo=UTC)


def recorded_anchor(ledger: Ledger) -> datetime | None:
    """The recorded holdout anchor, or None when none is recorded yet. Only reads: unlike
    ``anchor_end`` it never records one."""
    events = ledger.recorded_since(SystemEvent, _EPOCH, kind=ANCHOR_KIND)
    if not events:
        return None
    first = events[-1]  # oldest: the anchor is fixed by the first record
    d = date.fromisoformat(str(first.payload["anchor_end"]))
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


def _record_anchor(ledger: Ledger, anchor: datetime, at: datetime) -> None:
    ledger.record(
        SystemEvent(
            recorded_at=at,
            kind=ANCHOR_KIND,
            payload={"anchor_end": anchor.date().isoformat()},
        )
    )


def anchor_end(ledger: Ledger, now: datetime) -> datetime:
    """The fixed holdout anchor; the first call records ``now`` truncated to the UTC day."""
    recorded = recorded_anchor(ledger)
    if recorded is not None:
        return recorded
    anchor = _day(now)
    _record_anchor(ledger, anchor, now)
    return anchor


def _granted(ledger: Ledger) -> list[HoldoutAccess]:
    return ledger.recorded_since(HoldoutAccess, _EPOCH, granted=True)


def _used_inside(
    ledger: Ledger, spec: str, strategy_key: str | None, window: HoldoutWindow
) -> ResearchTrial | None:
    """A trial of the spec, or of any version of the strategy, whose data reach into
    ``window``: for that strategy the window is not unseen data. It is an in-sample run from
    before the window was lengthened (D-42) or an earlier version's holdout look (D-97). Time
    cures it: the window rolls past the trial's data."""
    trials = ledger.recorded_since(ResearchTrial, _EPOCH)
    return next(
        (
            t
            for t in trials
            if t.data_to > window.start
            and t.data_from < window.end
            and (t.spec_hash == spec or t.strategy_key == strategy_key)
        ),
        None,
    )


def _grant_text(strategy_key: str | None) -> str:
    """The reason on a granted access. It names the strategy, so that a look whose run crashed
    before its trials were recorded still counts for the strategy's other versions."""
    if strategy_key is None:
        return "granted: first access for this spec"
    return f"granted: first access for this spec of {strategy_key}"


def _overlaps(access: HoldoutAccess, window: HoldoutWindow) -> bool:
    return access.window_start < window.end and window.start < access.window_end


def refusal_reason(
    ledger: Ledger,
    spec: str,
    window: HoldoutWindow,
    max_per_window: int,
    strategy_key: str | None = None,
) -> str:
    """Why ``request_access`` would refuse ``spec`` now, or "" if it would grant. Reads
    only; records nothing (a caller may check before expensive work, then request).
    ``strategy_key`` also counts the trials and looks of the strategy's other versions."""
    granted = _granted(ledger)
    reason = ""
    previous = next((a for a in granted if a.spec_hash == spec), None)
    if previous is not None:
        reason = (
            f"refused: spec {spec[:12]} already used the holdout "
            f"({previous.recorded_at.isoformat()}); one access per spec"
        )
    elif (seen := _used_inside(ledger, spec, strategy_key, window)) is not None:
        reason = (
            f"refused: {seen.strategy_key} already used data inside the holdout window (a "
            f"trial up to {seen.data_to.date()}, the window starts {window.start.date()}); "
            "wait until the window has rolled past it"
        )
    elif strategy_key is not None and any(
        a.reason == _grant_text(strategy_key) and _overlaps(a, window) for a in granted
    ):
        reason = (
            f"refused: another version of {strategy_key} already looked at this holdout window; "
            "one look per strategy until the window has rolled past it"
        )
    else:
        # overlapping windows share data, so they share the budget: editing span or roll
        # in gate.yaml cannot reset it
        used = sum(1 for a in granted if _overlaps(a, window))
        if used >= max_per_window:
            reason = (
                f"refused: window {window.start.date()}..{window.end.date()} already has "
                f"{used} granted accesses (max {max_per_window})"
            )
    return reason


def request_access(
    ledger: Ledger,
    spec: str,
    window: HoldoutWindow,
    now: datetime,
    max_per_window: int,
    strategy_key: str | None = None,
) -> HoldoutAccess:
    """Grant or refuse one look at ``window`` for ``spec``. Both outcomes are recorded;
    a refusal raises ``HoldoutRefused`` after it is recorded."""
    reason = refusal_reason(ledger, spec, window, max_per_window, strategy_key)
    access = HoldoutAccess(
        recorded_at=now,
        spec_hash=spec,
        window_start=window.start,
        window_end=window.end,
        granted=not reason,
        reason=reason or _grant_text(strategy_key),
    )
    ledger.record(access)
    if reason:
        raise HoldoutRefused(reason)
    return access


def import_holdout_log(ledger: Ledger, path: Path, span: timedelta, roll: timedelta) -> int:
    """Turn a pre-Phase-8 ``holdout-log.jsonl`` into granted accesses, each in the window
    its ``at`` falls in. The legacy log has no code hash: the spec hash uses ``legacy``.
    With no anchor yet, the anchor is the earliest ``at``. Idempotent; returns the number
    of accesses added."""
    if not path.is_file():
        return 0
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not entries:
        return 0
    stamped = sorted(
        ((datetime.fromisoformat(e["at"]).astimezone(UTC), e) for e in entries),
        key=lambda pair: pair[0],
    )
    anchor = recorded_anchor(ledger)
    if anchor is None:
        anchor = _day(stamped[0][0])
        _record_anchor(ledger, anchor, stamped[0][0])
    known = {(a.spec_hash, a.recorded_at) for a in _granted(ledger) if a.reason == LEGACY_REASON}
    added = 0
    for at, e in stamped:
        spec = spec_hash(
            str(e["strategy"]), str(e["version"]), str(e["config_hash"]), LEGACY_CODE_HASH
        )
        if (spec, at) in known:
            continue
        window = current_window(anchor, at, span, roll)
        ledger.record(
            HoldoutAccess(
                recorded_at=at,
                spec_hash=spec,
                window_start=window.start,
                window_end=window.end,
                granted=True,
                reason=LEGACY_REASON,
            )
        )
        known.add((spec, at))
        added += 1
    return added
