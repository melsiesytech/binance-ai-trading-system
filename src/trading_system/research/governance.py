"""The two research-computed inputs of the governance rules (Phase 11), recorded as
``GovernanceEvidence``: raw per-trade R, never a statistic. The trading path recomputes.

- ``one_slot_reference``: what the dry-run would have traded (one-slot view), at base
  research costs, inside the in-sample range only.
- ``forward_test``: the standalone view at stressed costs on signals after a suspension.
  It is the only screener path that may read holdout-window data: a fixed spec evaluated
  on data that arrived after its suspension is not a selection, so it is neither a trial
  nor a holdout access (D-78).

Trades still open at the end of the range (``end_of_range``, marked at the last close) are
not finished trades. The reference drops all of them; the forward test drops the winners
(an open winner must never help reinstate) and keeps the others (an open loser, or the last
mark of a pair whose candles stopped, still counts against). The number dropped is recorded
as ``costs["open_at_end_dropped"]``.

Range and spec checks run before the bases are read; the data coverage checks run on what was
read, before anything is computed."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from typing import Any, Literal

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.governance import (
    REFERENCE_ENGINE,
    GovernanceEvidence,
    StrategyTransition,
    trades_digest,
)
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.intelligence.fundamentals import FundamentalsView
from trading_system.persistence.ledger import Ledger
from trading_system.research.screener.costs import CostModel
from trading_system.research.screener.data import (
    CALENDAR_COLUMNS,
    CALENDAR_NEEDS_EVENTS,
    PairBase,
)
from trading_system.research.screener.engine import SimTrade, standalone
from trading_system.research.screener.oneslot import one_slot
from trading_system.research.screener.trials import (
    ScreenRefused,
    in_sample_end,
)
from trading_system.research.universe.select import pair_name
from trading_system.strategies.base import StrategySpec

MAX_DATA_LAG = timedelta(days=1)
"""How far before ``end`` a checked pair's last stored candle may open, and the longest step
between two BTC candle opens inside the range."""
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class EvidenceRefused(ValueError):
    """Evidence that may not be computed or is not enough to record."""


def check_screenable(strategy: StrategySpec) -> None:
    """Refuse a spec that reads calendar features: the screener has no events feed (D-57)."""
    calendar = sorted(CALENDAR_COLUMNS & set(getattr(strategy, "features", None) or ()))
    if calendar:
        raise EvidenceRefused(f"{CALENDAR_NEEDS_EVENTS}: {', '.join(calendar)}")


def _require_aware(**moments: datetime) -> None:
    for name, moment in moments.items():
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise EvidenceRefused(f"{name} must include a timezone")


def check_reference_range(ledger: Ledger, start: datetime, end: datetime, now: datetime) -> None:
    """``[start, end)`` must lie before the holdout window in force at ``now``."""
    _require_aware(start=start, end=end, now=now)
    try:
        limit = in_sample_end(ledger, now)
    except ScreenRefused as exc:
        raise EvidenceRefused(str(exc)) from exc
    if end > limit:
        raise EvidenceRefused(
            f"range ends {end:%Y-%m-%d %H:%M}, after the in-sample end {limit:%Y-%m-%d}: "
            "it would reach the holdout window"
        )
    if start >= end:
        raise EvidenceRefused(f"start {start:%Y-%m-%d} is not before the end {end:%Y-%m-%d}")


def check_btc_coverage(opens: Iterable[datetime], start: datetime, end: datetime) -> None:
    """The BTC reference must cover ``[start, end)`` without a hole of more than a day:
    without it BTC stress never fires. ``opens``: the open times of the BTC candles read."""
    ordered = sorted(opens)
    if not ordered or ordered[0] > start or ordered[-1] < end - MAX_DATA_LAG:
        raise EvidenceRefused(
            f"BTC/USDT has no candles covering {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}"
        )
    for before, after in pairwise(ordered):
        # only the part of a hole that lies inside the range counts
        if after > start and after - max(before, start) > MAX_DATA_LAG:
            raise EvidenceRefused(
                f"BTC/USDT has a gap of more than a day ({before:%Y-%m-%d %H:%M} to "
                f"{after:%Y-%m-%d %H:%M}) inside the range"
            )


def check_data_end(last_opens: Mapping[str, datetime], end: datetime) -> None:
    """Refuse stale candles: they would be recorded as covering the range up to ``end``."""
    stale = sorted(p for p, last in last_opens.items() if last < end - MAX_DATA_LAG)
    if stale:
        raise EvidenceRefused(
            f"candles of {', '.join(stale)} end more than a day before {end:%Y-%m-%d %H:%M}: "
            "sync the data first"
        )


def suspension_time(ledger: Ledger, key: str) -> tuple[StrategyDefinition, datetime]:
    """The current row of ``key``, which must be SUSPENDED, and the time of the transition
    that made it so."""
    row = ledger.latest(StrategyDefinition, strategy_key=key)
    if row is None or row.status is not StrategyStatus.SUSPENDED:
        status = "has no ledger row" if row is None else f"is {row.status.value}"
        raise EvidenceRefused(f"{key} is not SUSPENDED (it {status})")
    for t in ledger.recorded_since(StrategyTransition, _EPOCH, strategy_key=key):  # newest first
        if t.definition_id == row.id and t.to_status is StrategyStatus.SUSPENDED:
            return row, t.recorded_at
    raise EvidenceRefused(f"{key}: no transition into SUSPENDED for its current row")


def one_slot_reference(
    ledger: Ledger,
    bases: Mapping[str, PairBase],
    key: str,
    version: str,
    spec: str,
    strategy: StrategySpec,
    params: Mapping[str, float],
    *,
    start: datetime,
    end: datetime,
    costs: CostModel,
    half_spread: float,
    min_quote_volume_24h: float,
    fundamentals: FundamentalsView | None,
    now: datetime,
    min_trades: int,
) -> GovernanceEvidence:
    """The one-slot trades closed within ``[start, end)``; refused with fewer than
    ``min_trades``, the governance rules' ``suspension.min_reference_trades`` (D-76): a
    shorter reference would suspend the strategy at once."""
    check_screenable(strategy)
    check_reference_range(ledger, start, end, now)
    pairs = _pairs(bases)
    trades = one_slot(
        bases,
        strategy,
        params,
        costs,
        start,
        end,
        half_spread,
        min_quote_volume_24h,
        fundamentals,
    )
    simulated = len(trades)
    trades = [t for t in trades if t.exit_reason != "end_of_range"]
    if len(trades) < min_trades:
        raise EvidenceRefused(f"reference has {len(trades)} trades; at least {min_trades} needed")
    return _record(
        ledger,
        "one_slot_reference",
        spec,
        key,
        version,
        (start, end),
        asdict(costs) | {"open_at_end_dropped": simulated - len(trades)},
        pairs,
        trades,
        now,
    )


def forward_test(
    ledger: Ledger,
    bases: Mapping[str, PairBase],
    key: str,
    version: str,
    spec: str,
    strategy: StrategySpec,
    params: Mapping[str, float],
    *,
    suspended_at: datetime,
    end: datetime,
    costs: CostModel,
    half_spread: float,
    fundamentals: FundamentalsView | None,
    now: datetime,
    multipliers: Mapping[str, float],
) -> GovernanceEvidence:
    """The standalone trades of signal candles opening at or after ``suspended_at`` and
    before ``end``. ``costs`` are the stressed costs; ``multipliers`` (the gate's stress
    factors that made them) are recorded beside them."""
    check_screenable(strategy)
    _require_aware(suspended_at=suspended_at, end=end, now=now)
    if end > now:
        raise EvidenceRefused("end is in the future")
    if end <= suspended_at:
        raise EvidenceRefused(f"no data after the suspension ({suspended_at.isoformat()}) yet")
    pairs = _pairs(bases)
    trades = standalone(
        bases, strategy, params, costs, suspended_at, end, half_spread, fundamentals
    )
    simulated = len(trades)
    trades = [t for t in trades if t.exit_reason != "end_of_range" or t.r <= 0]
    return _record(
        ledger,
        "forward_test",
        spec,
        key,
        version,
        (suspended_at, end),
        asdict(costs) | dict(multipliers) | {"open_at_end_dropped": simulated - len(trades)},
        pairs,
        trades,
        now,
    )


def _pairs(bases: Mapping[str, PairBase]) -> list[str]:
    if not bases:
        raise EvidenceRefused("no pair has 1h candles to evaluate")
    return sorted(s if "/" in s else pair_name(s) for s in bases)


def _record(
    ledger: Ledger,
    kind: Literal["one_slot_reference", "forward_test"],
    spec: str,
    key: str,
    version: str,
    span: tuple[datetime, datetime],
    costs: dict[str, Any],
    pairs: list[str],
    trades: list[SimTrade],
    now: datetime,
) -> GovernanceEvidence:
    rows = [{"pair": t.pair, "closed": t.exit_at.isoformat(), "r": float(t.r)} for t in trades]
    return ledger.record(
        GovernanceEvidence(
            recorded_at=now,
            kind=kind,
            spec_hash=spec,
            strategy_key=key,
            version=version,
            data_from=span[0],
            data_to=span[1],
            costs=costs,
            pairs=pairs,
            trades=rows,
            trades_sha256=trades_digest(rows),
            engine_version=REFERENCE_ENGINE,
        )
    )
