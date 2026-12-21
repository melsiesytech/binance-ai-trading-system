"""Screener vs Freqtrade parity (spec 6.4 item 6): do both engines take the same trades?

Pure matching on plain trade lists; neither engine is imported here. A screener trade and a
Freqtrade trade match when they have the same pair, entry candle and exit candle (both times
floored to the hour, the 1h candle open), one to one. ``match_share`` divides the matches by
the larger of the two trade counts, so missing and extra trades both count against it.
Expectancies are taken over every trade with an R (matched or not); a side without any R has
none, and then the difference is unknown and the check fails (fail closed).

Pass rule (spec, verbatim): at least 95% of trades match on entry candle and exit candle and
the expectancy differs by less than 0.05 R, with enough Freqtrade trades to mean anything.
The thresholds are parameters: config/intelligence/gate.yaml ``parity`` holds the values the
gate and ``research parity`` use; the constants below are the spec's, kept for reference.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

MIN_TRADE_MATCH = Decimal("0.95")
MAX_EXPECTANCY_DIFF_R = Decimal("0.05")
MIN_TRADES = 30
"""Spec 6.4 item 6 (verbatim: ≥ 95% of trades match, expectancy differs by < 0.05 R) and the
minimum Freqtrade trade count; the gate and the CLI read gate.yaml ``parity`` instead."""

_Key = tuple[str, datetime, datetime]


@dataclass(frozen=True)
class ParityTrade:
    pair: str
    entry_at: datetime
    exit_at: datetime
    r: float | None


@dataclass(frozen=True)
class ParityResult:
    screener_trades: int
    freqtrade_trades: int
    matched: int
    match_share: float
    expectancy_screener_r: float | None
    expectancy_freqtrade_r: float | None
    expectancy_diff_r: float | None
    unmatched_screener: list[ParityTrade]
    unmatched_freqtrade: list[ParityTrade]


def _hour(moment: datetime) -> datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"parity trade time {moment} must be timezone-aware")
    return moment.astimezone(UTC).replace(minute=0, second=0, microsecond=0)


def _key(trade: ParityTrade) -> _Key:
    return (trade.pair, _hour(trade.entry_at), _hour(trade.exit_at))


def _expectancy(trades: Sequence[ParityTrade]) -> float | None:
    rs = [t.r for t in trades if t.r is not None]
    return sum(rs) / len(rs) if rs else None


def compare(screener: Sequence[ParityTrade], freqtrade: Sequence[ParityTrade]) -> ParityResult:
    """Match the two trade lists one to one; unmatched trades keep their input order."""
    waiting: dict[_Key, list[int]] = defaultdict(list)  # freqtrade positions per key
    for pos, trade in enumerate(freqtrade):
        waiting[_key(trade)].append(pos)
    taken: set[int] = set()
    unmatched_screener: list[ParityTrade] = []
    for trade in screener:
        free = waiting.get(_key(trade))
        if free:
            taken.add(free.pop(0))
        else:
            unmatched_screener.append(trade)
    matched = len(taken)
    larger = max(len(screener), len(freqtrade))
    e_s, e_f = _expectancy(screener), _expectancy(freqtrade)
    return ParityResult(
        screener_trades=len(screener),
        freqtrade_trades=len(freqtrade),
        matched=matched,
        match_share=matched / larger if larger else 0.0,
        expectancy_screener_r=e_s,
        expectancy_freqtrade_r=e_f,
        expectancy_diff_r=None if e_s is None or e_f is None else abs(e_s - e_f),
        unmatched_screener=unmatched_screener,
        unmatched_freqtrade=[t for pos, t in enumerate(freqtrade) if pos not in taken],
    )


def _dec(value: float) -> Decimal:
    """The float as its shortest decimal form (19/20 is 0.95, not 0.9499999…)."""
    return Decimal(repr(float(value)))


def passes(
    r: ParityResult, *, min_trade_match: Decimal, max_expectancy_diff_r: Decimal, min_trades: int
) -> bool:
    """``match_share ≥ min_trade_match``, ``expectancy_diff_r < max_expectancy_diff_r`` and at
    least ``min_trades`` Freqtrade trades. An unknown difference fails."""
    if r.expectancy_diff_r is None:
        return False
    return (
        _dec(r.match_share) >= min_trade_match
        and _dec(r.expectancy_diff_r) < max_expectancy_diff_r
        and r.freqtrade_trades >= min_trades
    )


def trade_row(trade: ParityTrade) -> dict[str, Any]:
    """A trade as JSON-ready values (report files)."""
    return {
        "pair": trade.pair,
        "entry_at": trade.entry_at.isoformat(),
        "exit_at": trade.exit_at.isoformat(),
        "r": trade.r,
    }


def result_metrics(r: ParityResult) -> dict[str, Any]:
    """Every scalar field of ``r`` (the unmatched lists belong in the report file)."""
    return {
        "screener_trades": r.screener_trades,
        "freqtrade_trades": r.freqtrade_trades,
        "matched": r.matched,
        "match_share": r.match_share,
        "expectancy_screener_r": r.expectancy_screener_r,
        "expectancy_freqtrade_r": r.expectancy_freqtrade_r,
        "expectancy_diff_r": r.expectancy_diff_r,
    }
