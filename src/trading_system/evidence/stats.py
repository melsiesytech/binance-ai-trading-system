"""R-multiple statistics: a weekly block bootstrap lower bound and daily R series."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

MAX_SKIPPED = 0.05
"""Share of paired resamples that may leave one side empty before nothing is concluded."""
_YEAR = timedelta(days=365)
_YEAR_STEP = timedelta(days=30)


@dataclass(frozen=True)
class TradeR:
    """One closed trade expressed in R (profit divided by the risk taken)."""

    pair: str
    closed: datetime
    r: float


class Insufficient(Exception):  # noqa: N818 - a verdict, not an error condition
    """Not enough data for a statistic to mean anything."""


def _utc(moment: datetime) -> pd.Timestamp:
    stamp = pd.Timestamp(moment)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def week_key(moment: datetime) -> pd.Period:
    """The UTC calendar week (Monday start) of `moment`: the unit of the block bootstrap."""
    return _utc(moment).tz_localize(None).to_period("W-SUN")


def expectancy_lower_bound(
    trades: Sequence[TradeR], confidence: float, *, n_boot: int = 10_000, seed: int = 0
) -> float:
    """One-sided lower bound of mean R per trade at `confidence`.

    Whole UTC calendar weeks (Monday start, all pairs together) are resampled with
    replacement, which keeps the dependence between trades inside a week. The bound is
    the (1 - confidence) quantile of the resampled mean R. Raises `Insufficient` when
    the trades span fewer than two distinct weeks.
    """
    weeks: dict[pd.Period, list[float]] = {}
    for trade in trades:
        weeks.setdefault(week_key(trade.closed), []).append(trade.r)
    if len(weeks) < 2:
        raise Insufficient(f"need trades in at least 2 distinct weeks, got {len(weeks)}")
    sums = np.array([sum(v) for v in weeks.values()], dtype=float)
    counts = np.array([len(v) for v in weeks.values()], dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(weeks), size=(n_boot, len(weeks)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return float(np.quantile(means, 1.0 - confidence))


def expectancy_difference_lower_bound(
    kept: Sequence[TradeR],
    baseline: Sequence[TradeR],
    confidence: float,
    *,
    n_boot: int = 10_000,
    seed: int | Sequence[int] = 0,
) -> float:
    """One-sided lower bound of ``mean(kept) - mean(baseline)`` at `confidence`.

    Paired: whole UTC calendar weeks of both sides are resampled together, so trades the two
    sides share move together. Raises `Insufficient` when either side spans fewer than two
    weeks, or when more than 5% of the resamples leave a side empty.
    """
    keys = [[week_key(t.closed) for t in side] for side in (kept, baseline)]
    if any(len(set(k)) < 2 for k in keys):
        raise Insufficient("need trades in at least 2 distinct weeks on both sides")
    index = {week: i for i, week in enumerate(dict.fromkeys(keys[1] + keys[0]))}
    picks = np.random.default_rng(seed).integers(0, len(index), size=(n_boot, len(index)))
    totals = []
    for side, side_keys in zip((kept, baseline), keys, strict=True):
        sums, counts = np.zeros(len(index)), np.zeros(len(index))
        for trade, week in zip(side, side_keys, strict=True):
            sums[index[week]] += trade.r
            counts[index[week]] += 1
        totals.append((sums[picks].sum(axis=1), counts[picks].sum(axis=1)))
    (kept_sum, kept_n), (base_sum, base_n) = totals
    both = (kept_n > 0) & (base_n > 0)
    if 1.0 - both.mean() > MAX_SKIPPED:
        raise Insufficient("too many resamples leave one side without trades")
    differences = kept_sum[both] / kept_n[both] - base_sum[both] / base_n[both]
    return float(np.quantile(differences, 1.0 - confidence))


def typical_year_drawdown(
    closes: Sequence[datetime],
    equity: Sequence[float],
    start_equity: float,
    start: datetime,
    end: datetime,
) -> float:
    """Median over rolling 365-day windows (one every 30 days from ``start``, and the last 365
    days, so that no day is left out) of the largest peak-to-trough share of equity inside the
    window. ``equity[i]`` is the equity after the trade closed at ``closes[i]`` (sorted). Each
    window's first peak is the equity it opens with, so an older peak does not count. A range
    shorter than 365 days is one window.

    The drawdown of a whole history grows with its length; this one does not, so it can be
    held against a fixed limit whatever the history's length."""
    times = np.array([_utc(c).value for c in closes], dtype=np.int64)
    levels = np.concatenate(([start_equity], np.asarray(equity, dtype=float)))
    windows = []
    lo = start
    while lo + _YEAR <= end:
        windows.append((lo, lo + _YEAR))
        lo += _YEAR_STEP
    if windows and windows[-1][1] < end:
        windows.append((end - _YEAR, end))
    drawdowns = []
    for lo, hi in windows or [(start, end)]:
        first, last = np.searchsorted(times, [_utc(lo).value, _utc(hi).value], side="left")
        inside = levels[first : last + 1]  # levels[first]: the equity the window opens with
        drawdowns.append(float(np.max(1.0 - inside / np.maximum.accumulate(inside))))
    return float(np.median(drawdowns))


def daily_r(trades: Sequence[TradeR], start: datetime, end: datetime) -> pd.Series:
    """R summed per UTC day of close, zero-filled from floor(start) to ceil(end) exclusive."""
    first = _utc(start).floor("D")
    last = _utc(end).ceil("D")
    index = pd.date_range(first, last, freq="D", inclusive="left")
    series = pd.Series(0.0, index=index)
    for trade in trades:
        day = _utc(trade.closed).floor("D")
        if day in series.index:
            series[day] += trade.r
    return series
