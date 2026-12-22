"""R-multiple statistics: a weekly block bootstrap lower bound and daily R series."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd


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
