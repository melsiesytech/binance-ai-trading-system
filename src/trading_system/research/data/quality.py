"""Gap and quality reporting over stored candles."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from trading_system.research.data.archive import interval_seconds
from trading_system.research.data.store import ResearchStore
from trading_system.research.data.sync import Manifest

DELISTED_AFTER = timedelta(days=7)
LAST_YEAR = timedelta(days=365)


@dataclass
class GapReport:
    expected: int
    missing: int
    missing_share: float
    max_gap_hours: float
    gaps: list[tuple[datetime, datetime]] = field(default_factory=list)  # [first missing, end)
    duplicates: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "expected": self.expected,
            "missing": self.missing,
            "missing_share": self.missing_share,
            "max_gap_hours": self.max_gap_hours,
            "duplicates": self.duplicates,
            "gaps": [[a.isoformat(), b.isoformat()] for a, b in self.gaps],
        }


def gap_report(open_times: pd.Series, interval: str, start: datetime, end: datetime) -> GapReport:
    """Candles expected in ``[start, end)`` (both aligned to the interval) against those present.

    A gap is a run of consecutive missing candles, reported as ``(first missing open,
    end of the last missing candle)``; its length in hours is the run length times the interval.
    """
    step = interval_seconds(interval)
    s0 = int(start.timestamp()) // step
    s1 = int(end.timestamp()) // step
    expected = max(s1 - s0, 0)
    opens = pd.to_datetime(open_times, utc=True)
    secs = (opens.astype("datetime64[s, UTC]").astype("int64") // step).to_numpy()
    in_range = secs[(secs >= s0) & (secs < s1)]
    unique = np.unique(in_range)
    duplicates = int(len(in_range) - len(unique))
    present = np.zeros(expected, dtype=bool)
    present[unique - s0] = True
    missing_idx = np.flatnonzero(~present)
    gaps: list[tuple[datetime, datetime]] = []
    longest = 0
    if len(missing_idx):
        breaks = np.flatnonzero(np.diff(missing_idx) > 1) + 1
        for run in np.split(missing_idx, breaks):
            longest = max(longest, len(run))
            gaps.append(
                (
                    datetime.fromtimestamp((s0 + int(run[0])) * step, UTC),
                    datetime.fromtimestamp((s0 + int(run[-1]) + 1) * step, UTC),
                )
            )
    missing = int(len(missing_idx))
    return GapReport(
        expected=expected,
        missing=missing,
        missing_share=missing / expected if expected else 0.0,
        max_gap_hours=longest * step / 3600,
        gaps=gaps,
        duplicates=duplicates,
    )


def _floor(moment: datetime, step: int) -> datetime:
    return datetime.fromtimestamp(int(moment.timestamp()) // step * step, UTC)


def data_report(
    store: ResearchStore,
    interval: str,
    now: datetime,
    symbols: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Per symbol: first/last candle, delisted flag, gaps over the whole history and the last
    365 days. A delisted symbol's windows end at its last candle, so delisting is not a gap.
    A live symbol's windows end at 00:00 UTC today: sync ingests complete UTC days only, so the
    open day is not a gap. ``odd_candles`` lists, per archive file, the candles an exchange outage
    left odd: kept, or left out (then also a gap). ``stale`` flags a live symbol whose last candle
    is before that day."""
    step = interval_seconds(interval)
    manifest = Manifest(store.root)
    out: list[dict[str, Any]] = []
    for symbol in symbols if symbols is not None else store.symbols(interval):
        if not store.months(interval, symbol):
            continue
        df = store.klines(interval, [symbol], datetime(2000, 1, 1, tzinfo=UTC), now, now)
        if df.empty:
            continue
        opens = df["open_time"]
        first = pd.Timestamp(opens.min()).to_pydatetime()
        last = pd.Timestamp(opens.max()).to_pydatetime()
        delisted = last < now - DELISTED_AFTER
        day_end = datetime(now.year, now.month, now.day, tzinfo=UTC)  # last complete day ends
        end = last + timedelta(seconds=step) if delisted else day_end
        stale = not delisted and last + timedelta(seconds=step) < day_end
        year_start = max(first, _floor(end - LAST_YEAR, step))
        out.append(
            {
                "symbol": symbol,
                "first_open": first.isoformat(),
                "last_open": last.isoformat(),
                "delisted": delisted,
                "stale": stale,
                "rows": int(len(df)),
                "odd_candles": manifest.odd_candles(symbol, interval),
                "history": gap_report(opens, interval, first, end).to_json(),
                "last_365d": gap_report(opens, interval, year_start, end).to_json(),
            }
        )
    return out
