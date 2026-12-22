"""Multi-timeframe helpers: resample 1h candles and join higher timeframes without look-ahead."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta

import pandas as pd

_SUMMED = ("volume", "quote_volume", "taker_buy_base")


def resample(df_1h: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Candles of ``hours`` (4 or 24) from 1h candles, left-labelled and aligned to the epoch.
    Only complete buckets (``hours`` 1h candles) are returned. ``quote_volume`` and
    ``taker_buy_base`` are summed when present."""
    if hours not in (4, 24):
        raise ValueError(f"unsupported resample hours: {hours}")
    spec: dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    for column in _SUMMED[1:]:
        if column in df_1h.columns:
            spec[column] = "sum"
    grouped = df_1h.set_index("date").resample(
        f"{hours}h", label="left", closed="left", origin="epoch"
    )
    agg = grouped.agg(spec)
    complete = grouped["close"].count() == hours
    return agg[complete].reset_index()


def align(
    df_1h: pd.DataFrame, tf: pd.DataFrame, hours: int, columns: Sequence[str]
) -> pd.DataFrame:
    """``columns`` of ``tf`` placed on the rows of ``df_1h`` (same index). A value becomes
    visible on the first 1h row whose close time is at or after the bucket's close
    (bucket open + ``hours``); earlier rows are NaN."""
    right = tf[["date", *columns]].copy()
    right["_available_at"] = right["date"] + timedelta(hours=hours)
    right = right.drop(columns=["date"]).sort_values("_available_at")
    left = pd.DataFrame({"_close_time": df_1h["date"] + timedelta(hours=1)})
    left["_row"] = range(len(left))
    left = left.sort_values("_close_time")
    merged = pd.merge_asof(
        left, right, left_on="_close_time", right_on="_available_at", direction="backward"
    )
    merged = merged.sort_values("_row")
    out = merged[list(columns)].copy()
    out.index = df_1h.index
    return out


class Frames:
    """Lazy per-timeframe candles of one 1h frame, and tf series placed on its 1h rows."""

    def __init__(self, df_1h: pd.DataFrame) -> None:
        self.df_1h = df_1h
        self._cache: dict[int, pd.DataFrame] = {}

    def candles(self, hours: int) -> pd.DataFrame:
        if hours == 1:
            return self.df_1h
        if hours not in self._cache:
            self._cache[hours] = resample(self.df_1h, hours)
        return self._cache[hours]

    def on_1h(self, hours: int, series: pd.Series) -> pd.Series:
        """``series`` (indexed like ``candles(hours)``) as seen from each 1h row."""
        if hours == 1:
            return series
        tf = self.candles(hours)[["date"]].copy()
        tf["v"] = series.to_numpy()
        return align(self.df_1h, tf, hours, ["v"])["v"]
