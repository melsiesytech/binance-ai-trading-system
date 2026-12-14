"""Liquidity features: 24h quote volume, Corwin-Schultz spread, Amihud illiquidity and the
captured spread and depth. ``corwin_schultz`` moved here from ``research.universe.metrics``
unchanged. ``capture_features`` is scope ``research_data``; ``build_state`` never calls it."""

from __future__ import annotations

import math
from collections.abc import Collection

import numpy as np
import pandas as pd

from trading_system.features.state.frames import Frames
from trading_system.features.state.registry import FeatureDef, register

CS_DAYS = 30
AMIHUD_WINDOW = 24
_K = 3 - 2 * math.sqrt(2)

register(
    FeatureDef(
        "st_quote_vol_24h",
        "liquidity",
        "pair",
        "1h",
        "Sum of close x volume over the last 24 1h candles.",
        "rolling sum",
        24,
    )
)
register(
    FeatureDef(
        "st_cs_spread_30d",
        "liquidity",
        "pair",
        "1d",
        f"Mean Corwin-Schultz spread over the last {CS_DAYS} complete UTC days (all {CS_DAYS} "
        "needed), visible after the day closes.",
        "corwin_schultz",
        (CS_DAYS + 1) * 24,
    )
)
register(
    FeatureDef(
        "st_amihud_24",
        "liquidity",
        "pair",
        "1h",
        "Mean over 24 candles of |st_ret_1| / (close x volume), times 1e6; NaN if any volume is 0.",
        "Amihud",
        AMIHUD_WINDOW + 1,
    )
)
register(
    FeatureDef(
        "st_cap_spread_bps",
        "liquidity",
        "research_data",
        "1h",
        "Mean spread_bps_mean of the book-capture minutes inside the candle that were known by "
        "its close; NaN without capture minutes.",
        "capture_book",
        1,
    )
)
register(
    FeatureDef(
        "st_cap_depth_usdt",
        "liquidity",
        "research_data",
        "1h",
        "Mean of bid_depth_0_5pct_usdt + ask_depth_0_5pct_usdt of the depth-capture minutes "
        "inside the candle that were known by its close; NaN without capture minutes.",
        "capture_depth",
        1,
    )
)


def corwin_schultz(daily: pd.DataFrame) -> pd.Series:
    """Corwin-Schultz (2012) spread from consecutive UTC days t, t+1, assigned to t+1.
    Negative estimates are set to 0; non-consecutive days give no estimate."""
    d = daily.sort_index()
    h, lo = d["high"].to_numpy(float), d["low"].to_numpy(float)
    idx = pd.DatetimeIndex(d.index)
    if len(d) < 2:
        return pd.Series([], index=idx[:0], dtype=float)
    h0, h1, l0, l1 = h[:-1], h[1:], lo[:-1], lo[1:]
    beta = np.log(h0 / l0) ** 2 + np.log(h1 / l1) ** 2
    gamma = np.log(np.maximum(h0, h1) / np.minimum(l0, l1)) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    spread = np.where(spread > 0, spread, 0.0)
    consecutive = (idx[1:] - idx[:-1]) == pd.Timedelta(days=1)
    return pd.Series(spread[consecutive], index=idx[1:][consecutive], dtype=float)


def amihud(close: pd.Series, volume: pd.Series) -> pd.Series:
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log(close / close.shift(1)).abs() / (close * volume)
    ratio = ratio.where(np.isfinite(ratio))
    return ratio.rolling(AMIHUD_WINDOW, min_periods=AMIHUD_WINDOW).mean() * 1e6


def _cs_daily(frames: Frames) -> pd.Series:
    """30-day mean Corwin-Schultz spread per complete UTC day (indexed like the 1d candles)."""
    candles = frames.candles(24)
    daily = candles.set_index("date")[["high", "low"]]
    spread = corwin_schultz(daily).reindex(daily.index)  # day t+1's estimate sits on day t+1
    mean = spread.rolling(CS_DAYS, min_periods=CS_DAYS).mean()
    return pd.Series(mean.to_numpy(), index=candles.index)


def cs_spread_30d(df_1h: pd.DataFrame) -> pd.Series:
    """``st_cs_spread_30d`` for a 1h frame (a thin wrapper over the same code as build_state)."""
    frames = Frames(df_1h)
    return frames.on_1h(24, _cs_daily(frames))


def _hour_key(values: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    ts = pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns")
    return np.asarray(ts.floor("h").asi8)


def _hourly_mean(frame: pd.DataFrame, value: pd.Series, df_1h: pd.DataFrame) -> pd.Series:
    """Mean of ``value`` per candle over minutes inside the candle that were known by its
    close; NaN for candles without any."""
    minute = pd.to_datetime(frame["minute"], utc=True)
    known = pd.to_datetime(frame["known_at"], utc=True)
    key = _hour_key(minute)
    close_ns = key + 3_600_000_000_000
    known_ns = np.asarray(pd.DatetimeIndex(known).as_unit("ns").asi8)
    inside = known_ns <= close_ns
    means = pd.Series(value.to_numpy(float)[inside]).groupby(key[inside]).mean()
    candle = _hour_key(df_1h["date"])
    return pd.Series(means.reindex(candle).to_numpy(), index=df_1h.index)


def capture_features(df_1h: pd.DataFrame, book: pd.DataFrame, depth: pd.DataFrame) -> pd.DataFrame:
    """``st_cap_spread_bps`` and ``st_cap_depth_usdt`` per 1h candle from the book and depth
    capture minutes (columns ``minute``, ``known_at`` and the spread / depth columns). Only
    minutes inside the candle and known by its close count; candles without any are NaN."""
    spread = _hourly_mean(book, book["spread_bps_mean"], df_1h)
    total = depth["bid_depth_0_5pct_usdt"].astype(float) + depth["ask_depth_0_5pct_usdt"].astype(
        float
    )
    return pd.DataFrame(
        {
            "st_cap_spread_bps": spread,
            "st_cap_depth_usdt": _hourly_mean(depth, total, df_1h),
        },
        index=df_1h.index,
    )


def compute_liquidity(frames: Frames, columns: Collection[str]) -> pd.DataFrame:
    """The requested ``pair``-scope liquidity columns, indexed like ``frames.df_1h``."""
    wanted = set(columns)
    df = frames.df_1h
    out: dict[str, pd.Series] = {}
    if "st_quote_vol_24h" in wanted:
        out["st_quote_vol_24h"] = (df["close"] * df["volume"]).rolling(24, min_periods=24).sum()
    if "st_cs_spread_30d" in wanted:
        out["st_cs_spread_30d"] = frames.on_1h(24, _cs_daily(frames))
    if "st_amihud_24" in wanted:
        out["st_amihud_24"] = amihud(df["close"], df["volume"])
    return pd.DataFrame({c: out[c] for c in columns if c in out}, index=df.index)
