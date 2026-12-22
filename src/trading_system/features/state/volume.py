"""Volume features: relative volume by hour of day, up/down volume, volume profile, taker share.

Everything is causal. ``taker_features`` is scope ``research_data`` (it needs the archive's
``taker_buy_base`` column); ``build_state`` never calls it."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from trading_system.features import indicators as ind
from trading_system.features.state.frames import Frames
from trading_system.features.state.registry import FeatureDef, register

HOD_DAYS = 20
UPDOWN_WINDOW = 24
VP_WINDOW = 168
VP_BINS = 24
VP_VALUE_AREA = 0.70
_ATR_N = 14
_CHUNK = 2048

register(
    FeatureDef(
        "st_rel_volume_hod",
        "volume",
        "pair",
        "1h",
        f"Volume divided by the median volume of the same UTC hour over the previous "
        f"{HOD_DAYS} days (current candle excluded; the {HOD_DAYS} values must be on "
        f"{HOD_DAYS} consecutive days, else NaN); NaN when the median is 0.",
        "hour-of-day median",
        HOD_DAYS * 24 + 1,
    )
)
register(
    FeatureDef(
        "st_updown_vol_24",
        "volume",
        "pair",
        "1h",
        "Volume of 1h candles with close > open divided by volume of candles with close < "
        "open over 24 candles; NaN if the denominator is 0.",
        "rolling sums",
        UPDOWN_WINDOW,
    )
)
register(
    FeatureDef(
        "st_vp_poc_dist_atr",
        "volume",
        "pair",
        "1h",
        f"(close - POC) / ATR14 (1h). Profile of the last {VP_WINDOW} 1h candles including the "
        f"current one: {VP_BINS} equal bins between the window's min low and max high, each "
        "candle's volume to the bin of (H+L+C)/3; POC = centre of the fullest bin (lowest on "
        "ties).",
        "volume profile",
        VP_WINDOW,
    )
)
register(
    FeatureDef(
        "st_vp_in_value_area",
        "volume",
        "pair",
        "1h",
        f"1.0 if the close's bin is inside the value area of the {VP_WINDOW}-candle profile "
        f"(grown from the POC, larger neighbour first, lower bin on ties, until >= "
        f"{int(VP_VALUE_AREA * 100)}% of the window volume), else 0.0.",
        "volume profile",
        VP_WINDOW,
    )
)
register(
    FeatureDef(
        "st_taker_buy_share_1h",
        "volume",
        "research_data",
        "1h",
        "taker_buy_base / volume of the 1h candle; NaN when the volume is 0.",
        "archive taker_buy_base",
        1,
    )
)
register(
    FeatureDef(
        "st_taker_buy_share_24",
        "volume",
        "research_data",
        "1h",
        "taker_buy_base / volume over 24 candles (sums); NaN when the volume is 0.",
        "archive taker_buy_base",
        24,
    )
)


def rel_volume_hod(date: pd.Series, volume: pd.Series) -> pd.Series:
    """Volume over the median of the same UTC hour on the previous ``HOD_DAYS`` days."""
    hour = date.dt.hour
    base = volume.groupby(hour).transform(
        lambda s: s.shift(1).rolling(HOD_DAYS, min_periods=HOD_DAYS).median()
    )
    oldest = date.groupby(hour).shift(HOD_DAYS)
    consecutive = (date - oldest) == pd.Timedelta(days=HOD_DAYS)
    return (volume / base.where(base > 0)).where(consecutive)


def updown_ratio(open_: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    up = volume.where(close > open_, 0.0).rolling(UPDOWN_WINDOW, min_periods=UPDOWN_WINDOW).sum()
    down = volume.where(close < open_, 0.0).rolling(UPDOWN_WINDOW, min_periods=UPDOWN_WINDOW).sum()
    return up / down.where(down > 0)


def _bins(price: np.ndarray, lo: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Bin index of ``price`` in ``VP_BINS`` equal bins from ``lo`` (0 for a flat range)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.floor((price - lo) * VP_BINS / width)
    raw = np.where(width > 0, raw, 0.0)
    return np.clip(np.nan_to_num(raw, nan=0.0), 0, VP_BINS - 1).astype(np.int64)


def volume_profile(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, atr: pd.Series
) -> pd.DataFrame:
    """``poc_dist`` ((close - POC) / ATR) and ``in_value_area`` per row, from the profile of
    the ``VP_WINDOW`` candles up to and including the row."""
    n = len(close)
    poc_dist = np.full(n, np.nan)
    in_area = np.full(n, np.nan)
    if n >= VP_WINDOW:
        arrays = [s.to_numpy(float) for s in (high, low, close, volume)]
        wh, wl, wc, wv = (sliding_window_view(a, VP_WINDOW) for a in arrays)
        a14 = atr.to_numpy(float)[VP_WINDOW - 1 :]
        for start in range(0, wh.shape[0], _CHUNK):
            rows = slice(start, min(wh.shape[0], start + _CHUNK))
            h, lo_, c, v = wh[rows], wl[rows], wc[rows], wv[rows]
            bad = np.isnan(h + lo_ + c + v).any(axis=1)
            lo, hi = lo_.min(axis=1), h.max(axis=1)
            width = hi - lo
            bins = _bins((h + lo_ + c) / 3.0, lo[:, None], width[:, None])
            count = bins.shape[0]
            flat = bins + np.arange(count)[:, None] * VP_BINS
            weights = np.where(bad[:, None], 0.0, v)
            hist = np.bincount(
                flat.ravel(), weights=weights.ravel(), minlength=count * VP_BINS
            ).reshape(count, VP_BINS)
            poc = hist.argmax(axis=1)  # first maximum: the lowest bin on ties
            target = VP_VALUE_AREA * hist.sum(axis=1)
            left, right = poc.copy(), poc.copy()
            ar = np.arange(count)
            cum = hist[ar, poc]
            for _ in range(VP_BINS):
                need = cum < target
                if not need.any():
                    break
                lval = np.where(left > 0, hist[ar, np.maximum(left - 1, 0)], -1.0)
                rval = np.where(
                    right < VP_BINS - 1, hist[ar, np.minimum(right + 1, VP_BINS - 1)], -1.0
                )
                go_left = need & (lval >= rval)
                go_right = need & ~go_left
                left = left - go_left
                right = right + go_right
                cum = cum + np.where(go_left, lval, 0.0) + np.where(go_right, rval, 0.0)
            close_bin = _bins(c[:, -1], lo, width)
            centre = lo + (poc + 0.5) * width / VP_BINS
            with np.errstate(invalid="ignore", divide="ignore"):
                dist = (c[:, -1] - centre) / a14[rows]
            ok = ~bad
            poc_dist[VP_WINDOW - 1 + start : VP_WINDOW - 1 + start + count] = np.where(
                ok & np.isfinite(dist), dist, np.nan
            )
            inside = ((close_bin >= left) & (close_bin <= right)).astype(float)
            in_area[VP_WINDOW - 1 + start : VP_WINDOW - 1 + start + count] = np.where(
                ok, inside, np.nan
            )
    return pd.DataFrame(
        {"poc_dist": pd.Series(poc_dist, index=close.index), "in_value_area": in_area},
        index=close.index,
    )


def taker_features(df_1h: pd.DataFrame) -> pd.DataFrame:
    """``st_taker_buy_share_1h`` and ``st_taker_buy_share_24`` (research data; raises
    ``ValueError`` without the ``taker_buy_base`` column)."""
    if "taker_buy_base" not in df_1h.columns:
        raise ValueError("taker features need the taker_buy_base column")
    volume = df_1h["volume"].astype(float)
    taker = df_1h["taker_buy_base"].astype(float)
    vol24 = volume.rolling(24, min_periods=24).sum()
    tak24 = taker.rolling(24, min_periods=24).sum()
    return pd.DataFrame(
        {
            "st_taker_buy_share_1h": taker / volume.where(volume > 0),
            "st_taker_buy_share_24": tak24 / vol24.where(vol24 > 0),
        },
        index=df_1h.index,
    )


def compute_volume(frames: Frames, columns: Collection[str]) -> pd.DataFrame:
    """The requested ``pair``-scope volume columns, indexed like ``frames.df_1h``."""
    wanted = set(columns)
    df = frames.df_1h
    out: dict[str, pd.Series] = {}
    if "st_rel_volume_hod" in wanted:
        out["st_rel_volume_hod"] = rel_volume_hod(df["date"], df["volume"])
    if "st_updown_vol_24" in wanted:
        out["st_updown_vol_24"] = updown_ratio(df["open"], df["close"], df["volume"])
    if {"st_vp_poc_dist_atr", "st_vp_in_value_area"} & wanted:
        atr = ind.atr(df["high"], df["low"], df["close"], _ATR_N)
        vp = volume_profile(df["high"], df["low"], df["close"], df["volume"], atr)
        out["st_vp_poc_dist_atr"] = vp["poc_dist"]
        out["st_vp_in_value_area"] = vp["in_value_area"]
    return pd.DataFrame({c: out[c] for c in columns if c in out}, index=df.index)
