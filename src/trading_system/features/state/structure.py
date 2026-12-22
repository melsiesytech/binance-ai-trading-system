"""Structure features: confirmed fractal swings, HH/HL state, support/resistance, range position.

A fractal (k = 2) at candle ``i`` needs the 2 candles after it, so it is visible from the close
of candle ``i + 2`` and then held until the next one (all causal)."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from trading_system.features import indicators as ind
from trading_system.features.state.frames import Frames
from trading_system.features.state.registry import TF_HOURS, FeatureDef, register

K = 2  # candles on each side of a fractal
SR_WINDOW = 200  # candles of the timeframe searched for support and resistance
RANGE_WINDOW = 20
TOUCH_ATR = 0.5
_ATR_N = 14
_CHUNK = 4096

for _tf, _h in TF_HOURS.items():
    _first_swing = (2 * K + 1) * _h  # first fractal: candle 2, confirmed at candle 4
    register(
        FeatureDef(
            f"st_swing_high_{_tf}",
            "structure",
            "pair",
            _tf,
            f"High of the latest confirmed {_tf} fractal high (strictly above the {K} highs "
            f"before and the {K} after); visible from the close of the candle {K} after it.",
            "fractal k=2",
            _first_swing,
            True,
        )
    )
    register(
        FeatureDef(
            f"st_swing_low_{_tf}",
            "structure",
            "pair",
            _tf,
            f"Low of the latest confirmed {_tf} fractal low (strictly below the {K} lows "
            f"before and the {K} after); visible from the close of the candle {K} after it.",
            "fractal k=2",
            _first_swing,
            True,
        )
    )
    register(
        FeatureDef(
            f"st_hh_hl_{_tf}",
            "structure",
            "pair",
            _tf,
            f"+1 if the last two confirmed {_tf} swing highs and the last two swing lows are "
            "both rising, -1 if both falling, else 0; NaN until two of each are confirmed.",
            "fractal k=2",
            8 * _h,  # two highs need >= 3 candles between them: confirmed at candle 7
            True,
        )
    )
    register(
        FeatureDef(
            f"st_support_dist_atr_{_tf}",
            "structure",
            "pair",
            _tf,
            f"(close - nearest confirmed swing low below close) / ATR14 of {_tf}, swings from "
            f"the last {SR_WINDOW} {_tf} candles; NaN if there is none.",
            "fractal k=2, indicators.atr",
            _ATR_N * _h,
            True,
        )
    )
    register(
        FeatureDef(
            f"st_resistance_dist_atr_{_tf}",
            "structure",
            "pair",
            _tf,
            f"(nearest confirmed swing high above close - close) / ATR14 of {_tf}, swings from "
            f"the last {SR_WINDOW} {_tf} candles; NaN if there is none.",
            "fractal k=2, indicators.atr",
            _ATR_N * _h,
            True,
        )
    )
    register(
        FeatureDef(
            f"st_support_touches_{_tf}",
            "structure",
            "pair",
            _tf,
            f"Confirmed {_tf} swing lows within {TOUCH_ATR} ATR of the support of "
            f"st_support_dist_atr_{_tf} (itself included) in the same {SR_WINDOW} candles.",
            "fractal k=2, indicators.atr",
            _ATR_N * _h,
            True,
        )
    )
    register(
        FeatureDef(
            f"st_range_pos_{_tf}",
            "structure",
            "pair",
            _tf,
            f"(close - min low {RANGE_WINDOW}) / (max high {RANGE_WINDOW} - min low "
            f"{RANGE_WINDOW}) on {_tf} candles; 0.5 when the range is flat.",
            "rolling min/max",
            RANGE_WINDOW * _h,
        )
    )


def _pivots(high: np.ndarray, low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boolean fractal flags at the pivot candle (not yet confirmed)."""
    n = len(high)
    ph = np.zeros(n, dtype=bool)
    pl = np.zeros(n, dtype=bool)
    if n >= 2 * K + 1:
        wh = sliding_window_view(high, 2 * K + 1)
        wl = sliding_window_view(low, 2 * K + 1)
        others_h = np.delete(wh, K, axis=1).max(axis=1)
        others_l = np.delete(wl, K, axis=1).min(axis=1)
        ph[K : n - K] = wh[:, K] > others_h
        pl[K : n - K] = wl[:, K] < others_l
    return ph, pl


def _confirmed_events(values: np.ndarray, pivot: np.ndarray) -> pd.Series:
    """The pivot's price placed on the row where it is confirmed (``K`` rows later)."""
    return pd.Series(np.where(pivot, values, np.nan)).shift(K)


def swing_levels(high: pd.Series, low: pd.Series) -> pd.DataFrame:
    """``high`` / ``low``: price of the latest confirmed fractal high / low, held."""
    ph, pl = _pivots(high.to_numpy(float), low.to_numpy(float))
    return pd.DataFrame(
        {
            "high": _confirmed_events(high.to_numpy(float), ph).ffill(),
            "low": _confirmed_events(low.to_numpy(float), pl).ffill(),
        },
        index=high.index,
    )


def _direction(events: pd.Series) -> np.ndarray:
    """Sign of the last two confirmed swings (+1 rising, -1 falling), held; NaN until two."""
    last = events.ffill()
    prev = events.dropna().shift(1).reindex(events.index).ffill()
    return np.asarray(np.sign((last - prev).to_numpy(float)), dtype=float)


def hh_hl_state(high: pd.Series, low: pd.Series) -> pd.Series:
    ph, pl = _pivots(high.to_numpy(float), low.to_numpy(float))
    highs = _direction(_confirmed_events(high.to_numpy(float), ph))
    lows = _direction(_confirmed_events(low.to_numpy(float), pl))
    out = np.where(
        (highs == 1) & (lows == 1), 1.0, np.where((highs == -1) & (lows == -1), -1.0, 0.0)
    )
    return pd.Series(np.where(np.isnan(highs) | np.isnan(lows), np.nan, out), index=high.index)


def support_resistance(
    high: pd.Series, low: pd.Series, close: pd.Series, atr: pd.Series
) -> pd.DataFrame:
    """``support_dist``, ``resistance_dist`` (in ATR) and ``touches`` (swing lows near the
    support) from confirmed swings of the last ``SR_WINDOW`` candles (rows ``j-199..j-2``)."""
    h, lo = high.to_numpy(float), low.to_numpy(float)
    ph, pl = _pivots(h, lo)
    swing_h = np.where(ph, h, np.nan)
    swing_l = np.where(pl, lo, np.nan)
    c, a = close.to_numpy(float), atr.to_numpy(float)
    n = len(c)
    if n == 0:
        empty = pd.Series([], index=close.index, dtype=float)
        return pd.DataFrame({"support_dist": empty, "resistance_dist": empty, "touches": empty})
    pad = np.full(SR_WINDOW - 1, np.nan)
    wins_h = sliding_window_view(np.concatenate([pad, swing_h]), SR_WINDOW)
    wins_l = sliding_window_view(np.concatenate([pad, swing_l]), SR_WINDOW)
    support = np.full(n, np.nan)
    resistance = np.full(n, np.nan)
    touches = np.full(n, np.nan)
    for start in range(0, n, _CHUNK):
        rows = slice(start, min(n, start + _CHUNK))
        wl = wins_l[rows].copy()
        wh = wins_h[rows].copy()
        wl[:, -K:] = np.nan  # candles j-1 and j cannot be confirmed yet
        wh[:, -K:] = np.nan
        cc, aa = c[rows][:, None], a[rows][:, None]
        below = np.where(wl < cc, wl, -np.inf).max(axis=1)
        above = np.where(wh > cc, wh, np.inf).min(axis=1)
        sup = np.where(np.isfinite(below), below, np.nan)
        support[rows] = sup
        resistance[rows] = np.where(np.isfinite(above), above, np.nan)
        near = np.abs(wl - sup[:, None]) <= TOUCH_ATR * aa
        touches[rows] = np.where(np.isnan(sup) | np.isnan(aa[:, 0]), np.nan, near.sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        s_dist = (c - support) / a
        r_dist = (resistance - c) / a
    idx = close.index
    return pd.DataFrame(
        {
            "support_dist": pd.Series(np.where(np.isfinite(s_dist), s_dist, np.nan), index=idx),
            "resistance_dist": pd.Series(np.where(np.isfinite(r_dist), r_dist, np.nan), index=idx),
            "touches": pd.Series(touches, index=idx),
        }
    )


def range_position(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    top = high.rolling(RANGE_WINDOW, min_periods=RANGE_WINDOW).max()
    bottom = low.rolling(RANGE_WINDOW, min_periods=RANGE_WINDOW).min()
    span = top - bottom
    pos = (close - bottom) / span.where(span > 0)
    return pos.mask((span == 0) & span.notna(), 0.5)


def compute_structure(frames: Frames, columns: Collection[str]) -> pd.DataFrame:
    """The requested structure columns, indexed like ``frames.df_1h``."""
    wanted = set(columns)
    out: dict[str, pd.Series] = {}
    for tf, hours in TF_HOURS.items():
        names = {
            f"st_swing_high_{tf}",
            f"st_swing_low_{tf}",
            f"st_hh_hl_{tf}",
            f"st_support_dist_atr_{tf}",
            f"st_resistance_dist_atr_{tf}",
            f"st_support_touches_{tf}",
            f"st_range_pos_{tf}",
        }
        if not names & wanted:
            continue
        c = frames.candles(hours)
        if wanted & {f"st_swing_high_{tf}", f"st_swing_low_{tf}"}:
            sw = swing_levels(c["high"], c["low"])
            out[f"st_swing_high_{tf}"] = frames.on_1h(hours, sw["high"])
            out[f"st_swing_low_{tf}"] = frames.on_1h(hours, sw["low"])
        if f"st_hh_hl_{tf}" in wanted:
            out[f"st_hh_hl_{tf}"] = frames.on_1h(hours, hh_hl_state(c["high"], c["low"]))
        if wanted & {
            f"st_support_dist_atr_{tf}",
            f"st_resistance_dist_atr_{tf}",
            f"st_support_touches_{tf}",
        }:
            atr = ind.atr(c["high"], c["low"], c["close"], _ATR_N)
            sr = support_resistance(c["high"], c["low"], c["close"], atr)
            out[f"st_support_dist_atr_{tf}"] = frames.on_1h(hours, sr["support_dist"])
            out[f"st_resistance_dist_atr_{tf}"] = frames.on_1h(hours, sr["resistance_dist"])
            out[f"st_support_touches_{tf}"] = frames.on_1h(hours, sr["touches"])
        if f"st_range_pos_{tf}" in wanted:
            out[f"st_range_pos_{tf}"] = frames.on_1h(
                hours, range_position(c["high"], c["low"], c["close"])
            )
    return pd.DataFrame({c: out[c] for c in columns if c in out}, index=frames.df_1h.index)
