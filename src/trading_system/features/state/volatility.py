"""Volatility features: ATR%, range-based realised volatility, percentile ranks (all causal)."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

from trading_system.features import indicators as ind
from trading_system.features.state.frames import Frames
from trading_system.features.state.registry import FeatureDef, Timeframe, register

RV_WINDOW = 24
RANK_WINDOW = 2160  # 90 days of 1h candles
VOV_WINDOW = 168
_TF_HOURS: dict[Timeframe, int] = {"1h": 1, "4h": 4, "1d": 24}
_LN2 = float(np.log(2.0))

for _tf, _h in _TF_HOURS.items():
    register(
        FeatureDef(
            f"st_atr_pct_{_tf}",
            "volatility",
            "pair",
            _tf,
            f"ATR(14) / close on {_tf} candles.",
            "indicators.atr",
            14 * _h,
        )
    )
register(
    FeatureDef(
        "st_rv_parkinson_24",
        "volatility",
        "pair",
        "1h",
        "Parkinson volatility: sqrt(mean(ln(H/L)^2) / (4 ln 2)) over 24 1h candles.",
        "range estimator",
        RV_WINDOW,
    )
)
register(
    FeatureDef(
        "st_rv_gk_24",
        "volatility",
        "pair",
        "1h",
        "Garman-Klass volatility: sqrt(max(0, mean(0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2))) "
        "over 24 1h candles.",
        "range estimator",
        RV_WINDOW,
    )
)
register(
    FeatureDef(
        "st_rv_pct_rank",
        "volatility",
        "pair",
        "1h",
        f"Share of the last {RANK_WINDOW} st_rv_gk_24 values that are <= the current one.",
        "indicators.rolling_percentile",
        RV_WINDOW + RANK_WINDOW - 1,
    )
)
register(
    FeatureDef(
        "st_bb_width_pct_rank",
        "volatility",
        "pair",
        "1h",
        f"Share of the last {RANK_WINDOW} Bollinger(20, 2) widths ((upper - lower) / mid) "
        "that are <= the current one.",
        "indicators.bollinger, indicators.rolling_percentile",
        20 + RANK_WINDOW - 1,
    )
)
register(
    FeatureDef(
        "st_vol_state",
        "volatility",
        "pair",
        "1h",
        "-1 if st_bb_width_pct_rank <= 0.2, +1 if >= 0.8, else 0; NaN while the rank is NaN.",
        "st_bb_width_pct_rank",
        20 + RANK_WINDOW - 1,
    )
)
register(
    FeatureDef(
        "st_vol_of_vol_168",
        "volatility",
        "pair",
        "1h",
        f"Std (ddof 1) divided by mean of st_rv_gk_24 over {VOV_WINDOW} 1h candles; NaN when "
        "the mean is 0.",
        "range estimator",
        RV_WINDOW + VOV_WINDOW - 1,
    )
)


def parkinson(high: pd.Series, low: pd.Series, window: int = RV_WINDOW) -> pd.Series:
    hl2 = np.log(high / low) ** 2
    return np.sqrt(hl2.rolling(window, min_periods=window).mean() / (4 * _LN2))


def garman_klass(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, window: int = RV_WINDOW
) -> pd.Series:
    term = 0.5 * np.log(high / low) ** 2 - (2 * _LN2 - 1) * np.log(close / open_) ** 2
    return np.sqrt(term.rolling(window, min_periods=window).mean().clip(lower=0.0))


def vol_state(rank: pd.Series) -> pd.Series:
    out = pd.Series(0.0, index=rank.index)
    out[rank <= 0.2] = -1.0
    out[rank >= 0.8] = 1.0
    return out.mask(rank.isna())


def compute_volatility(frames: Frames, columns: Collection[str]) -> pd.DataFrame:
    """The requested volatility columns, indexed like ``frames.df_1h``."""
    df = frames.df_1h
    out: dict[str, pd.Series] = {}
    for tf, hours in _TF_HOURS.items():
        if f"st_atr_pct_{tf}" in columns:
            c = frames.candles(hours)
            atr = ind.atr(c["high"], c["low"], c["close"], 14)
            out[f"st_atr_pct_{tf}"] = frames.on_1h(hours, atr / c["close"])
    if "st_rv_parkinson_24" in columns:
        out["st_rv_parkinson_24"] = parkinson(df["high"], df["low"])
    gk_needed = {"st_rv_gk_24", "st_rv_pct_rank", "st_vol_of_vol_168"} & set(columns)
    if gk_needed:
        gk = garman_klass(df["open"], df["high"], df["low"], df["close"])
        out["st_rv_gk_24"] = gk
        if "st_rv_pct_rank" in columns:
            out["st_rv_pct_rank"] = ind.rolling_percentile(gk, RANK_WINDOW)
        roll = gk.rolling(VOV_WINDOW, min_periods=VOV_WINDOW)
        out["st_vol_of_vol_168"] = roll.std() / roll.mean().replace(0.0, np.nan)
    if {"st_bb_width_pct_rank", "st_vol_state"} & set(columns):
        mid, upper, lower = ind.bollinger(df["close"], 20, 2.0)
        rank = ind.rolling_percentile((upper - lower) / mid, RANK_WINDOW)
        out["st_bb_width_pct_rank"] = rank
        out["st_vol_state"] = vol_state(rank)
    return pd.DataFrame({c: out[c] for c in columns if c in out}, index=df.index)
