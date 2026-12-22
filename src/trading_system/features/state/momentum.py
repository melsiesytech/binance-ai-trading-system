"""Momentum features: log returns, RSI per timeframe, RSI divergence and acceleration."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

from trading_system.features import indicators as ind
from trading_system.features.state.frames import Frames
from trading_system.features.state.registry import TF_HOURS, FeatureDef, register

RETURN_WINDOWS = (1, 4, 24, 168, 720)
_RSI_N = 14
_RSI_FIRST = _RSI_N + 1  # the first diff is NaN, so the first valid RSI is candle 14
_LAG = 24

for _n in RETURN_WINDOWS:
    register(
        FeatureDef(
            f"st_ret_{_n}",
            "momentum",
            "pair",
            "1h",
            f"ln(close / close {_n} 1h candles earlier).",
            "log return",
            _n + 1,
        )
    )
for _tf, _h in TF_HOURS.items():
    register(
        FeatureDef(
            f"st_rsi14_{_tf}",
            "momentum",
            "pair",
            _tf,
            f"RSI(14) on {_tf} candles.",
            "indicators.rsi",
            _RSI_FIRST * _h,
        )
    )
register(
    FeatureDef(
        "st_rsi_div_24",
        "momentum",
        "pair",
        "1h",
        "+1 if close < close 24 candles earlier and RSI14 > RSI14 24 candles earlier (bullish), "
        "-1 if the opposite (bearish), else 0.",
        "indicators.rsi",
        _RSI_FIRST + _LAG,
    )
)
register(
    FeatureDef(
        "st_accel_24",
        "momentum",
        "pair",
        "1h",
        "st_ret_24 minus its value 24 candles earlier.",
        "log return",
        _LAG + 1 + _LAG,
    )
)


def log_return(close: pd.Series, n: int) -> pd.Series:
    return pd.Series(np.log(close / close.shift(n)), index=close.index)


def acceleration(ret24: pd.Series) -> pd.Series:
    return ret24 - ret24.shift(_LAG)


def rsi_divergence(close: pd.Series, rsi: pd.Series) -> pd.Series:
    price, osc = close - close.shift(_LAG), rsi - rsi.shift(_LAG)
    out = pd.Series(0.0, index=close.index)
    out[(price < 0) & (osc > 0)] = 1.0
    out[(price > 0) & (osc < 0)] = -1.0
    return out.mask(price.isna() | osc.isna())


def compute_momentum(frames: Frames, columns: Collection[str]) -> pd.DataFrame:
    """The requested momentum columns, indexed like ``frames.df_1h``."""
    wanted = set(columns)
    df = frames.df_1h
    out: dict[str, pd.Series] = {}
    for n in RETURN_WINDOWS:
        if f"st_ret_{n}" in wanted:
            out[f"st_ret_{n}"] = log_return(df["close"], n)
    if "st_accel_24" in wanted:
        out["st_accel_24"] = acceleration(log_return(df["close"], 24))
    for tf, hours in TF_HOURS.items():
        if f"st_rsi14_{tf}" in wanted or (tf == "1h" and "st_rsi_div_24" in wanted):
            c = frames.candles(hours)
            rsi = ind.rsi(c["close"], _RSI_N)
            if f"st_rsi14_{tf}" in wanted:
                out[f"st_rsi14_{tf}"] = frames.on_1h(hours, rsi)
            if tf == "1h" and "st_rsi_div_24" in wanted:
                out["st_rsi_div_24"] = rsi_divergence(df["close"], rsi)
    return pd.DataFrame({c: out[c] for c in columns if c in out}, index=df.index)
