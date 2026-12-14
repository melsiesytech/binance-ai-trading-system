"""Trend features: log-price slope and R², EMA stacks, ADX and trend age (all causal)."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

from trading_system.features import indicators as ind
from trading_system.features.state.frames import Frames
from trading_system.features.state.registry import FeatureDef, Timeframe, register

SLOPE_WINDOWS = (24, 168, 720)
_TF_HOURS: dict[Timeframe, int] = {"1h": 1, "4h": 4, "1d": 24}
_EMA_WARMUP = 200  # candles of the timeframe; EMA200 is the slowest
_ADX_WARMUP = 27  # first valid ADX is row 26 (measured; see test_warmup_matches_first_valid_row)


def _first_visible(hours: int, candles: int) -> int:
    """1h candles until the ``candles``-th complete tf candle is visible."""
    return candles * hours


for _n in SLOPE_WINDOWS:
    register(
        FeatureDef(
            f"st_slope_{_n}",
            "trend",
            "pair",
            "1h",
            f"OLS slope of ln(close) on 0..n-1 over the last n={_n} 1h candles, per hour.",
            "ols_slope",
            _n,
        )
    )
    register(
        FeatureDef(
            f"st_r2_{_n}",
            "trend",
            "pair",
            "1h",
            f"R-squared of the ln(close) OLS fit over the last n={_n} 1h candles "
            "(0 when the variance is 0).",
            "ols_slope",
            _n,
        )
    )
for _tf, _h in _TF_HOURS.items():
    register(
        FeatureDef(
            f"st_ema_stack_{_tf}",
            "trend",
            "pair",
            _tf,
            f"+1 if EMA20 > EMA50 > EMA200 on {_tf} closes, -1 if EMA20 < EMA50 < EMA200, "
            "else 0; NaN in warm-up.",
            "indicators.ema",
            _first_visible(_h, _EMA_WARMUP),
        )
    )
    register(
        FeatureDef(
            f"st_adx14_{_tf}",
            "trend",
            "pair",
            _tf,
            f"ADX(14) on {_tf} candles.",
            "indicators.adx",
            _first_visible(_h, _ADX_WARMUP),
        )
    )
register(
    FeatureDef(
        "st_ema_stack_sum",
        "trend",
        "pair",
        "1d",
        "Sum of st_ema_stack_1h, st_ema_stack_4h and st_ema_stack_1d (-3..+3); NaN if any is NaN.",
        "st_ema_stack_*",
        _first_visible(24, _EMA_WARMUP),
    )
)
for _tf in ("1h", "4h"):
    register(
        FeatureDef(
            f"st_trend_age_{_tf}",
            "trend",
            "pair",
            _tf,
            f"Consecutive {_tf} candles with the current non-zero st_ema_stack_{_tf} sign "
            "(0 when the stack is 0; NaN in warm-up).",
            "st_ema_stack_*",
            _first_visible(_TF_HOURS[_tf], _EMA_WARMUP),
        )
    )


def ols_slope_r2(log_close: pd.Series, n: int) -> tuple[pd.Series, pd.Series]:
    """Rolling OLS slope and R² of ``log_close`` against 0..n-1."""
    x = np.arange(n, dtype=float)
    xc = x - x.mean()
    sxx = float(np.sum(xc * xc))

    def slope(values: np.ndarray) -> float:
        return float(np.sum(xc * (values - values.mean())) / sxx)

    def r2(values: np.ndarray) -> float:
        syy = float(np.sum((values - values.mean()) ** 2))
        if syy == 0.0:
            return 0.0
        sxy = float(np.sum(xc * (values - values.mean())))
        return min(1.0, (sxy * sxy) / (sxx * syy))

    roll = log_close.rolling(n, min_periods=n)
    return roll.apply(slope, raw=True), roll.apply(r2, raw=True)


def ema_stack(close: pd.Series) -> pd.Series:
    e20, e50, e200 = ind.ema(close, 20), ind.ema(close, 50), ind.ema(close, 200)
    out = pd.Series(0.0, index=close.index)
    out[(e20 > e50) & (e50 > e200)] = 1.0
    out[(e20 < e50) & (e50 < e200)] = -1.0
    return out.mask(e200.isna())


def trend_age(stack: pd.Series) -> pd.Series:
    """Run length of the current non-zero stack sign; 0 when the stack is 0, NaN while NaN."""
    valid = stack.notna()
    filled = stack.fillna(0.0)
    run = (filled != filled.shift()).cumsum()
    age = filled.groupby(run).cumcount() + 1
    return age.where(filled != 0, 0).where(valid).astype(float)


def compute_trend(frames: Frames, columns: Collection[str]) -> pd.DataFrame:
    """The requested trend columns, indexed like ``frames.df_1h``."""
    df = frames.df_1h
    out: dict[str, pd.Series] = {}
    for n in SLOPE_WINDOWS:
        if f"st_slope_{n}" in columns or f"st_r2_{n}" in columns:
            slope, r2 = ols_slope_r2(np.log(df["close"]), n)
            out[f"st_slope_{n}"], out[f"st_r2_{n}"] = slope, r2
    stacks: dict[str, pd.Series] = {}
    for tf, hours in _TF_HOURS.items():
        wants_stack = {f"st_ema_stack_{tf}", "st_ema_stack_sum", f"st_trend_age_{tf}"} & set(
            columns
        )
        if wants_stack:
            tf_stack = ema_stack(frames.candles(hours)["close"])
            stacks[tf] = frames.on_1h(hours, tf_stack)
            if f"st_trend_age_{tf}" in columns:
                out[f"st_trend_age_{tf}"] = frames.on_1h(hours, trend_age(tf_stack))
        if f"st_adx14_{tf}" in columns:
            c = frames.candles(hours)
            out[f"st_adx14_{tf}"] = frames.on_1h(
                hours, ind.adx(c["high"], c["low"], c["close"], 14)
            )
    for stack_tf, series in stacks.items():
        out[f"st_ema_stack_{stack_tf}"] = series
    if "st_ema_stack_sum" in columns:
        out["st_ema_stack_sum"] = pd.concat([stacks[tf] for tf in _TF_HOURS], axis=1).sum(
            axis=1, min_count=len(_TF_HOURS)
        )
    return pd.DataFrame({c: out[c] for c in columns if c in out}, index=df.index)
