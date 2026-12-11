"""Causal technical indicators on float price series.

Every function is causal: the value at row ``t`` uses rows ``≤ t`` only, so appending
later candles never changes earlier values (no look-ahead). Warm-up rows are NaN,
never forward-filled. Wilder smoothing is ``ewm(alpha=1/n, adjust=False)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _wilder(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False, min_periods=n).mean()


def sma(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n, min_periods=n).mean()


def rolling_median(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n, min_periods=n).median()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = _wilder(delta.clip(lower=0), n)
    loss = _wilder(-delta.clip(upper=0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100 - 100 / (1 + gain / loss)
    out = out.mask((loss == 0) & (gain > 0), 100.0)
    out = out.mask((loss == 0) & (gain == 0), 50.0)  # no movement at all
    return out.mask(gain.isna() | loss.isna())


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev = close.shift(1)
    return pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    return _wilder(true_range(high, low, close), n)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = _wilder(true_range(high, low, close), n)
    plus_di = 100 * _wilder(plus_dm, n) / tr
    minus_di = 100 * _wilder(minus_dm, n) / tr
    total = plus_di + minus_di
    dx = (100 * (plus_di - minus_di).abs() / total).where(total != 0, 0.0)
    dx[total.isna()] = np.nan
    return _wilder(dx, n)


def bollinger(
    close: pd.Series, n: int = 20, k: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = sma(close, n)
    std = close.rolling(n, min_periods=n).std(ddof=0)
    return mid, mid + k * std, mid - k * std


def donchian_high(high: pd.Series, n: int) -> pd.Series:
    """Highest high of the previous ``n`` candles, excluding the current one."""
    return high.shift(1).rolling(n, min_periods=n).max()


def donchian_low(low: pd.Series, n: int) -> pd.Series:
    """Lowest low of the previous ``n`` candles, excluding the current one."""
    return low.shift(1).rolling(n, min_periods=n).min()


def rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    """Share of the last ``window`` values (current included) that are ≤ the current one."""

    def rank(values: np.ndarray) -> float:
        return float(np.mean(values <= values[-1]))

    return series.rolling(window, min_periods=window).apply(rank, raw=True)
