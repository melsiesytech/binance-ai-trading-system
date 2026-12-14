"""Synthetic 1h data for state-feature tests: trend, range and breakout segments."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def synthetic_1h(
    n: int, seed: int, *, start: str = "2024-01-01", taker: bool = True
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = np.zeros(n)
    vol = np.zeros(n)
    i = 0
    while i < n:
        length = int(rng.integers(120, 600))
        kind = int(rng.integers(0, 3))  # 0 trend, 1 range, 2 breakout
        seg = slice(i, min(n, i + length))
        if kind == 0:
            drift[seg] = rng.choice([-1.0, 1.0]) * 0.0008
            vol[seg] = 0.006
        elif kind == 1:
            drift[seg] = 0.0
            vol[seg] = 0.003
        else:
            drift[seg] = rng.choice([-1.0, 1.0]) * 0.002
            vol[seg] = 0.014
        i += length
    ret = drift + rng.normal(0.0, 1.0, n) * vol
    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[100.0], close[:-1]])
    wick = np.abs(rng.normal(0.0, 1.0, (2, n))) * vol * 0.5
    high = np.maximum(open_, close) * (1.0 + wick[0])
    low = np.minimum(open_, close) * (1.0 - wick[1])
    volume = rng.uniform(50.0, 150.0, n) * (1.0 + 4.0 * np.abs(ret) / 0.01)
    df = pd.DataFrame(
        {
            "date": pd.date_range(start, periods=n, freq="1h", tz="UTC"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    if taker:
        df["quote_volume"] = volume * close
        df["taker_buy_base"] = volume * rng.uniform(0.3, 0.7, n)
    return df


def synthetic_panel(symbols: Sequence[str], n: int, seed: int) -> dict[str, pd.DataFrame]:
    return {s: synthetic_1h(n, seed * 1000 + k) for k, s in enumerate(symbols)}
