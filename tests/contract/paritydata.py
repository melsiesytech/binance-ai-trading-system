"""Fixed synthetic market for the parity job (screener vs Freqtrade on the same candles).

``regime_market`` cycles through an uptrend with pullbacks (trend-pullback), a steady decline
that ends the 4h uptrend, a long sideways range whose dips close below the lower band and
recover within hours (range-reversion), and a compression that breaks out on high volume
(vol-breakout). Quote volume stays far above ``regime.yaml`` ``min_quote_volume_24h`` (5M USDT
a day): about 2M USDT an hour. The data is deterministic for a given ``seed``; each pair gets
its own draws and phase.

The risk engine runs in the Freqtrade backtest but not in the screener's one-slot view, so the
market is built to stay clear of its refusals: few losing streaks (the consecutive-loss
cooldown) and shallow drawdowns (loss limits). A range dip opens with a capitulation wick below
the whole dip, so the range-reversion swing-low stop of a signal on the way down is not hit
while the dip finishes; without it every dip gave three losses in a row.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

START = pd.Timestamp("2025-01-01 08:00", tz="UTC")
"""First candle: 1,000 warm-up hours before 2025-02-12, where Freqtrade starts loading when
the timerange starts on 2025-02-12, so both engines read the same warm-up."""
QUOTE_PER_HOUR = 2_000_000.0
_DIP = np.array([0.2, 0.45, 0.7, 0.9, 1.0, 0.8, 0.55, 0.3, 0.12, 0.03])
_PRICE = {"BTC/USDT": 60000.0, "ETH/USDT": 3000.0}


def _segments(
    rng: np.random.Generator, n: int, phase: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-hour log returns, volume multipliers and extra lower-wick depth (log)."""
    ret: list[np.ndarray] = []
    vol: list[np.ndarray] = []
    dive: list[np.ndarray] = []

    def add(r: np.ndarray, v: np.ndarray, d: np.ndarray | None = None) -> None:
        ret.append(r)
        vol.append(v)
        dive.append(np.zeros(len(r)) if d is None else d)

    while sum(len(r) for r in ret) < n:
        # uptrend with hourly pullbacks (trend-pullback, vol-breakout on volume spikes)
        m = int(rng.integers(320, 420))
        t = np.arange(m)
        log = 0.0011 * t + 0.025 * np.sin(2 * np.pi * t / 40 + phase)
        log += np.cumsum(rng.normal(0, 0.003, m))
        spikes = np.where(rng.random(m) < 0.08, rng.uniform(2.0, 3.0, m), 1.0)
        add(np.diff(log, prepend=0.0), rng.uniform(0.8, 1.2, m) * spikes)
        # steady decline: ends the 4h uptrend before the range
        m = int(rng.integers(100, 140))
        add(-0.002 + rng.normal(0, 0.002, m), rng.uniform(0.8, 1.2, m))
        # sideways range: gentle swings and dips that recover within hours (range-reversion);
        # each dip opens with a capitulation wick below the whole dip
        m = int(rng.integers(800, 1000))
        t = np.arange(m)
        log = 0.012 * np.sin(2 * np.pi * t / 14 + phase) + rng.normal(0, 0.0015, m)
        wick = np.zeros(m)
        at = int(rng.integers(30, 60))
        while at < m - len(_DIP):
            depth = rng.uniform(0.02, 0.03)
            log[at : at + len(_DIP)] -= depth * _DIP
            wick[at] = 1.15 * depth
            at += int(rng.integers(30, 60))
        log -= np.linspace(0.0, log[-1], m)  # ends where it started
        add(np.diff(log, prepend=0.0), rng.uniform(0.8, 1.2, m), wick)
        # compression, then a breakout on high volume that keeps going (vol-breakout)
        m = int(rng.integers(100, 160))
        add(rng.normal(0, 0.0012, m), rng.uniform(0.5, 0.8, m))
        m = int(rng.integers(60, 120))
        add(0.004 + rng.normal(0, 0.004, m), rng.uniform(2.0, 3.5, m))
    return (
        np.concatenate(ret)[:n],
        np.concatenate(vol)[:n],
        np.concatenate(dive)[:n],
    )


def regime_market(pairs: Sequence[str], n: int = 6000, seed: int = 7) -> dict[str, pd.DataFrame]:
    """``n`` 1h candles (``date, open, high, low, close, volume``) for ``pairs`` from
    ``START``."""
    out: dict[str, pd.DataFrame] = {}
    for k, pair in enumerate(pairs):
        rng = np.random.default_rng(seed * 1000 + k)
        ret, vol_mult, dive = _segments(rng, n, phase=1.3 * k)
        close = _PRICE.get(pair, 100.0) * np.exp(np.cumsum(ret))
        open_ = np.concatenate([[close[0]], close[:-1]])
        wick = np.abs(rng.normal(0, 0.0015, (2, n)))
        high = np.maximum(open_, close) * (1 + wick[0])
        low = np.minimum(open_, close) * (1 - wick[1]) * np.exp(-dive)
        volume = QUOTE_PER_HOUR * vol_mult / close
        out[pair] = pd.DataFrame(
            {
                "date": pd.date_range(START, periods=n, freq="1h"),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
        )
    return out
