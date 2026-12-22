from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from trading_system.evidence.inputs import perturbations
from trading_system.strategies.base import TradeView


def make_frame(close: list[float], **extra: list[float] | float) -> pd.DataFrame:
    """A feature frame: OHLCV around ``close`` plus the fixed feature columns."""
    c = np.asarray(close, dtype=float)
    n = len(c)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
            "open": np.concatenate([[c[0]], c[:-1]]),
            "high": c * 1.002,
            "low": c * 0.998,
            "close": c,
            "volume": np.full(n, 100.0),
            "atr14": np.full(n, 1.0),
            "h4_close": c,
            "h4_ema50": c * 0.99,
            "h4_ema200": c * 0.95,
        }
    )
    for k, v in extra.items():
        df[k] = v
    return df


def param_sets(base: dict[str, float]) -> list[dict[str, float]]:
    """``base`` followed by its 20% perturbations."""
    return [dict(base), *({**base, **p} for p in perturbations(base, 0.2))]


def trade_samples(
    frames: list[pd.DataFrame],
    signals_of: Callable[[pd.DataFrame], pd.DataFrame],
    params: dict[str, float],
    n: int,
) -> list[tuple[TradeView, dict[str, Any], dict[str, float]]]:
    """``n`` random (trade, row, params) triples over one of the first three ``frames`` (picked
    by the seeded rng) and its ``signals_of(frame)``."""
    rng = np.random.default_rng(42)
    frame = frames[int(rng.integers(0, 3))]
    signals = signals_of(frame)
    out = []
    for _ in range(n):
        i = int(rng.integers(0, len(frame)))
        row: dict[str, Any] = {**frame.iloc[i].to_dict(), **signals.iloc[i].to_dict()}
        close = float(row["close"])
        entry = close * float(rng.uniform(0.97, 1.03))
        target = None if rng.random() < 0.2 else close * float(rng.uniform(0.98, 1.04))
        trade = TradeView(
            entry_price=entry,
            stop=entry * float(rng.uniform(0.95, 0.99)),
            target=target,
            hours_open=float(rng.uniform(0, 110)),
            highest_close=entry * float(rng.uniform(1.0, 1.06)),
        )
        if rng.random() < 0.3:
            row["h4_close"] = float(row["h4_ema50"]) * float(rng.uniform(0.98, 1.02))
        out.append((trade, row, dict(params)))
    return out
