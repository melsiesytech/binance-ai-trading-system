"""Pair correlation for the CORRELATED_EXPOSURE risk check
(PORTFOLIO_MANAGEMENT_SPECIFICATION.md). Pearson correlation of 1h log returns over the
last ``window`` closed candles both pairs share, up to the decision candle only. Too little
shared history, a missing frame or a flat series gives 1.0: the worst case (fail closed)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime
from decimal import Decimal

import numpy as np
import pandas as pd

WINDOW = 720  # 30 days of 1h candles
MIN_COMMON = 240  # 10 days
WORST = Decimal(1)
_Q = Decimal("0.000001")


def _returns(frame: pd.DataFrame | None, at: datetime) -> pd.Series | None:
    if frame is None or frame.empty:
        return None
    closed = frame.loc[frame["date"] <= pd.Timestamp(at), ["date", "close"]]
    series = pd.Series(np.log(closed["close"].to_numpy(dtype=float)), index=closed["date"])
    return series.diff().dropna()


def pair_correlations(
    frames: Callable[[str], pd.DataFrame | None],
    pair: str,
    others: Iterable[str],
    at: datetime,
    window: int = WINDOW,
    min_common: int = MIN_COMMON,
) -> dict[str, Decimal]:
    """Correlation of ``pair`` with each of ``others``, using candles opened at or before
    ``at`` (the decision candle)."""
    base = _returns(frames(pair), at)
    out: dict[str, Decimal] = {}
    for other in others:
        series = _returns(frames(other), at)
        if base is None or series is None:
            out[other] = WORST
            continue
        joined = pd.concat([base, series], axis=1, join="inner").dropna().tail(window)
        if len(joined) < min_common:
            out[other] = WORST
            continue
        a, b = joined.iloc[:, 0].to_numpy(), joined.iloc[:, 1].to_numpy()
        if np.std(a) == 0 or np.std(b) == 0:
            out[other] = WORST
            continue
        value = float(np.corrcoef(a, b)[0, 1])
        if not np.isfinite(value):
            out[other] = WORST
            continue
        out[other] = min(max(Decimal(str(value)).quantize(_Q), Decimal(-1)), WORST)
    return out
