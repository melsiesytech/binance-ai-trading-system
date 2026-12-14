"""Stop blocks: each returns the stop price per candle (the 4.5% tradeable-stop rule is
applied by the caller through ``base.tradeable``)."""

from __future__ import annotations

import pandas as pd

from trading_system.strategies.blocks import ArgSpec, BlockDef


def atr_stop(f: pd.DataFrame, mult: float) -> pd.Series:
    return f["close"] - mult * f["atr14"]


def swing_low_stop(f: pd.DataFrame, lookback: float, atr_buffer: float) -> pd.Series:
    n = int(lookback)
    return f["low"].rolling(n, min_periods=n).min() - atr_buffer * f["atr14"]


def percent_stop(f: pd.DataFrame, pct: float) -> pd.Series:
    """``pct`` is in percent: 2.0 puts the stop 2% below the close."""
    return f["close"] * (1.0 - pct / 100.0)


BLOCK_LIST: tuple[BlockDef, ...] = (
    BlockDef(
        "atr_stop",
        "stop",
        {"mult": ArgSpec("float", 0.5, 6.0, 2.0)},
        frozenset({"close", "atr14"}),
        signal=atr_stop,
    ),
    BlockDef(
        "swing_low_stop",
        "stop",
        {"lookback": ArgSpec("int", 3, 100, 10), "atr_buffer": ArgSpec("float", 0.0, 3.0, 0.5)},
        frozenset({"low", "atr14"}),
        signal=swing_low_stop,
    ),
    BlockDef(
        "percent_stop",
        "stop",
        {"pct": ArgSpec("float", 0.5, 4.5, 2.0)},
        frozenset({"close"}),
        signal=percent_stop,
    ),
)
