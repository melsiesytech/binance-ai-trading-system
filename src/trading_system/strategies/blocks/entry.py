"""Entry triggers, confirmations and filters: each returns a boolean Series on closed
candles (NaN comparisons are False)."""

from __future__ import annotations

import pandas as pd

from trading_system.features import indicators as ind
from trading_system.strategies.blocks import ArgSpec, BlockDef

_PERIOD = ArgSpec("int", 2, 200, 14)


def rsi_cross_up(f: pd.DataFrame, level: float, period: float = 14) -> pd.Series:
    rsi = ind.rsi(f["close"], int(period))
    return (rsi.shift(1) < level) & (rsi >= level)


def close_below_lower_band(f: pd.DataFrame, period: float, std: float) -> pd.Series:
    _mid, _upper, lower = ind.bollinger(f["close"], int(period), std)
    return f["close"] < lower


def donchian_breakout(f: pd.DataFrame, lookback: float) -> pd.Series:
    return f["close"] > ind.donchian_high(f["high"], int(lookback))


def rsi_below(f: pd.DataFrame, level: float, period: float = 14) -> pd.Series:
    return ind.rsi(f["close"], int(period)) < level


def volume_above_sma(f: pd.DataFrame, mult: float, period: float = 20) -> pd.Series:
    return f["volume"] > mult * ind.sma(f["volume"], int(period))


def h4_uptrend(f: pd.DataFrame) -> pd.Series:
    return (f["h4_ema50"] > f["h4_ema200"]) & (f["h4_close"] > f["h4_ema50"])


def atr_pct_rank_between(f: pd.DataFrame, lo: float, hi: float) -> pd.Series:
    rank = f["atr_pct_rank"]
    return (rank >= lo) & (rank <= hi)


def min_quote_volume_24h(f: pd.DataFrame, usdt: float) -> pd.Series:
    return f["quote_vol_24h"] >= usdt


BLOCK_LIST: tuple[BlockDef, ...] = (
    BlockDef(
        "rsi_cross_up",
        "trigger",
        {"level": ArgSpec("float", 5, 95, 40), "period": _PERIOD},
        frozenset({"close"}),
        signal=rsi_cross_up,
    ),
    BlockDef(
        "close_below_lower_band",
        "trigger",
        {"period": ArgSpec("int", 5, 100, 20), "std": ArgSpec("float", 0.5, 4.0, 2.0)},
        frozenset({"close"}),
        signal=close_below_lower_band,
    ),
    BlockDef(
        "donchian_breakout",
        "trigger",
        {"lookback": ArgSpec("int", 5, 200, 20)},
        frozenset({"close", "high"}),
        signal=donchian_breakout,
    ),
    BlockDef(
        "rsi_below",
        "confirmation",
        {"level": ArgSpec("float", 5, 95, 30), "period": _PERIOD},
        frozenset({"close"}),
        signal=rsi_below,
    ),
    BlockDef(
        "volume_above_sma",
        "confirmation",
        {"mult": ArgSpec("float", 0.5, 10.0, 1.5), "period": ArgSpec("int", 2, 200, 20)},
        frozenset({"volume"}),
        signal=volume_above_sma,
    ),
    BlockDef(
        "h4_uptrend",
        "filter",
        {},
        frozenset({"h4_ema50", "h4_ema200", "h4_close"}),
        signal=h4_uptrend,
    ),
    BlockDef(
        "atr_pct_rank_between",
        "filter",
        {"lo": ArgSpec("float", 0.0, 1.0, 0.0), "hi": ArgSpec("float", 0.0, 1.0, 1.0)},
        frozenset({"atr_pct_rank"}),
        signal=atr_pct_rank_between,
    ),
    BlockDef(
        "min_quote_volume_24h",
        "filter",
        {"usdt": ArgSpec("float", 1e4, 1e9, 1e6)},
        frozenset({"quote_vol_24h"}),
        signal=min_quote_volume_24h,
    ),
)
