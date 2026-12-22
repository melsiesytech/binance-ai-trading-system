"""Exit blocks. ``columns(f, stop, **args)`` adds signal columns a ``hit`` reads from
``ctx.row``; ``hit(ctx, **args)`` is True when the exit fires; ``trail`` returns a
trailing stop. ``hit``/``trail`` use the same expressions for scalars and numpy arrays."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from trading_system.features import indicators as ind
from trading_system.strategies.blocks import ArgSpec, BlockDef, ExitContext


def _r_target_columns(f: pd.DataFrame, stop: pd.Series, r: float) -> dict[str, pd.Series]:
    return {"target": f["close"] + r * (f["close"] - stop)}


def _r_target_hit(ctx: ExitContext, **_: Any) -> Any:
    if ctx.target is None:
        return False
    return ctx.close >= ctx.target


def _h4_trend_break_hit(ctx: ExitContext, **_: Any) -> Any:
    return ctx.row["h4_close"] < ctx.row["h4_ema50"]


def _middle_band_columns(
    f: pd.DataFrame, stop: pd.Series, period: float, std: float
) -> dict[str, pd.Series]:
    mid, _upper, _lower = ind.bollinger(f["close"], int(period), std)
    return {"mid": mid}


def _middle_band_hit(ctx: ExitContext, **_: Any) -> Any:
    return ctx.close >= ctx.row["mid"]


def _donchian_exit_columns(
    f: pd.DataFrame, stop: pd.Series, lookback: float
) -> dict[str, pd.Series]:
    return {"donchian_exit_low": ind.donchian_low(f["low"], int(lookback))}


def _donchian_exit_hit(ctx: ExitContext, **_: Any) -> Any:
    return ctx.close < ctx.row["donchian_exit_low"]


def _atr_trail(ctx: ExitContext, mult: float) -> Any:
    """Highest close since entry − ``mult`` × ATR; never below the current stop. When the
    ATR or ``highest_close`` is NaN the candidate is NaN and ``np.fmax`` keeps the current
    stop (it returns the non-NaN operand), so a missing value never moves or drops the stop."""
    return np.fmax(ctx.stop, ctx.highest_close - mult * ctx.row["atr14"])


def _time_stop_hit(ctx: ExitContext, hours: float) -> Any:
    return ctx.hours_open >= hours


def _rsi_cross_down_columns(
    f: pd.DataFrame, stop: pd.Series, level: float, period: float = 14
) -> dict[str, pd.Series]:
    rsi = ind.rsi(f["close"], int(period))
    return {"opposite_signal": (rsi.shift(1) >= level) & (rsi < level)}


def _opposite_signal_hit(ctx: ExitContext, **_: Any) -> Any:
    return ctx.row["opposite_signal"]


BLOCK_LIST: tuple[BlockDef, ...] = (
    BlockDef(
        "r_target",
        "exit",
        {"r": ArgSpec("float", 0.5, 10.0, 2.0)},
        frozenset({"close"}),
        columns=_r_target_columns,
        hit=_r_target_hit,
        reason="target",
    ),
    BlockDef(
        "h4_trend_break",
        "exit",
        {},
        frozenset({"h4_close", "h4_ema50"}),
        hit=_h4_trend_break_hit,
        reason="trend_break",
    ),
    BlockDef(
        "middle_band",
        "exit",
        {"period": ArgSpec("int", 5, 100, 20), "std": ArgSpec("float", 0.5, 4.0, 2.0)},
        frozenset({"close"}),
        columns=_middle_band_columns,
        hit=_middle_band_hit,
        reason="middle_band",
    ),
    BlockDef(
        "donchian_exit",
        "exit",
        {"lookback": ArgSpec("int", 3, 100, 10)},
        frozenset({"low"}),
        columns=_donchian_exit_columns,
        hit=_donchian_exit_hit,
        reason="donchian_exit",
    ),
    BlockDef(
        "atr_trail",
        "exit",
        {"mult": ArgSpec("float", 0.5, 6.0, 2.5)},
        frozenset({"atr14"}),
        trail=_atr_trail,
    ),
    BlockDef(
        "time_stop",
        "exit",
        {"hours": ArgSpec("float", 1, 720, 72)},
        frozenset(),
        hit=_time_stop_hit,
        reason="time_stop",
    ),
    BlockDef(
        "rsi_cross_down",
        "exit",
        {"level": ArgSpec("float", 5, 95, 70), "period": ArgSpec("int", 2, 200, 14)},
        frozenset({"close"}),
        columns=_rsi_cross_down_columns,
        hit=_opposite_signal_hit,
        reason="opposite_signal",
    ),
)
