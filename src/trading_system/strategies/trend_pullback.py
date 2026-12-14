"""Trend pullback (docs/STRATEGY_BASELINES.md §1): in a 4h uptrend, buy when the 1h RSI
turns back up through ``rsi_dip``; stop ``atr_mult`` × ATR below; target ``target_r`` R.
Built from the shared blocks (``strategies/blocks``)."""

from __future__ import annotations

import pandas as pd

from trading_system.domain.enums import RegimeLabel
from trading_system.strategies.base import Params, Row, TradeView, tradeable
from trading_system.strategies.blocks import (
    ExitContext,
    first_exit,
    run_columns,
    run_signal,
)


class TrendPullback:
    key = "trend-pullback"
    regimes = frozenset({RegimeLabel.TREND_UP})

    def signals(self, features: pd.DataFrame, params: Params) -> pd.DataFrame:
        f = features
        close = f["close"]
        context = run_signal("h4_uptrend", f)
        turn = run_signal("rsi_cross_up", f, level=params["rsi_dip"])
        stop = run_signal("atr_stop", f, mult=params["atr_mult"])
        target = run_columns("r_target", f, stop, r=params["target_r"])["target"]
        entry = context & turn & tradeable(close, stop)
        return pd.DataFrame(
            {"entry": entry.fillna(False).astype(bool), "stop": stop, "target": target}
        )

    def exit_reason(self, trade: TradeView, row: Row, params: Params) -> str | None:
        return first_exit(
            ExitContext.from_trade(trade, row),
            (
                ("r_target", {}),
                ("h4_trend_break", {}),
                ("time_stop", {"hours": params["max_hours"]}),
            ),
        )

    def trailing_stop(self, trade: TradeView, row: Row, params: Params) -> float | None:
        return None
