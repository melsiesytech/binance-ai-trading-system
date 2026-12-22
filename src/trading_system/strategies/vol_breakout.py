"""Volatility breakout (docs/STRATEGY_BASELINES.md §3): buy a close above the previous
``donchian`` highs on high volume; ATR trailing stop; exit below the ``exit_donchian`` low.
Built from the shared blocks (``strategies/blocks``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_system.domain.enums import RegimeLabel
from trading_system.strategies.base import Params, Row, TradeView, tradeable
from trading_system.strategies.blocks import (
    ExitContext,
    first_exit,
    run_columns,
    run_signal,
    run_trail,
)


class VolBreakout:
    key = "vol-breakout"
    regimes = frozenset({RegimeLabel.BREAKOUT, RegimeLabel.TREND_UP})

    def signals(self, features: pd.DataFrame, params: Params) -> pd.DataFrame:
        f = features
        close = f["close"]
        broke = run_signal("donchian_breakout", f, lookback=params["donchian"])
        volume_ok = run_signal("volume_above_sma", f, mult=params["vol_mult"])
        stop = run_signal("atr_stop", f, mult=params["atr_mult"])
        exit_low = run_columns("donchian_exit", f, stop, lookback=params["exit_donchian"])
        entry = broke & volume_ok & tradeable(close, stop)
        return pd.DataFrame(
            {
                "entry": entry.fillna(False).astype(bool),
                "stop": stop,
                "target": np.nan,
                "donchian_exit_low": exit_low["donchian_exit_low"],
            }
        )

    def exit_reason(self, trade: TradeView, row: Row, params: Params) -> str | None:
        return first_exit(
            ExitContext.from_trade(trade, row),
            (("donchian_exit", {}), ("time_stop", {"hours": params["max_hours"]})),
        )

    def trailing_stop(self, trade: TradeView, row: Row, params: Params) -> float | None:
        """Highest close since entry − ``trail_mult`` × ATR; never below the current stop."""
        ctx = ExitContext.from_trade(trade, row)
        return float(run_trail("atr_trail", ctx, mult=params["trail_mult"]))
