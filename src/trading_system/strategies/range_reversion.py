"""Range mean-reversion (docs/STRATEGY_BASELINES.md §2): buy a close below the lower
Bollinger band with RSI oversold; exit at the middle band; stop below the swing low.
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
)


class RangeReversion:
    key = "range-reversion"
    regimes = frozenset({RegimeLabel.RANGE})

    def signals(self, features: pd.DataFrame, params: Params) -> pd.DataFrame:
        f = features
        close = f["close"]
        period = params["bb_period"]
        stop = run_signal("swing_low_stop", f, lookback=params["swing"], atr_buffer=0.5)
        below = run_signal("close_below_lower_band", f, period=period, std=params["bb_std"])
        oversold = run_signal("rsi_below", f, level=params["rsi_oversold"])
        mid = run_columns("middle_band", f, stop, period=period, std=params["bb_std"])["mid"]
        entry = below & oversold & tradeable(close, stop)
        return pd.DataFrame(
            {
                "entry": entry.fillna(False).astype(bool),
                "stop": stop,
                "target": np.nan,
                "mid": mid,
            }
        )

    def exit_reason(self, trade: TradeView, row: Row, params: Params) -> str | None:
        return first_exit(
            ExitContext.from_trade(trade, row),
            (("middle_band", {}), ("time_stop", {"hours": params["max_hours"]})),
        )

    def trailing_stop(self, trade: TradeView, row: Row, params: Params) -> float | None:
        return None
