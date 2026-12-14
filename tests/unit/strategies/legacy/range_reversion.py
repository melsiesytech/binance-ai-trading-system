"""Range mean-reversion (docs/STRATEGY_BASELINES.md §2): buy a close below the lower
Bollinger band with RSI oversold; exit at the middle band; stop below the swing low."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_system.domain.enums import RegimeLabel
from trading_system.features import indicators as ind
from trading_system.strategies.base import Params, Row, TradeView, time_stop, tradeable


class LegacyRangeReversion:
    key = "range-reversion"
    regimes = frozenset({RegimeLabel.RANGE})

    def signals(self, features: pd.DataFrame, params: Params) -> pd.DataFrame:
        f = features
        close = f["close"]
        period, swing = int(params["bb_period"]), int(params["swing"])
        mid, _upper, lower = ind.bollinger(close, period, params["bb_std"])
        rsi = ind.rsi(close, 14)
        stop = f["low"].rolling(swing, min_periods=swing).min() - 0.5 * f["atr14"]
        entry = (close < lower) & (rsi < params["rsi_oversold"]) & tradeable(close, stop)
        return pd.DataFrame(
            {
                "entry": entry.fillna(False).astype(bool),
                "stop": stop,
                "target": np.nan,
                "mid": mid,
            }
        )

    def exit_reason(self, trade: TradeView, row: Row, params: Params) -> str | None:
        if row["close"] >= row["mid"]:
            return "middle_band"
        if time_stop(trade, params):
            return "time_stop"
        return None

    def trailing_stop(self, trade: TradeView, row: Row, params: Params) -> float | None:
        return None
