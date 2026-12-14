"""Volatility breakout (docs/STRATEGY_BASELINES.md §3): buy a close above the previous
``donchian`` highs on high volume; ATR trailing stop; exit below the ``exit_donchian`` low."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_system.domain.enums import RegimeLabel
from trading_system.features import indicators as ind
from trading_system.strategies.base import Params, Row, TradeView, time_stop, tradeable


class LegacyVolBreakout:
    key = "vol-breakout"
    regimes = frozenset({RegimeLabel.BREAKOUT, RegimeLabel.TREND_UP})

    def signals(self, features: pd.DataFrame, params: Params) -> pd.DataFrame:
        f = features
        close = f["close"]
        high = ind.donchian_high(f["high"], int(params["donchian"]))
        volume_ok = f["volume"] > params["vol_mult"] * ind.sma(f["volume"], 20)
        stop = close - params["atr_mult"] * f["atr14"]
        entry = (close > high) & volume_ok & tradeable(close, stop)
        return pd.DataFrame(
            {
                "entry": entry.fillna(False).astype(bool),
                "stop": stop,
                "target": np.nan,
                "donchian_exit_low": ind.donchian_low(f["low"], int(params["exit_donchian"])),
            }
        )

    def exit_reason(self, trade: TradeView, row: Row, params: Params) -> str | None:
        if row["close"] < row["donchian_exit_low"]:
            return "donchian_exit"
        if time_stop(trade, params):
            return "time_stop"
        return None

    def trailing_stop(self, trade: TradeView, row: Row, params: Params) -> float | None:
        """Highest close since entry − ``trail_mult`` × ATR; never below the current stop."""
        return max(trade.stop, trade.highest_close - params["trail_mult"] * float(row["atr14"]))
