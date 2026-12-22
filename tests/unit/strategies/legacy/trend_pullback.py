"""Trend pullback (docs/STRATEGY_BASELINES.md §1): in a 4h uptrend, buy when the 1h RSI
turns back up through ``rsi_dip``; stop ``atr_mult`` × ATR below; target ``target_r`` R."""

from __future__ import annotations

import pandas as pd

from trading_system.domain.enums import RegimeLabel
from trading_system.features import indicators as ind
from trading_system.strategies.base import Params, Row, TradeView, time_stop, tradeable


class LegacyTrendPullback:
    key = "trend-pullback"
    regimes = frozenset({RegimeLabel.TREND_UP})

    def signals(self, features: pd.DataFrame, params: Params) -> pd.DataFrame:
        f = features
        close = f["close"]
        context = (f["h4_ema50"] > f["h4_ema200"]) & (f["h4_close"] > f["h4_ema50"])
        rsi = ind.rsi(close, 14)
        turn = (rsi.shift(1) < params["rsi_dip"]) & (rsi >= params["rsi_dip"])
        stop = close - params["atr_mult"] * f["atr14"]
        target = close + params["target_r"] * (close - stop)
        entry = context & turn & tradeable(close, stop)
        return pd.DataFrame(
            {"entry": entry.fillna(False).astype(bool), "stop": stop, "target": target}
        )

    def exit_reason(self, trade: TradeView, row: Row, params: Params) -> str | None:
        if trade.target is not None and row["close"] >= trade.target:
            return "target"
        if row["h4_close"] < row["h4_ema50"]:
            return "trend_break"
        if time_stop(trade, params):
            return "time_stop"
        return None

    def trailing_stop(self, trade: TradeView, row: Row, params: Params) -> float | None:
        return None
