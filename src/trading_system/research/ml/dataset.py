"""Labelled trades: the screener's standalone trades of one strategy, each with the model
inputs of its signal candle. The label is the trade's R at the costs given (the gate's
stressed costs in ``research models train``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from trading_system.intelligence.fundamentals import FundamentalsView
from trading_system.models.inputs import MODEL_FEATURES, model_inputs
from trading_system.research.screener.costs import CostModel
from trading_system.research.screener.data import PairBase
from trading_system.research.screener.engine import standalone, to_ns
from trading_system.research.universe.select import pair_name
from trading_system.strategies.base import StrategySpec


@dataclass(frozen=True)
class LabelledTrade:
    """``inputs``: ``MODEL_FEATURES`` at the signal candle, or None when any is missing."""

    pair: str
    signal_at: datetime
    exit_at: datetime
    r: float
    inputs: tuple[float, ...] | None


def labelled_trades(
    bases: Mapping[str, PairBase],
    strategy: StrategySpec,
    params: Mapping[str, float],
    costs: CostModel,
    start: datetime,
    end: datetime,
    fundamentals: FundamentalsView | None,
) -> list[LabelledTrade]:
    """The standalone trades with a signal in ``[start, end)``, in the screener's order.
    A trade still open at ``end`` (``end_of_range``) is not a finished trade and is dropped."""
    trades = standalone(bases, strategy, params, costs, start, end, costs.half_spread, fundamentals)
    frames = {(s if "/" in s else pair_name(s)): b.frame for s, b in bases.items()}
    dates: dict[str, np.ndarray] = {}
    out: list[LabelledTrade] = []
    for trade in trades:
        if trade.exit_reason == "end_of_range":
            continue
        frame = frames[trade.pair]
        if trade.pair not in dates:
            dates[trade.pair] = np.asarray(pd.DatetimeIndex(frame["date"]).as_unit("ns").asi8)
        at = to_ns(trade.signal_at)
        row = int(np.searchsorted(dates[trade.pair], at))
        if row >= len(frame) or dates[trade.pair][row] != at:
            raise ValueError(f"{trade.pair}: no candle at the signal {trade.signal_at}")
        inputs = model_inputs(frame.iloc[row], MODEL_FEATURES)
        out.append(
            LabelledTrade(
                pair=trade.pair,
                signal_at=trade.signal_at,
                exit_at=trade.exit_at,
                r=float(trade.r),
                inputs=None if inputs is None else tuple(inputs),
            )
        )
    return out
