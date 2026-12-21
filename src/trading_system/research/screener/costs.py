"""The screener's cost model: taker fee per side, half the bid-ask spread and slippage.

A buy fills at ``price × (1 + half_spread + slippage)``, a sell at ``price × (1 − half_spread −
slippage)``; the fee is charged on both fills when R is computed. ``research_costs`` reads the
assumptions of ``config/intelligence/research.yaml`` (the same ones the Freqtrade research
backtests record); ``PARITY_COSTS`` (fee only) is what the parity job compares against
Freqtrade, which fills at the candle open without spread or slippage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from trading_system.integrations.freqtrade.pipeline import ResearchSettings

DEFAULT_FEE = 0.001
"""Binance Spot taker fee per side (0.1%), as in docs/STRATEGY_BASELINES.md."""


@dataclass(frozen=True)
class CostModel:
    fee_per_side: float
    half_spread: float
    slippage_per_side: float

    def __post_init__(self) -> None:
        for name in ("fee_per_side", "half_spread", "slippage_per_side"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0.0 <= value < 0.1):
                raise ValueError(f"cost {name}={value} must be finite and in [0, 0.1)")

    def buy(self, price: float) -> float:
        return price * (1.0 + self.half_spread + self.slippage_per_side)

    def sell(self, price: float) -> float:
        return price * (1.0 - self.half_spread - self.slippage_per_side)

    def stressed(self, fee_mult: float, slippage_mult: float) -> CostModel:
        """Fees and slippage scaled (robustness runs, e.g. 2× fees and 3× slippage)."""
        for name, mult in (("fee", fee_mult), ("slippage", slippage_mult)):
            if not (math.isfinite(mult) and mult >= 0.0):
                raise ValueError(f"{name} multiplier {mult} must be finite and >= 0")
        return CostModel(
            self.fee_per_side * fee_mult, self.half_spread, self.slippage_per_side * slippage_mult
        )


def research_costs(settings: ResearchSettings, fee: float = DEFAULT_FEE) -> CostModel:
    return CostModel(fee, settings.half_spread, settings.est_slippage)


PARITY_COSTS = CostModel(DEFAULT_FEE, 0.0, 0.0)
