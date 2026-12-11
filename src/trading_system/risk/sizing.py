"""Position sizing (RISK_MANAGEMENT_SPECIFICATION.md, "Position size").

notional = min(risk budget ÷ (stop distance + round-trip fee), per-asset cap,
exposure headroom, available cash). The amount is floored to the pair's amount
step; the engine never rounds up to reach the exchange minimum.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import Literal

from trading_system.config.risk import RiskConfig
from trading_system.domain.market import TradingPair

Binding = Literal["risk_budget", "per_asset_cap", "exposure_headroom", "available_cash"]
_ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class SizingResult:
    notional: Decimal
    """Capped notional before the amount is floored to the step (never negative)."""
    amount: Decimal
    """Base-asset amount, a whole multiple of the pair's amount step."""
    binding: Binding
    below_min_notional: bool
    """True when ``amount × entry_price`` is below the pair's minimum notional."""


def size_position(
    equity: Decimal,
    available_cash: Decimal,
    open_notional: Decimal,
    entry_price: Decimal,
    stop_price: Decimal,
    pair: TradingPair,
    config: RiskConfig,
) -> SizingResult:
    if equity <= 0:
        raise ValueError("equity must be positive")
    if entry_price <= 0 or stop_price <= 0 or stop_price >= entry_price:
        raise ValueError("a long entry needs 0 < stop_price < entry_price")

    stop_distance = (entry_price - stop_price) / entry_price
    caps: dict[Binding, Decimal] = {
        "risk_budget": equity * config.risk_per_trade / (stop_distance + config.round_trip_fee),
        "per_asset_cap": equity * config.max_allocation_per_asset,
        "exposure_headroom": equity * config.max_total_exposure - open_notional,
        "available_cash": available_cash,
    }
    binding = min(caps, key=lambda k: caps[k])  # first wins on ties, in spec order
    notional = max(caps[binding], _ZERO)
    steps = (notional / entry_price / pair.amount_step).to_integral_value(rounding=ROUND_FLOOR)
    amount = steps * pair.amount_step
    return SizingResult(
        notional=notional,
        amount=amount,
        binding=binding,
        below_min_notional=amount * entry_price < pair.min_notional,
    )
