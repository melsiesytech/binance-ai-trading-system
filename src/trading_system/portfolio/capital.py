"""Capital-use report (PORTFOLIO_MANAGEMENT_SPECIFICATION.md, D-12). It measures how much
of the wallet the limits let the system use, and recommends; it never changes a limit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from trading_system.config.risk import RiskConfig
from trading_system.domain.portfolio import PortfolioSnapshot

SIZING_CHECKS = (
    "PER_ASSET_CAP",
    "TOTAL_EXPOSURE",
    "MIN_NOTIONAL",
    "AVAILABLE_BALANCE",
    "PRECISION",
)


def capital_report(
    snapshots: Sequence[PortfolioSnapshot], rejected: Mapping[str, int], config: RiskConfig
) -> dict[str, Any]:
    shares = [float(s.positions_value / s.equity) for s in snapshots if s.equity > 0]
    deployable = min(
        float(config.max_allocation_per_asset) * config.max_concurrent_positions,
        float(config.max_total_exposure),
    )
    avg = sum(shares) / len(shares) if shares else None
    recs = [
        f"With {config.max_concurrent_positions} open position(s) and a "
        f"{float(config.max_allocation_per_asset):.0%} per-asset cap, at most "
        f"{deployable:.0%} of equity can ever be deployed; the rest is idle by design. "
        "Changing this is an owner decision (D-12)."
    ]
    sizing = {k: v for k, v in rejected.items() if k in SIZING_CHECKS and v}
    if sizing:
        recs.append(
            f"Proposals rejected by sizing limits: {sizing}. Review with the owner whether "
            "the limits or the strategies' stop distances should change (D-12)."
        )
    return {
        "snapshots": len(shares),
        "average_deployed_share": avg,
        "average_idle_share": None if avg is None else 1 - avg,
        "max_deployable_share": deployable,
        "sizing_rejections": sizing,
        "recommendations": recs,
    }
