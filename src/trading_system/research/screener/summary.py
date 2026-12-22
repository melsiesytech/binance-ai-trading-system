"""Screener trade summaries: expectancy in R, its weekly block-bootstrap lower bound
(``evidence.stats``, the gate's statistic) and the per-pair, per-regime
and per-cell (trend and volatility) breakdowns."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from trading_system.evidence.stats import Insufficient, TradeR, expectancy_lower_bound
from trading_system.research.screener.engine import SimTrade


def trades_r(trades: Sequence[SimTrade]) -> list[TradeR]:
    """Each trade in R, closed at its exit time."""
    return [TradeR(pair=t.pair, closed=t.exit_at, r=t.r) for t in trades]


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _groups(trades: Sequence[SimTrade], key: Callable[[SimTrade], str]) -> dict[str, Any]:
    by: dict[str, list[float]] = {}
    for t in trades:
        by.setdefault(key(t), []).append(t.r)
    return {k: {"trades": len(v), "expectancy_r": _mean(v)} for k, v in sorted(by.items())}


def summarise(
    trades: Sequence[SimTrade], *, confidence: float = 0.95, n_boot: int = 2000
) -> dict[str, Any]:
    """``trades``, ``expectancy_r`` (None without trades), ``lower_bound_r`` (None when the
    trades span fewer than two weeks), ``per_pair``, ``by_regime``
    and ``by_cell`` (keys ``<trend>/<volatility>``)."""
    try:
        bound: float | None = expectancy_lower_bound(trades_r(trades), confidence, n_boot=n_boot)
    except Insufficient:
        bound = None
    return {
        "trades": len(trades),
        "expectancy_r": _mean([t.r for t in trades]),
        "lower_bound_r": bound,
        "per_pair": _groups(trades, lambda t: t.pair),
        "by_regime": _groups(trades, lambda t: t.regime),
        "by_cell": _groups(trades, lambda t: f"{t.regime}/{t.volatility}"),
    }
