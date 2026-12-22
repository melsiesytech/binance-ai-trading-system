"""Regime cells (trend x volatility) and the test of whether they differ (spec 6.6).

A cell keeps its own expectancy only if its mean R differs from the mean R of all the other
cells at the required confidence, Holm-corrected across the strategy's tested cells. Every
other cell is merged into one pooled group.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

import numpy as np

from trading_system.domain.enums import VOLATILITY_LABELS, RegimeLabel
from trading_system.evidence.stats import (
    Insufficient,
    TradeR,
    expectancy_lower_bound,
    week_key,
)

POOLED = "pooled"
_MAX_SKIPPED = 0.05  # more resamples than this with an empty side: no p-value
_DECIMALS = 12  # differences of means this small are floating-point noise, not a difference


@dataclass(frozen=True)
class CellParams:
    confidence: Decimal
    min_cell_trades: int


@dataclass(frozen=True)
class CellTrade:
    pair: str
    closed: datetime
    r: float
    trend: RegimeLabel
    volatility: RegimeLabel


@dataclass(frozen=True)
class Cell:
    trend: RegimeLabel
    volatility: RegimeLabel
    trades: int
    mean_r: float
    p_raw: float | None
    p_holm: float | None
    significant: bool
    group: str
    lower_bound_r: float | None


@dataclass(frozen=True)
class CellMap:
    cells: tuple[Cell, ...]
    alpha: float
    tested: int

    def to_json(self) -> list[dict[str, Any]]:
        return [
            asdict(c) | {"trend": c.trend.value, "volatility": c.volatility.value}
            for c in self.cells
        ]


def _cell_trade(row: Mapping[str, Any]) -> CellTrade:
    missing = [k for k in ("pair", "closed", "r", "regime", "volatility") if k not in row]
    if missing:
        raise ValueError(f"trade row without {', '.join(missing)}")
    closed = datetime.fromisoformat(str(row["closed"]))
    if closed.utcoffset() is None:
        raise ValueError(f"trade close time without a timezone: {row['closed']}")
    r = float(row["r"])
    if not math.isfinite(r):
        raise ValueError(f"non-finite R: {row['r']}")
    trend, volatility = RegimeLabel(row["regime"]), RegimeLabel(row["volatility"])
    if trend in VOLATILITY_LABELS:
        raise ValueError(f"{trend.value} is a volatility label, not a trend label")
    if volatility not in VOLATILITY_LABELS | {RegimeLabel.UNCERTAIN}:
        raise ValueError(f"{volatility.value} is not a volatility label")
    return CellTrade(str(row["pair"]), closed, r, trend, volatility)


def cell_trades(rows: Sequence[Mapping[str, Any]]) -> list[CellTrade]:
    """``[{pair, closed (ISO 8601), r, regime, volatility}]`` as written by ``validate``."""
    return [_cell_trade(row) for row in rows]


def _name(trade: CellTrade) -> str:
    return f"{trade.trend.value}/{trade.volatility.value}"


def _as_r(trade: CellTrade) -> TradeR:
    return TradeR(trade.pair, trade.closed, trade.r)


def difference_p_value(
    cell: Sequence[TradeR],
    rest: Sequence[TradeR],
    *,
    n_boot: int,
    seed: int | Sequence[int],
) -> float | None:
    """Two-sided bootstrap p-value of ``mean(cell) - mean(rest) == 0``.

    Whole weeks of both sides together are resampled, as in `expectancy_lower_bound`.
    None when either side spans fewer than two weeks, or when more than 5% of the
    resamples leave a side empty.
    """
    sides = (cell, rest)
    keys = [[week_key(t.closed) for t in side] for side in sides]
    if any(len(set(k)) < 2 for k in keys):
        return None
    index = {week: i for i, week in enumerate(dict.fromkeys(keys[0] + keys[1]))}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(index), size=(n_boot, len(index)))
    totals = []
    for side, side_keys in zip(sides, keys, strict=True):
        sums, counts = np.zeros(len(index)), np.zeros(len(index))
        for trade, week in zip(side, side_keys, strict=True):
            sums[index[week]] += trade.r
            counts[index[week]] += 1
        totals.append((sums[picks].sum(axis=1), counts[picks].sum(axis=1)))
    (cell_sum, cell_n), (rest_sum, rest_n) = totals
    both = (cell_n > 0) & (rest_n > 0)
    if 1.0 - both.mean() > _MAX_SKIPPED:
        return None
    d = np.round(cell_sum[both] / cell_n[both] - rest_sum[both] / rest_n[both], _DECIMALS)
    return float(min(1.0, 2.0 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(p: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values: monotone in the raw ones and capped at 1."""
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, key in enumerate(sorted(p, key=lambda k: (p[k], k))):
        running = max(running, min(1.0, (len(p) - i) * p[key]))
        adjusted[key] = running
    return adjusted


def regime_cells(
    trades: Sequence[CellTrade],
    params: CellParams,
    *,
    bound_confidence: Decimal,
    n_boot: int,
    seed: int,
) -> CellMap:
    """One `Cell` per (trend, volatility) pair present, sorted by label value.

    Each cell's `lower_bound_r` is the expectancy lower bound of its group (its own trades
    if significant, else the pooled ones), None when the group spans under two weeks.
    """
    keys = sorted({(t.trend, t.volatility) for t in trades}, key=lambda k: (k[0].value, k[1].value))
    names = [f"{trend.value}/{volatility.value}" for trend, volatility in keys]
    # Every split keeps the input order: the bootstrap depends on it, and the pooled bound
    # of all trades must equal the gate's.
    members = {name: [_as_r(t) for t in trades if _name(t) == name] for name in names}

    p_raw: dict[str, float] = {}
    for i, name in enumerate(names):
        cell = members[name]
        rest = [_as_r(t) for t in trades if _name(t) != name]
        if min(len(cell), len(rest)) < params.min_cell_trades:
            continue
        p = difference_p_value(cell, rest, n_boot=n_boot, seed=[seed, i])
        if p is not None:
            p_raw[name] = p

    alpha = float(1 - params.confidence)
    p_holm = holm(p_raw)
    significant = {name for name, p in p_holm.items() if p <= alpha}
    pooled = [_as_r(t) for t in trades if _name(t) not in significant]

    def bound(group: Sequence[TradeR]) -> float | None:
        try:
            return expectancy_lower_bound(group, float(bound_confidence), n_boot=n_boot, seed=seed)
        except Insufficient:
            return None

    pooled_bound = bound(pooled)
    cells = tuple(
        Cell(
            trend=trend,
            volatility=volatility,
            trades=len(members[name]),
            mean_r=float(np.mean([t.r for t in members[name]])),
            p_raw=p_raw.get(name),
            p_holm=p_holm.get(name),
            significant=name in significant,
            group=name if name in significant else POOLED,
            lower_bound_r=bound(members[name]) if name in significant else pooled_bound,
        )
        for (trend, volatility), name in zip(keys, names, strict=True)
    )
    return CellMap(cells=cells, alpha=alpha, tested=len(p_raw))
