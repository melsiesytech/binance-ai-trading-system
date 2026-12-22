"""Ranking calibration and strategy performance by regime, from closed research trades."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from trading_system.intelligence.evaluation.regime import DISCLAIMER

MIN_FOR_QUINTILES = 5


@dataclass(frozen=True)
class TradeOutcome:
    score: float
    r_multiple: float
    strategy_key: str
    regime: str
    version: str | None = None
    closed_at: datetime | None = None
    definition_id: uuid.UUID | None = None  # the strategy row the trade's decision used


def ranking_report(trades: Sequence[TradeOutcome]) -> dict[str, Any]:
    """Did a higher ranking score lead to a better result? Spearman correlation between
    score and realised R, and mean R per score quintile."""
    out: dict[str, Any] = {"disclaimer": DISCLAIMER, "trades": len(trades)}
    if len(trades) < 2:
        return out | {"spearman": None, "quintiles": []}
    df = pd.DataFrame({"score": [t.score for t in trades], "r": [t.r_multiple for t in trades]})
    rho = df["score"].rank().corr(df["r"].rank())
    out["spearman"] = None if pd.isna(rho) else float(rho)
    quintiles = []
    if df["score"].nunique() >= MIN_FOR_QUINTILES:
        df["q"] = pd.qcut(df["score"].rank(method="first"), MIN_FOR_QUINTILES, labels=False)
        for q, g in df.groupby("q"):
            quintiles.append(
                {
                    "quintile": int(q) + 1,
                    "trades": len(g),
                    "score_range": [float(g["score"].min()), float(g["score"].max())],
                    "mean_r": float(g["r"].mean()),
                }
            )
    return out | {"quintiles": quintiles}


def strategy_by_regime(trades: Sequence[TradeOutcome]) -> dict[str, Any]:
    """Expectancy in R per regime and strategy, and whether the best strategy differs by
    regime (if it never does, regime-based selection adds nothing)."""
    by_regime: dict[str, Any] = {}
    for regime in sorted({t.regime for t in trades}):
        rows = {}
        for key in sorted({t.strategy_key for t in trades if t.regime == regime}):
            rs = [t.r_multiple for t in trades if t.regime == regime and t.strategy_key == key]
            rows[key] = {
                "trades": len(rs),
                "expectancy_r": float(np.mean(rs)),
                "win_rate": float(np.mean([r > 0 for r in rs])),
            }
        best = max(rows, key=lambda k: rows[k]["expectancy_r"])
        by_regime[regime] = {"strategies": rows, "best": best}
    bests = {v["best"] for v in by_regime.values()}
    return {
        "disclaimer": DISCLAIMER,
        "by_regime": by_regime,
        "best_differs_by_regime": len(bests) > 1,
    }
