"""Evaluation of the intelligence layer: reports only, never a setting change."""

from trading_system.intelligence.evaluation.regime import (
    DISCLAIMER,
    forward,
    regime_report,
    separation,
)
from trading_system.intelligence.evaluation.trades import (
    TradeOutcome,
    ranking_report,
    strategy_by_regime,
)
from trading_system.intelligence.evaluation.walkforward import (
    RegimeModel,
    RuleBaseline,
    fold_ranges,
    walk_forward,
)

__all__ = [
    "DISCLAIMER",
    "RegimeModel",
    "RuleBaseline",
    "TradeOutcome",
    "fold_ranges",
    "forward",
    "ranking_report",
    "regime_report",
    "separation",
    "strategy_by_regime",
    "walk_forward",
]
