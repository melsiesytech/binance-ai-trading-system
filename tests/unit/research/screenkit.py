"""Hand-built 1h frames and scripted strategies for the screener engine tests.

``frame(rows)`` turns ``(open, high, low, close)`` tuples into an analysed-looking frame (the
columns the engine and the exit blocks read), so every fill can be checked by hand. ``Scripted``
is a ``GrammarStrategy`` (the engine's vectorised exit path) whose entries are given by row;
``ScalarScripted`` wraps it as a plain ``StrategySpec`` (the per-candle scalar path, the code
the Conductor runs).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from trading_system.domain.enums import RegimeLabel
from trading_system.research.data.store import ResearchStore
from trading_system.research.screener.costs import CostModel
from trading_system.research.screener.data import PairBase
from trading_system.research.universe.select import (
    UNIVERSE_CODE_VERSION,
    UniverseSelection,
    _sha256,
    save_selection,
)
from trading_system.strategies.base import Params, Row, TradeView
from trading_system.strategies.grammar.compile import GrammarStrategy
from trading_system.strategies.grammar.model import GrammarSpec, library

START = datetime(2025, 1, 6, tzinfo=UTC)  # a Monday
H = timedelta(hours=1)
COSTS = CostModel(fee_per_side=0.001, half_spread=0.0002, slippage_per_side=0.0005)
REF_HALF_SPREAD = 0.0002

Candle = tuple[float, float, float, float]


def frame(
    rows: Sequence[Candle],
    *,
    hours: Sequence[int] | None = None,
    start: datetime = START,
    regime: str | Sequence[str] = "TREND_UP",
    atr: float = 1.0,
    volatility: str | Sequence[str] = "LOW_VOLATILITY",
) -> pd.DataFrame:
    """``rows`` of (open, high, low, close); ``hours`` gives each row's offset from ``start``
    (default 0, 1, 2, ...), so a gap is a missing hour."""
    offsets = list(range(len(rows))) if hours is None else list(hours)
    assert len(offsets) == len(rows)
    o, h, lo, c = (np.array([r[k] for r in rows], dtype=float) for k in range(4))
    labels = [regime] * len(rows) if isinstance(regime, str) else list(regime)
    vols = [volatility] * len(rows) if isinstance(volatility, str) else list(volatility)
    return pd.DataFrame(
        {
            "date": pd.DatetimeIndex([start + k * H for k in offsets]).as_unit("ns"),
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "volume": np.full(len(rows), 1000.0),
            "atr14": np.full(len(rows), atr),
            "regime_label": labels,
            "vol_label": vols,
            "regime_confidence": np.full(len(rows), 1.0),
            "quote_vol_24h": np.full(len(rows), 1e9),
        }
    )


def base(
    rows: Sequence[Candle],
    *,
    symbol: str = "ETH/USDT",
    eligible: Sequence[bool] | None = None,
    **kw: Any,
) -> PairBase:
    f = frame(rows, **kw)
    ok = np.ones(len(f), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    return PairBase(symbol=symbol, frame=f, eligible=ok)


def flat(n: int, price: float = 100.0) -> list[Candle]:
    return [(price, price + 0.5, price - 0.5, price)] * n


def doc(exits: Sequence[Mapping[str, Any]] | None = None, max_hours: float = 72) -> GrammarSpec:
    """The library vol-breakout spec with other exits; ``max_hours`` feeds ``time_stop``."""
    data = library()["vol-breakout"].model_dump(mode="json")
    data["exits"] = list(
        exits
        if exits is not None
        else [
            {"block": "r_target", "args": {"r": 2.0}},
            {"block": "time_stop", "args": {"hours": "$max_hours"}},
        ]
    )
    data["params"]["max_hours"] = {"default": max_hours, "min": 1, "max": 720}
    return GrammarSpec.model_validate(data)


class Scripted(GrammarStrategy):
    """Entries at the given row positions with their (stop, target); exits from ``doc``."""

    def __init__(
        self, spec: GrammarSpec, entries: Mapping[int, tuple[float, float | None]]
    ) -> None:
        super().__init__(spec)
        self.entries = dict(entries)

    def signals(self, features: pd.DataFrame, params: Params) -> pd.DataFrame:
        n = len(features)
        entry = np.zeros(n, dtype=bool)
        stop = np.full(n, np.nan)
        target = np.full(n, np.nan)
        for i, (s, t) in self.entries.items():
            entry[i] = True
            stop[i] = s
            target[i] = np.nan if t is None else t
        return pd.DataFrame({"entry": entry, "stop": stop, "target": target}, index=features.index)


class ScalarScripted:
    """The same strategy without the grammar type: the engine falls back to the scalar
    ``exit_reason``/``trailing_stop`` per candle."""

    def __init__(self, inner: Scripted) -> None:
        self.inner = inner
        self.key = inner.key
        self.regimes: frozenset[RegimeLabel] = inner.regimes

    def signals(self, features: pd.DataFrame, params: Params) -> pd.DataFrame:
        return self.inner.signals(features, params)

    def exit_reason(self, trade: TradeView, row: Row, params: Params) -> str | None:
        return self.inner.exit_reason(trade, row, params)

    def trailing_stop(self, trade: TradeView, row: Row, params: Params) -> float | None:
        return self.inner.trailing_stop(trade, row, params)


def strategy(
    entries: Mapping[int, tuple[float, float | None]],
    *,
    path: str,
    exits: Sequence[Mapping[str, Any]] | None = None,
    max_hours: float = 72,
) -> Any:
    s = Scripted(doc(exits, max_hours), entries)
    return s if path == "vector" else ScalarScripted(s)


def params(spec: GrammarSpec | None = None, **over: float) -> dict[str, float]:
    d = spec or doc()
    return {k: p.default for k, p in d.params.items()} | over


def save_week(store: ResearchStore, monday: date, selected: Sequence[str]) -> None:
    """A stored (past, non-live) universe week selecting ``selected``."""
    as_of = datetime(monday.year, monday.month, monday.day, tzinfo=UTC)
    save_selection(
        store,
        UniverseSelection(
            week=monday,
            as_of=as_of,
            rows=[],
            selected=list(selected),
            live=False,
            code_version=UNIVERSE_CODE_VERSION,
            sha256=_sha256([]),
        ),
    )
