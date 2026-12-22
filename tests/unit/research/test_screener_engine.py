"""Screener engine: fills, the stop-first intrabar rule, exits, the standalone view and the
summary. Hand-built frames (``screenkit``) make every price checkable by hand; each rule test
runs on both exit paths (vectorised grammar chain and the scalar per-candle fallback)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h

from research import screenkit as sk
from trading_system.domain.enums import RegimeLabel
from trading_system.integrations.freqtrade import pipeline as pl
from trading_system.intelligence.fundamentals import FundamentalsView
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.selection import Evidence
from trading_system.research.screener import costs as sc
from trading_system.research.screener.data import PairBase, bases_from_frames
from trading_system.research.screener.engine import (
    EntrySignals,
    SimTrade,
    entry_signals,
    simulate_trade,
    standalone,
)
from trading_system.research.screener.summary import summarise, trades_r
from trading_system.strategies.grammar import MissingFeatureError
from trading_system.strategies.grammar import compile as gc
from trading_system.strategies.grammar.model import GrammarSpec, library
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = load_registry(ROOT / "config" / "strategies")
REGIME = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml").model_copy(
    update={"min_quote_volume_24h": 0.0}
)
H = sk.H
S = sk.START
B = sk.COSTS.buy
SELL = sk.COSTS.sell

PATHS = ["vector", "scalar"]


def run(
    bases: dict[str, PairBase] | PairBase,
    strat: Any,
    *,
    end: datetime | None = None,
    fundamentals: Any = None,
    **over: float,
) -> list[SimTrade]:
    if isinstance(bases, PairBase):
        bases = {bases.symbol: bases}
    stop_at = end or max(b.frame["date"].max() for b in bases.values()) + H
    return standalone(
        bases,
        strat,
        sk.params(strat.inner.doc if hasattr(strat, "inner") else strat.doc, **over),
        sk.COSTS,
        S,
        stop_at.to_pydatetime() if isinstance(stop_at, pd.Timestamp) else stop_at,
        sk.REF_HALF_SPREAD,
        fundamentals=fundamentals,
    )


def only(trades: list[SimTrade]) -> SimTrade:
    assert len(trades) == 1, trades
    return trades[0]


# --- costs -------------------------------------------------------------------------------


def test_cost_model_values() -> None:
    settings = pl.ResearchSettings(half_spread=0.0002, est_slippage=0.0005)
    c = sc.research_costs(settings)
    assert c == sc.CostModel(0.001, 0.0002, 0.0005)
    assert c.buy(100.0) == pytest.approx(100.07)
    assert c.sell(100.0) == pytest.approx(99.93)
    s = c.stressed(2.0, 3.0)
    assert s == sc.CostModel(0.002, 0.0002, 0.0015)
    assert sc.CostModel(0.001, 0.0, 0.0) == sc.PARITY_COSTS
    assert sc.PARITY_COSTS.buy(100.0) == 100.0
    today = pl.load_research_settings(ROOT / "config" / "intelligence" / "research.yaml")
    assert sc.research_costs(today) == sc.CostModel(0.001, 0.0002, 0.0005)


@pytest.mark.parametrize(
    "fields", [(-0.001, 0.0, 0.0), (0.0, float("nan"), 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1e-9)]
)
def test_cost_model_refuses_bad_values(fields: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError, match="cost"):
        sc.CostModel(*fields)


def test_stressed_refuses_bad_multiplier() -> None:
    with pytest.raises(ValueError, match="multiplier"):
        sk.COSTS.stressed(-1.0, 1.0)


# --- fills and the intrabar rule -----------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_entry_fills_next_open_with_costs(path: str) -> None:
    rows = [(100, 100.5, 99.5, 100), (101, 101.5, 100.5, 101), *sk.flat(3, 101)]
    t = only(run(sk.base(rows), sk.strategy({0: (98.0, None)}, path=path)))
    assert t.signal_at == S
    assert t.entry_at == S + H
    assert t.entry_price == pytest.approx(101 * 1.0007)
    assert t.stop == 98.0
    assert t.pair == "ETH/USDT"
    assert t.strategy_key == "vol-breakout"
    assert t.regime == "TREND_UP"


@pytest.mark.parametrize("path", PATHS)
def test_stop_hit_fills_at_stop(path: str) -> None:
    rows = [(100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100), (99.5, 100, 97, 97.5)]
    t = only(run(sk.base(rows), sk.strategy({0: (98.0, None)}, path=path)))
    assert t.exit_reason == "stop"
    assert t.exit_at == S + 2 * H
    assert t.exit_price == pytest.approx(SELL(98.0))


@pytest.mark.parametrize("path", PATHS)
def test_gap_below_stop_fills_at_open(path: str) -> None:
    rows = [(100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100), (97, 97.5, 96, 96.5)]
    t = only(run(sk.base(rows), sk.strategy({0: (98.0, None)}, path=path)))
    assert t.exit_reason == "stop"
    assert t.exit_price == pytest.approx(SELL(97.0))


@pytest.mark.parametrize("path", PATHS)
def test_stop_first_when_stop_and_exit_same_candle(path: str) -> None:
    both = [(100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100), (99, 105, 97, 104.5)]
    tail = [(104.6, 105, 104, 104.8)]
    t = only(run(sk.base(both + tail), sk.strategy({0: (98.0, 104.0)}, path=path)))
    assert (t.exit_reason, t.exit_at) == ("stop", S + 2 * H)
    assert t.exit_price == pytest.approx(SELL(98.0))
    # the same candle without the stop touch exits on the target, at the next open
    target_only = [*both[:2], (99, 105, 98.5, 104.5), *tail]
    t2 = only(run(sk.base(target_only), sk.strategy({0: (98.0, 104.0)}, path=path)))
    assert (t2.exit_reason, t2.exit_at) == ("target", S + 3 * H)
    assert t2.exit_price == pytest.approx(SELL(104.6))


@pytest.mark.parametrize("path", PATHS)
def test_stop_can_hit_on_entry_candle(path: str) -> None:
    rows = [(100, 100.5, 99.5, 100), (100, 100.5, 97, 99), *sk.flat(2, 99)]
    t = only(run(sk.base(rows), sk.strategy({0: (98.0, None)}, path=path)))
    assert t.exit_reason == "stop"
    assert t.entry_at == t.exit_at == S + H


@pytest.mark.parametrize("path", PATHS)
def test_exit_signal_fills_next_open(path: str) -> None:
    rows = [
        (100, 100.5, 99.5, 100),
        (100, 100.5, 99.5, 100),
        (100, 103, 99.5, 102.5),  # close >= target 102: the exit fires at this close
        (102.2, 102.4, 101.8, 102),
        *sk.flat(2, 102),
    ]
    t = only(run(sk.base(rows), sk.strategy({0: (98.0, 102.0)}, path=path)))
    assert (t.exit_reason, t.exit_at) == ("target", S + 3 * H)
    assert t.exit_price == pytest.approx(SELL(102.2))


@pytest.mark.parametrize("path", PATHS)
def test_exit_signal_on_last_candle_closes_end_of_range(path: str) -> None:
    rows = [(100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100), (100, 103, 99.5, 102.5)]
    t = only(run(sk.base(rows), sk.strategy({0: (98.0, 102.0)}, path=path)))
    assert (t.exit_reason, t.exit_at) == ("end_of_range", S + 2 * H)
    assert t.exit_price == pytest.approx(SELL(102.5))


TRAIL = [
    {"block": "time_stop", "args": {"hours": "$max_hours"}},
    {"block": "atr_trail", "args": {"mult": 1.0}},
]


@pytest.mark.parametrize("path", PATHS)
def test_trailing_stop_uses_previous_close(path: str) -> None:
    rows = [
        (100, 100.5, 99.5, 100),  # signal, stop 95.5
        (100, 100.5, 99.5, 100),  # entry at 100.07; trail at close: 100.07 - 1 = 99.07
        (100, 103.2, 99.2, 103),  # low 99.2 > 99.07: holds (its own trail, 102, is for later)
        (102.5, 102.8, 101.5, 102),  # low 101.5 <= 102: stopped at the trail from row 2
        *sk.flat(2, 102),
    ]
    t = only(run(sk.base(rows), sk.strategy({0: (95.5, None)}, path=path, exits=TRAIL)))
    assert (t.exit_reason, t.exit_at) == ("stop", S + 3 * H)
    assert t.exit_price == pytest.approx(SELL(102.0))
    assert t.stop == 95.5  # the initial stop; 1R is measured on it


@pytest.mark.parametrize("path", PATHS)
def test_trailing_stop_never_lowers(path: str) -> None:
    rows = [
        (100, 100.5, 99.5, 100),
        (100, 100.5, 99.5, 100),  # trail 99.07
        (100, 103.2, 99.2, 103),  # trail 102
        (103, 103.2, 102.2, 102.5),  # NaN ATR here: fmax keeps 102
        (102.5, 102.8, 101.9, 102.4),  # low 101.9 <= 102
        *sk.flat(1, 102),
    ]
    b = sk.base(rows, symbol="ETH/USDT")
    b.frame.loc[3, "atr14"] = np.nan
    t = only(run(b, sk.strategy({0: (95.5, None)}, path=path, exits=TRAIL)))
    assert (t.exit_reason, t.exit_at) == ("stop", S + 4 * H)
    assert t.exit_price == pytest.approx(SELL(102.0))


@pytest.mark.parametrize("path", PATHS)
def test_time_stop_counts_hours_across_missing_candles(path: str) -> None:
    rows = sk.flat(6)
    hours = [0, 1, 2, 6, 7, 8]  # hours 3-5 missing
    only_time = [{"block": "time_stop", "args": {"hours": "$max_hours"}}]
    strat = sk.strategy({0: (98.0, None)}, path=path, exits=only_time, max_hours=5)
    t = only(run(sk.base(rows, hours=hours), strat))
    # entry at hour 1; at the close of the hour-6 candle 6 clock hours have passed (only 3
    # candles were held): exit at the next candle's open, hour 7. Nothing is forward-filled.
    assert (t.entry_at, t.exit_at, t.exit_reason) == (S + H, S + 7 * H, "time_stop")


@pytest.mark.parametrize("path", PATHS)
def test_no_entry_without_the_next_candle(path: str) -> None:
    rows = sk.flat(4)
    gap = sk.base(rows, hours=[0, 2, 3, 4])  # the candle after the signal is missing
    assert run(gap, sk.strategy({0: (98.0, None)}, path=path)) == []
    last = sk.base(rows)
    assert run(last, sk.strategy({3: (98.0, None)}, path=path)) == []
    # the next candle exists but opens at or after ``end``
    assert run(last, sk.strategy({1: (98.0, None)}, path=path), end=S + 2 * H) == []


@pytest.mark.parametrize("path", PATHS)
def test_exit_with_gap_fills_at_next_available_open(path: str) -> None:
    rows = [(100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100), (100, 103, 99.5, 102.5)]
    rows += [(102.3, 102.5, 102, 102.2)]
    b = sk.base(rows, hours=[0, 1, 2, 5])
    t = only(run(b, sk.strategy({0: (98.0, 102.0)}, path=path)))
    assert (t.exit_reason, t.exit_at) == ("target", S + 5 * H)
    assert t.exit_price == pytest.approx(SELL(102.3))


# --- the standalone view -------------------------------------------------------------------


TARGET_ROWS = [
    (100, 100.5, 99.5, 100),  # 0 signal
    (100, 100.5, 99.5, 100),  # 1 entry
    (100, 100.5, 99.5, 100),  # 2 signal while open: ignored
    (100, 103, 99.5, 102.5),  # 3 target 102 hit at the close
    (101, 101.5, 99.8, 100),  # 4 exit at the open; a signal here is allowed
    *sk.flat(3, 100),  # 5 entry of the second trade
]


@pytest.mark.parametrize("path", PATHS)
def test_one_trade_per_pair_standalone(path: str) -> None:
    entries = {0: (98.0, 102.0), 2: (98.0, 102.0), 4: (98.0, 102.0)}
    trades = run(sk.base(TARGET_ROWS), sk.strategy(entries, path=path))
    assert [(t.signal_at, t.entry_at) for t in trades] == [(S, S + H), (S + 4 * H, S + 5 * H)]
    assert trades[0].exit_at == S + 4 * H


@pytest.mark.parametrize("path", PATHS)
def test_unlimited_across_pairs(path: str) -> None:
    bases = {
        "ETH/USDT": sk.base(TARGET_ROWS, symbol="ETH/USDT"),
        "SOL/USDT": sk.base(TARGET_ROWS, symbol="SOL/USDT"),
    }
    trades = run(bases, sk.strategy({0: (98.0, 102.0)}, path=path))
    assert sorted(t.pair for t in trades) == ["ETH/USDT", "SOL/USDT"]
    assert {t.entry_at for t in trades} == {S + H}


@pytest.mark.parametrize("path", PATHS)
def test_no_entry_when_pair_not_in_universe_week(path: str) -> None:
    eligible = [False, True, True, True, True, True, True, True]
    b = sk.base(TARGET_ROWS, eligible=eligible)
    assert run(b, sk.strategy({0: (98.0, 102.0)}, path=path)) == []
    t = only(run(b, sk.strategy({1: (98.0, 102.0)}, path=path)))
    assert t.signal_at == S + H


@pytest.mark.parametrize("path", PATHS)
def test_trade_open_when_pair_leaves_universe_exits_normally(path: str) -> None:
    eligible = [True] + [False] * (len(TARGET_ROWS) - 1)
    b = sk.base(TARGET_ROWS, eligible=eligible)
    t = only(run(b, sk.strategy({0: (98.0, 102.0), 4: (98.0, 102.0)}, path=path)))
    assert (t.exit_reason, t.exit_at) == ("target", S + 4 * H)  # its own rule, not the universe


@pytest.mark.parametrize("path", PATHS)
def test_regime_filter_applied(path: str) -> None:
    labels = ["RANGE", "TREND_UP", "BREAKOUT", *["TREND_UP"] * 5]
    b = sk.base(TARGET_ROWS, regime=labels)
    assert run(b, sk.strategy({0: (98.0, 102.0)}, path=path)) == []
    t = only(run(b, sk.strategy({2: (98.0, 102.0)}, path=path)))
    assert t.regime == "BREAKOUT"


@pytest.mark.parametrize("path", PATHS)
def test_wide_stop_never_trades(path: str) -> None:
    b = sk.base(TARGET_ROWS)
    assert run(b, sk.strategy({0: (95.4, None)}, path=path)) == []  # 4.6% below the close
    assert run(b, sk.strategy({0: (100.0, None)}, path=path)) == []  # not below the close
    assert run(b, sk.strategy({0: (0.0, None)}, path=path)) == []
    assert run(b, sk.strategy({0: (float("nan"), None)}, path=path)) == []
    assert len(run(b, sk.strategy({0: (95.5, None)}, path=path))) == 1  # exactly 4.5%


@pytest.mark.parametrize("path", PATHS)
def test_sim_trade_carries_volatility_label(path: str) -> None:
    vols = ["HIGH_VOLATILITY", *["LOW_VOLATILITY"] * 7]  # read at the signal row
    t = only(run(sk.base(TARGET_ROWS, volatility=vols), sk.strategy({0: (98.0, 102.0)}, path=path)))
    assert (t.regime, t.volatility) == ("TREND_UP", "HIGH_VOLATILITY")


class _Flags:
    def __init__(self, blocking: list[str]) -> None:
        self.blocking = blocking


class FakeFundamentals:
    def __init__(self, blocked_at: set[datetime]) -> None:
        self.blocked_at = blocked_at
        self.calls: list[tuple[str, datetime]] = []

    def assess(self, pair: str, at: datetime) -> _Flags:
        self.calls.append((pair, at))
        return _Flags(["exchange_events"] if at in self.blocked_at else [])


@pytest.mark.parametrize("path", PATHS)
def test_fundamentals_block_suppresses_entry(path: str) -> None:
    view = FakeFundamentals({S + H})  # blocks the close of candle 0
    strat = sk.strategy({0: (98.0, 102.0), 4: (98.0, 102.0)}, path=path)
    trades = run(sk.base(TARGET_ROWS), strat, fundamentals=view)
    assert [t.signal_at for t in trades] == [S + 4 * H]
    assert ("ETH/USDT", S + H) in view.calls  # asked at the candle close, by pair name
    assert run(sk.base(TARGET_ROWS), strat)[0].signal_at == S  # no view: not blocked


@pytest.mark.parametrize("path", PATHS)
def test_r_uses_signal_close_minus_stop(path: str) -> None:
    rows = [
        (100, 100.5, 99.5, 100),
        (101, 101.5, 100.5, 101),
        (101, 104.5, 100.5, 104.2),  # target 104 hit
        (104, 104.5, 103.5, 104),
    ]
    t = only(run(sk.base(rows), sk.strategy({0: (98.0, 104.0)}, path=path)))
    entry = 101 * (1 + 0.0002 + 0.0005)
    exit_ = 104 * (1 - 0.0002 - 0.0005)
    risk = 100 - 98.0  # the proposal's entry (the signal close) minus the stop, as Freqtrade
    assert t.risk_per_unit == pytest.approx(risk, abs=1e-12)
    assert t.r == pytest.approx((exit_ * (1 - 0.001) - entry * (1 + 0.001)) / risk, abs=1e-12)
    assert t.r == pytest.approx(1.3257511, abs=1e-6)


@pytest.mark.parametrize("path", PATHS)
def test_open_at_end_closed_end_of_range(path: str) -> None:
    b = sk.base(sk.flat(6))
    t = only(run(b, sk.strategy({0: (98.0, None)}, path=path), end=S + 4 * H))
    assert (t.exit_reason, t.exit_at) == ("end_of_range", S + 3 * H)
    assert t.exit_price == pytest.approx(SELL(100.0))


def test_signals_outside_start_end_ignored() -> None:
    b = sk.base(sk.flat(8), start=sk.START - 2 * H)
    strat = sk.strategy({0: (98.0, None), 6: (98.0, None)}, path="vector")
    assert run(b, strat, end=S + 4 * H) == []  # row 0 before start, row 6 at/after end


def test_simulate_trade_direct() -> None:
    b = sk.base(TARGET_ROWS)
    strat = sk.strategy({0: (98.0, 102.0)}, path="vector")
    p = sk.params()
    sig = entry_signals(b, strat, p, None)
    assert isinstance(sig, EntrySignals)
    assert list(sig.index) == [0]
    assert sig.stop[0] == 98.0 and sig.target[0] == 102.0
    assert {"close", "regime_confidence", "quote_vol_24h"} <= set(sig.columns)
    end = S + 8 * H
    t = simulate_trade(b, sig, 0, strat, p, sk.COSTS, sk.REF_HALF_SPREAD, end)
    assert t is not None and t.exit_reason == "target"


def test_long_trade_crosses_chunks() -> None:
    """A trade longer than the first evaluation window keeps its highest close and trail."""
    n = 700
    close = 100.0 + 0.01 * np.arange(n)
    rows = [(c, c + 0.2, c - 0.2, c) for c in close]
    rows[650] = (close[649], close[649], close[649] - 5, close[649] - 4)
    exits = [
        {"block": "time_stop", "args": {"hours": "$max_hours"}},
        {"block": "atr_trail", "args": {"mult": 1.0}},
    ]
    results = {}
    for path in PATHS:
        strat = sk.strategy({0: (96.0, None)}, path=path, exits=exits, max_hours=720)
        results[path] = only(run(sk.base(rows), strat))
    assert results["vector"] == results["scalar"]
    assert (results["vector"].exit_reason, results["vector"].exit_at) == ("stop", S + 650 * H)
    assert results["vector"].exit_price == pytest.approx(SELL(close[649] - 1.0))


# --- grammar and module strategies on realistic data ----------------------------------------


def _realistic(n: int = 4000, seed: int = 11) -> PairBase:
    return bases_from_frames(
        {"ETH/USDT": synthetic_1h(n, seed, taker=False)}, REGIME, [], reference=None
    )["ETH/USDT"]


def test_realistic_trade_carries_regime_label() -> None:
    b = _realistic()
    item = REGISTRY[sorted(REGISTRY)[0]]
    start = b.frame["date"].iloc[0].to_pydatetime()
    end = (b.frame["date"].iloc[-1] + H).to_pydatetime()
    trades = standalone({"ETH/USDT": b}, item.spec, item.params, sk.COSTS, start, end, 0.0002)
    assert trades
    assert all(
        isinstance(t.regime, str) and t.regime in {r.value for r in RegimeLabel} for t in trades
    )


@pytest.mark.parametrize("key", sorted(REGISTRY))
def test_entries_match_conductor_selection(key: str) -> None:
    df = synthetic_1h(4000, 11, taker=False)
    b = bases_from_frames({"ETH/USDT": df}, REGIME, [], reference=None)["ETH/USDT"]
    for item in (REGISTRY[key], gc.registry_item(library()[key])):
        out = pl.analyse(df, {key: item}, REGIME, research=True, evidence=Evidence())
        want = list(out.loc[out[pl.COL_SELECTED] == key, "date"])
        sig = entry_signals(b, item.spec, item.params, None)
        got = list(b.frame["date"].iloc[sig.index])
        assert got == want
        assert len(got) > 0
        np.testing.assert_array_equal(sig.stop, out.loc[out[pl.COL_SELECTED] == key, pl.COL_STOP])


@pytest.mark.parametrize("key", sorted(REGISTRY))
def test_vectorised_grammar_matches_module_scalar_path(key: str) -> None:
    frames = {f"P{k}/USDT": synthetic_1h(4000, 20 + k, taker=False) for k in range(4)}
    bases = bases_from_frames(frames, REGIME, [], reference=None)
    start = frames["P0/USDT"]["date"].iloc[0].to_pydatetime()
    end = (frames["P0/USDT"]["date"].iloc[-1] + H).to_pydatetime()
    item = REGISTRY[key]
    module = standalone(bases, item.spec, item.params, sk.COSTS, start, end, 0.0002)
    grammar = gc.compile_spec(library()[key])
    vector = standalone(bases, grammar, item.params, sk.COSTS, start, end, 0.0002)
    assert len(module) >= 10
    assert len({t.exit_reason for t in module}) >= 2
    assert vector == module
    assert {t.exit_reason for t in module} <= {
        "stop",
        "target",
        "trend_break",
        "middle_band",
        "donchian_exit",
        "time_stop",
        "end_of_range",
    }


def test_missing_feature_raises() -> None:
    data = library()["trend-pullback"].model_dump(mode="json")
    data["market_state"]["conditions"] = [{"feature": "st_vol_state", "op": ">=", "value": -1}]
    spec = gc.compile_spec(GrammarSpec.model_validate(data))
    b = _realistic(600)
    with pytest.raises(MissingFeatureError, match="st_vol_state"):
        entry_signals(b, spec, sk.params(spec.doc), None)


def test_fundamentals_view_type_accepted() -> None:
    """``standalone`` takes the real view type; the fake satisfies its ``assess`` contract."""
    view = cast(FundamentalsView, FakeFundamentals(set()))
    b = sk.base(TARGET_ROWS)
    strat = sk.strategy({0: (98.0, 102.0)}, path="vector")
    assert len(standalone({"ETH/USDT": b}, strat, sk.params(), sk.COSTS, S, S + 8 * H, 0.0, view))


# --- summary -------------------------------------------------------------------------------


def _trade(pair: str, regime: str, closed: datetime, r: float) -> SimTrade:
    return SimTrade(
        pair=pair,
        strategy_key="k",
        regime=regime,
        volatility="LOW_VOLATILITY",
        signal_at=closed - 3 * H,
        entry_at=closed - 2 * H,
        exit_at=closed,
        entry_price=100.0,
        exit_price=101.0,
        stop=98.0,
        risk_per_unit=2.0,
        r=r,
        exit_reason="target",
    )


def test_summary_by_regime_and_bound() -> None:
    w1 = datetime(2025, 1, 7, tzinfo=UTC)
    w2 = w1 + timedelta(days=7)
    w3 = w1 + timedelta(days=14)
    trades = [
        _trade("ETH/USDT", "TREND_UP", w1, 1.0),
        _trade("SOL/USDT", "TREND_UP", w2, -1.0),
        _trade("ETH/USDT", "BREAKOUT", w3, 2.0),
    ]
    s = summarise(trades, n_boot=500)
    assert s["trades"] == 3
    assert s["expectancy_r"] == pytest.approx(2 / 3)
    assert s["lower_bound_r"] is not None and s["lower_bound_r"] <= s["expectancy_r"]
    assert s["by_regime"] == {
        "BREAKOUT": {"trades": 1, "expectancy_r": 2.0},
        "TREND_UP": {"trades": 2, "expectancy_r": 0.0},
    }
    assert s["per_pair"] == {
        "ETH/USDT": {"trades": 2, "expectancy_r": 1.5},
        "SOL/USDT": {"trades": 1, "expectancy_r": -1.0},
    }
    one = summarise(trades[:1])
    assert one["lower_bound_r"] is None  # one week: Insufficient
    empty = summarise([])
    assert empty == {
        "trades": 0,
        "expectancy_r": None,
        "lower_bound_r": None,
        "per_pair": {},
        "by_regime": {},
        "by_cell": {},
    }
    rs = trades_r(trades)
    assert [(x.pair, x.closed, x.r) for x in rs] == [
        ("ETH/USDT", w1, 1.0),
        ("SOL/USDT", w2, -1.0),
        ("ETH/USDT", w3, 2.0),
    ]


# --- guards --------------------------------------------------------------------------------


def test_store_symbol_named_as_pair() -> None:
    b = sk.base(TARGET_ROWS, symbol="ETHUSDT")
    t = only(run(b, sk.strategy({0: (98.0, 102.0)}, path="vector")))
    assert t.pair == "ETH/USDT"


def test_engine_refusals() -> None:
    b = sk.base(TARGET_ROWS)
    strat = sk.strategy({0: (98.0, 102.0)}, path="vector")
    with pytest.raises(ValueError, match="timezone-aware"):
        standalone({"x": b}, strat, sk.params(), sk.COSTS, S, datetime(2026, 1, 1), 0.0)
    with pytest.raises(ValueError, match="ref_half_spread"):
        standalone({"x": b}, strat, sk.params(), sk.COSTS, S, S + 8 * H, -0.001)

    class Short(sk.Scripted):
        def signals(self, features: pd.DataFrame, params: Any) -> pd.DataFrame:
            return super().signals(features, params).iloc[:-1]

    with pytest.raises(ValueError, match="signals have"):
        entry_signals(b, Short(sk.doc(), {0: (98.0, None)}), sk.params(), None)


def test_exit_window_is_a_read_only_mapping() -> None:
    from trading_system.research.screener.engine import _Window

    w = _Window({"close": np.arange(5.0), "low": np.zeros(5)}, 1, 3)
    assert list(w) == ["close", "low"] and len(w) == 2
    np.testing.assert_array_equal(w["close"], [1.0, 2.0])


def test_summary_by_cell() -> None:
    w = sk.START
    trades = [
        SimTrade("ETH/USDT", "k", trend, vol, w, w, w, 1.0, 1.0, 0.9, 0.1, r, "stop")
        for trend, vol, r in [
            ("TREND_UP", "LOW_VOLATILITY", 1.0),
            ("TREND_UP", "LOW_VOLATILITY", 0.0),
            ("TREND_UP", "HIGH_VOLATILITY", -1.0),
            ("BREAKOUT", "UNCERTAIN", 2.0),
        ]
    ]
    assert summarise(trades, n_boot=100)["by_cell"] == {
        "BREAKOUT/UNCERTAIN": {"trades": 1, "expectancy_r": 2.0},
        "TREND_UP/HIGH_VOLATILITY": {"trades": 1, "expectancy_r": -1.0},
        "TREND_UP/LOW_VOLATILITY": {"trades": 2, "expectancy_r": 0.5},
    }
    assert summarise([])["by_cell"] == {}
