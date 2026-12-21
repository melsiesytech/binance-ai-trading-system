"""One-slot view (the system's one-trade-at-a-time view) and the variant runner."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from features.statekit import synthetic_1h

from research import screenkit as sk
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.settings import ResearchSettings
from trading_system.research.screener.data import PairBase, bases_from_frames
from trading_system.research.screener.engine import SimTrade, standalone
from trading_system.research.screener.oneslot import one_slot
from trading_system.research.screener.run import VariantResult, param_grid, run_variants
from trading_system.strategies.grammar.compile import compile_spec
from trading_system.strategies.grammar.model import ParamRange, int_params, library

ROOT = Path(__file__).resolve().parents[3]
REGIME = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml").model_copy(
    update={"min_quote_volume_24h": 0.0}
)
SETTINGS = ResearchSettings(half_spread=0.0002, est_slippage=0.0005)
S = sk.START
H = sk.H
TIME_ONLY = [{"block": "time_stop", "args": {"hours": "$max_hours"}}]
STOP = (98.0, None)  # close 100, stop 98: a tradeable 2% stop


def pair_base(
    symbol: str, n: int = 30, *, confidence: float = 1.0, rows: set[int] | None = None
) -> PairBase:
    b = sk.base(sk.flat(n), symbol=symbol)
    b.frame["regime_confidence"] = confidence
    if rows is not None:
        b.eligible = pd.Series(range(n)).isin(rows).to_numpy()
    return b


def slot(
    bases: dict[str, PairBase], entries: dict[int, tuple[float, float | None]], max_hours: float
) -> list[SimTrade]:
    strat = sk.strategy(entries, path="vector", exits=TIME_ONLY, max_hours=max_hours)
    end = max(b.frame["date"].max() for b in bases.values()) + H
    return one_slot(
        bases,
        strat,
        sk.params(strat.doc),
        sk.COSTS,
        S,
        end.to_pydatetime(),
        sk.REF_HALF_SPREAD,
        1e6,
    )


def test_one_slot_one_trade_at_a_time() -> None:
    bases = {s: pair_base(s) for s in ("A/USDT", "B/USDT", "C/USDT")}
    trades = slot(bases, {k: STOP for k in (2, 3, 4, 10, 11, 20)}, max_hours=3)
    assert len(trades) >= 3
    for a, b in zip(trades, trades[1:], strict=False):
        assert b.entry_at >= a.exit_at  # never two trades open at once
    assert [t.entry_at for t in trades] == sorted(t.entry_at for t in trades)


def test_one_slot_ranks_like_conductor() -> None:
    low, high = pair_base("A/USDT", confidence=0.6), pair_base("B/USDT", confidence=0.9)
    first = slot({"A/USDT": low, "B/USDT": high}, {2: STOP}, max_hours=3)
    assert [t.pair for t in first] == ["B/USDT"]  # higher regime_confidence x liquidity first
    tie = slot({"B/USDT": pair_base("B/USDT"), "A/USDT": pair_base("A/USDT")}, {2: STOP}, 3)
    assert [t.pair for t in tie] == ["A/USDT"]  # equal scores: by pair


def test_one_slot_no_entry_on_the_exit_candle() -> None:
    # signal at row 2 fills at row 3's open; time stop 5 h exits at row 8's open. The signal
    # at row 7 would fill at row 8's open, the candle the first trade exits at: refused, as in
    # Freqtrade (the risk engine's portfolio snapshot, taken at that candle's start, still
    # holds the position). The signal at row 8 fills at row 9.
    trades = slot({"A/USDT": pair_base("A/USDT")}, {2: STOP, 5: STOP, 7: STOP, 8: STOP}, 5)
    assert [t.signal_at for t in trades] == [S + 2 * H, S + 8 * H]
    assert trades[0].exit_at == S + 8 * H and trades[1].entry_at == S + 9 * H


def test_one_slot_no_entry_on_the_exit_candle_for_another_pair() -> None:
    a = pair_base("A/USDT", confidence=0.9)
    b = pair_base("B/USDT", confidence=0.6)
    entries = {2: STOP, 7: STOP, 8: STOP}
    trades = slot({"A/USDT": a, "B/USDT": b}, entries, max_hours=5)
    assert [(t.pair, t.signal_at) for t in trades] == [
        ("A/USDT", S + 2 * H),  # more confident: wins row 2; exits at row 8's open
        ("A/USDT", S + 8 * H),  # row 7 (fill at the exit candle) is refused for both pairs
    ]


def test_one_slot_no_entry_on_a_stop_candle() -> None:
    # the stop is hit inside candle 5 (low 90): a new entry filling at that candle's open
    # would overlap the trade, so the next signal that may fill is the one a candle later
    rows = [*sk.flat(5), (100.0, 100.5, 90.0, 100.0), *sk.flat(10)]
    b = sk.base(rows, symbol="A/USDT")
    strat = sk.strategy({2: STOP, 4: STOP, 5: STOP}, path="vector", exits=TIME_ONLY, max_hours=50)
    end = (b.frame["date"].max() + H).to_pydatetime()
    got = one_slot(
        {"A/USDT": b}, strat, sk.params(strat.doc), sk.COSTS, S, end, sk.REF_HALF_SPREAD, 1e6
    )
    assert got[0].exit_reason == "stop" and got[0].exit_at == S + 5 * H
    assert got[1].signal_at == S + 5 * H and got[1].entry_at == S + 6 * H


def test_one_slot_takes_signal_standalone_suppressed() -> None:
    # X signals at 2 and 4, Y (more confident) only at 2. Standalone: X's second signal is
    # ignored (its first trade, rows 3 to 5, is open). One slot: Y takes candle 2, X's first
    # signal loses, Y is stopped inside row 4, and X's signal at 4 fills at row 5.
    x = pair_base("X/USDT", confidence=0.5, rows={2, 4})
    y = sk.base([*sk.flat(4), (100.0, 100.5, 90.0, 100.0), *sk.flat(25)], symbol="Y/USDT")
    y.frame["regime_confidence"] = 0.9
    y.eligible = pd.Series(range(30)).isin({2}).to_numpy()
    bases = {"X/USDT": x, "Y/USDT": y}
    strat = sk.strategy({2: STOP, 4: STOP}, path="vector", exits=TIME_ONLY, max_hours=2)
    p = sk.params(strat.doc)
    end = (x.frame["date"].max() + H).to_pydatetime()
    alone = standalone(bases, strat, p, sk.COSTS, S, end, sk.REF_HALF_SPREAD)
    assert sorted((t.pair, t.signal_at) for t in alone) == [
        ("X/USDT", S + 2 * H),
        ("Y/USDT", S + 2 * H),
    ]
    one = one_slot(bases, strat, p, sk.COSTS, S, end, sk.REF_HALF_SPREAD, 1e6)
    assert [(t.pair, t.signal_at) for t in one] == [("Y/USDT", S + 2 * H), ("X/USDT", S + 4 * H)]
    assert one[0].exit_reason == "stop" and one[0].exit_at == S + 4 * H


def test_one_slot_nothing_ranked_when_score_zero() -> None:
    # no liquidity (volume below the floor's scale would still score >0); a zero confidence
    # scores 0, which top() refuses
    assert slot({"A/USDT": pair_base("A/USDT", confidence=0.0)}, {2: STOP}, 3) == []


def test_one_slot_signal_without_next_candle_is_skipped() -> None:
    assert slot({"A/USDT": pair_base("A/USDT", n=10)}, {9: STOP}, 3) == []


# --- variant runner ---------------------------------------------------------------------


def _bases(n: int = 2500, pairs: int = 2) -> dict[str, PairBase]:
    doc = library()["trend-pullback"]
    state = [c for c in compile_spec(doc).features if c.startswith("st_")]
    frames = {f"P{k}/USDT": synthetic_1h(n, 30 + k, taker=False) for k in range(pairs)}
    return bases_from_frames(frames, REGIME, state, reference=None)


def _run(jobs: int) -> list[VariantResult]:
    doc = library()["trend-pullback"]
    bases = _bases()
    end = max(b.frame["date"].max() for b in bases.values()) + H
    return run_variants(
        bases,
        doc,
        param_grid(doc, 3, 6),
        sk.COSTS,
        datetime(2024, 1, 1, tzinfo=S.tzinfo),
        end.to_pydatetime(),
        SETTINGS,
        REGIME,
        jobs=jobs,
    )


def test_jobs_do_not_change_results() -> None:
    one, two = _run(1), _run(2)
    assert len(one) == 6
    assert any(r.standalone for r in one)  # the comparison is not vacuous
    assert one == two


def test_run_variants_results_in_input_order_and_validates_jobs() -> None:
    doc = library()["trend-pullback"]
    variants = param_grid(doc, 3, 3)
    res = run_variants(
        _bases(800, 1),
        doc,
        variants,
        sk.COSTS,
        datetime(2024, 1, 1, tzinfo=S.tzinfo),
        datetime(2024, 2, 1, tzinfo=S.tzinfo),
        SETTINGS,
        REGIME,
    )
    assert [r.params for r in res] == variants
    with pytest.raises(ValueError, match="jobs"):
        run_variants({}, doc, variants, sk.COSTS, S, S + H, SETTINGS, REGIME, jobs=0)


def test_param_grid_values_and_cap() -> None:
    doc = library()["trend-pullback"]
    grid = param_grid(doc, 3, 1000)
    assert len(grid) == 3 ** len(doc.params)
    assert {k: p.default for k, p in doc.params.items()} in grid
    assert grid == param_grid(doc, 3, 1000)  # deterministic
    assert len({tuple(sorted(g.items())) for g in grid}) == len(grid)
    for g in grid:
        for k, v in g.items():
            r = doc.params[k]
            assert v in (r.min, r.default, r.max)
    capped = param_grid(doc, 3, 20)
    assert len(capped) == 20 and capped == param_grid(doc, 3, 20)
    assert {k: p.default for k, p in doc.params.items()} in capped
    assert all(g in grid for g in capped)


def test_param_grid_five_params_cap_81_and_ints_integral() -> None:
    doc = library()["vol-breakout"]
    wide = doc.model_copy(
        update={
            "params": {
                **doc.params,
                **{f"extra{k}": ParamRange(default=2, min=1, max=3) for k in range(5)},
            }
        }
    )
    assert len(wide.params) >= 5
    grid = param_grid(wide, 3, 81)
    assert len(grid) == 81
    assert {k: p.default for k, p in wide.params.items()} in grid
    for g in param_grid(doc, 3, 1000):
        for name in int_params(doc):
            assert float(g[name]).is_integer()


def test_param_grid_rejects_bad_arguments() -> None:
    doc = library()["trend-pullback"]
    with pytest.raises(ValueError):
        param_grid(doc, 2, 10)
    with pytest.raises(ValueError):
        param_grid(doc, 3, 0)
