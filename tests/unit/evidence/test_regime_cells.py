from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from trading_system.domain.enums import RegimeLabel
from trading_system.evidence import TradeR, expectancy_lower_bound
from trading_system.evidence import regime_cells as rc
from trading_system.evidence.regime_cells import (
    POOLED,
    CellParams,
    CellTrade,
    cell_trades,
    difference_p_value,
    holm,
)

MONDAY = datetime(2026, 1, 5, 12, tzinfo=UTC)
PARAMS = CellParams(confidence=Decimal("0.95"), min_cell_trades=30)
BOUND = Decimal("0.95")
UP, RANGE = RegimeLabel.TREND_UP, RegimeLabel.RANGE
LOW, HIGH = RegimeLabel.LOW_VOLATILITY, RegimeLabel.HIGH_VOLATILITY
FOUR = [(RANGE, HIGH), (RANGE, LOW), (UP, HIGH), (UP, LOW)]


def _trades(
    cells: Sequence[tuple[RegimeLabel, RegimeLabel]],
    edges: Sequence[float],
    n: int,
    weeks: int = 52,
) -> list[CellTrade]:
    """`n` trades per cell over `weeks`; each cell has its own +-1 R noise with mean zero."""
    rng = np.random.default_rng(7)
    noise = rng.permuted(np.tile([-1.0, 1.0], (len(cells), n))[:, :n], axis=1)
    noise -= noise.mean(axis=1, keepdims=True)
    return [
        CellTrade(
            "BTC/USDT",
            MONDAY + timedelta(weeks=i % weeks, hours=c),
            float(edge + noise[c, i]),
            trend,
            volatility,
        )
        for i in range(n)
        for c, ((trend, volatility), edge) in enumerate(zip(cells, edges, strict=True))
    ]


def _run(trades: Sequence[CellTrade], params: CellParams = PARAMS, seed: int = 0) -> Any:
    return rc.regime_cells(trades, params, bound_confidence=BOUND, n_boot=2000, seed=seed)


def _r(trades: Sequence[CellTrade]) -> list[TradeR]:
    return [TradeR(t.pair, t.closed, t.r) for t in trades]


def test_no_difference_merges_everything() -> None:
    trades = _trades(FOUR, [0.1] * 4, n=100)
    result = _run(trades)
    assert [(c.trend, c.volatility) for c in result.cells] == FOUR
    assert [c.group for c in result.cells] == [POOLED] * 4
    assert not any(c.significant for c in result.cells)
    assert result.tested == 4
    assert result.alpha == pytest.approx(0.05)
    pooled = expectancy_lower_bound(_r(trades), 0.95, n_boot=2000, seed=0)
    assert [c.lower_bound_r for c in result.cells] == [pooled] * 4


def test_planted_difference_kept() -> None:
    trades = _trades(FOUR, [0.6, -0.2, -0.2, -0.2], n=150)
    cell = _run(trades).cells[0]
    assert cell.significant
    assert cell.group == "RANGE/HIGH_VOLATILITY"
    assert cell.trades == 150
    assert cell.mean_r == pytest.approx(0.6)
    own = [t for t in trades if (t.trend, t.volatility) == FOUR[0]]
    assert cell.lower_bound_r == expectancy_lower_bound(_r(own), 0.95, n_boot=2000, seed=0)


def test_holm_stricter_than_raw() -> None:
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adjusted == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5})
    assert holm({"a": 0.6, "b": 0.7}) == {"a": 1.0, "b": 1.0}
    assert holm({}) == {}


def test_cells_are_judged_on_holm_adjusted_p(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = iter([0.01, 0.04, 0.03, 0.5])
    seeds = []

    def fake(cell: Any, rest: Any, *, n_boot: int, seed: Any) -> float:
        seeds.append(seed)
        return next(raw)

    monkeypatch.setattr(rc, "difference_p_value", fake)
    result = _run(_trades(FOUR, [0.1] * 4, n=40), seed=3)
    assert seeds == [[3, 0], [3, 1], [3, 2], [3, 3]]
    assert [c.significant for c in result.cells] == [True, False, False, False]
    third = result.cells[2]
    assert (third.p_raw, third.group) == (0.03, POOLED)
    assert third.p_holm == pytest.approx(0.09)


def test_small_cell_untested_and_pooled() -> None:
    trades = _trades(FOUR[:3], [0.1] * 3, n=60) + _trades(FOUR[3:], [2.0], n=29)
    result = _run(trades)
    small = result.cells[3]
    assert (small.trades, small.p_raw, small.p_holm) == (29, None, None)
    assert (small.significant, small.group) == (False, POOLED)
    assert result.tested == 3


def test_small_complement_untested() -> None:
    trades = _trades(FOUR[:1], [1.0], n=60) + _trades(FOUR[1:2], [-1.0], n=29)
    assert _run(trades).tested == 0


def test_single_cell_is_pooled() -> None:
    result = _run(_trades(FOUR[:1], [0.5], n=100))
    (cell,) = result.cells
    assert (cell.group, cell.p_raw, result.tested) == (POOLED, None, 0)
    assert cell.lower_bound_r is not None


def test_one_week_has_no_bound() -> None:
    (cell,) = _run(_trades(FOUR[:1], [0.5], n=10, weeks=1)).cells
    assert cell.lower_bound_r is None


def test_no_trades() -> None:
    result = _run([])
    assert (result.cells, result.tested, result.to_json()) == ((), 0, [])


def test_difference_p_value_extremes() -> None:
    weeks = [MONDAY + timedelta(weeks=i) for i in range(20)]
    high = [TradeR("BTC/USDT", w, 1.0) for w in weeks]
    low = [TradeR("BTC/USDT", w, -1.0) for w in weeks]
    assert difference_p_value(high, low, n_boot=500, seed=0) == 0.0
    assert difference_p_value(high, high, n_boot=500, seed=0) == 1.0


def test_rounding_noise_is_not_a_difference() -> None:
    weeks = [MONDAY + timedelta(weeks=i) for i in range(20)]
    cell = [TradeR("BTC/USDT", w, 0.1) for w in weeks for _ in range(3)]
    rest = [TradeR("BTC/USDT", w, 0.1) for w in weeks for _ in range(7)]
    assert difference_p_value(cell, rest, n_boot=500, seed=0) == 1.0


def test_difference_p_value_needs_two_weeks_a_side() -> None:
    many = [TradeR("BTC/USDT", MONDAY + timedelta(weeks=i), 1.0) for i in range(20)]
    one = [TradeR("BTC/USDT", MONDAY, 0.0)] * 5
    assert difference_p_value(one, many, n_boot=500, seed=0) is None
    assert difference_p_value(many, one, n_boot=500, seed=0) is None


def test_difference_p_value_too_many_empty_resamples() -> None:
    # 2 of 20 weeks hold the cell: (18/20)^20 = 12% of resamples miss it entirely.
    weeks = [MONDAY + timedelta(weeks=i) for i in range(20)]
    cell = [TradeR("BTC/USDT", w, 1.0) for w in weeks[:2]]
    rest = [TradeR("BTC/USDT", w, -1.0) for w in weeks]
    assert difference_p_value(cell, rest, n_boot=2000, seed=0) is None


def test_deterministic_for_seed() -> None:
    trades = _trades(FOUR, [0.3, 0.0, 0.0, 0.1], n=60)
    assert _run(trades, seed=5) == _run(trades, seed=5)
    assert [c.p_raw for c in _run(trades, seed=5).cells] != [
        c.p_raw for c in _run(trades, seed=6).cells
    ]


def test_to_json() -> None:
    (row,) = _run(_trades(FOUR[:1], [0.5], n=40)).to_json()
    assert row["trend"] == "RANGE"
    assert row["volatility"] == "HIGH_VOLATILITY"
    assert sorted(row) == [
        "group",
        "lower_bound_r",
        "mean_r",
        "p_holm",
        "p_raw",
        "significant",
        "trades",
        "trend",
        "volatility",
    ]


ROW = {
    "pair": "BTC/USDT",
    "closed": "2026-01-05T12:00:00+00:00",
    "r": 0.5,
    "regime": "TREND_UP",
    "volatility": "UNCERTAIN",
}


def test_cell_trades_reads_validate_rows() -> None:
    assert cell_trades([ROW]) == [CellTrade("BTC/USDT", MONDAY, 0.5, UP, RegimeLabel.UNCERTAIN)]


@pytest.mark.parametrize("key", sorted(ROW))
def test_cell_trades_rejects_missing_label(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        cell_trades([{k: v for k, v in ROW.items() if k != key}])


@pytest.mark.parametrize(
    "change",
    [
        {"regime": "UNKNOWN"},
        {"volatility": "CALM"},
        {"regime": "HIGH_VOLATILITY"},
        {"volatility": "RANGE"},
        {"closed": "2026-01-05T12:00:00"},
        {"r": float("nan")},
    ],
)
def test_cell_trades_rejects_bad_values(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        cell_trades([ROW | change])


@given(st.dictionaries(st.text(max_size=3), st.floats(0.0, 1.0), max_size=8))
def test_holm_adjusted_never_below_raw(p: dict[str, float]) -> None:
    adjusted = holm(p)
    assert adjusted.keys() == p.keys()
    assert all(p[k] <= adjusted[k] <= 1.0 for k in p)
    ordered = [adjusted[k] for k in sorted(p, key=lambda k: (p[k], k))]
    assert ordered == sorted(ordered)
