from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from trading_system.evidence import Insufficient, TradeR, daily_r, expectancy_lower_bound, stats
from trading_system.evidence.stats import expectancy_difference_lower_bound, typical_year_drawdown

MONDAY = datetime(2026, 1, 5, 12, tzinfo=UTC)


def _weekly(values: list[float], per_week: int = 1) -> list[TradeR]:
    return [
        TradeR("BTC/USDT", MONDAY + timedelta(weeks=i), r)
        for i, r in enumerate(values)
        for _ in range(per_week)
    ]


def test_constant_r_bound_equals_value() -> None:
    bound = expectancy_lower_bound(_weekly([0.5] * 10, per_week=3), 0.95)
    assert bound == pytest.approx(0.5, abs=1e-12)


def test_zero_mean_bound_is_negative() -> None:
    trades = _weekly([1.0 if i % 2 else -1.0 for i in range(40)], per_week=2)
    assert expectancy_lower_bound(trades, 0.95) < 0


def test_seeded_is_deterministic() -> None:
    trades = _weekly([0.3, -0.2, 0.9, -1.0, 0.4, 0.1, -0.5, 1.2])
    a = expectancy_lower_bound(trades, 0.9, n_boot=500, seed=3)
    b = expectancy_lower_bound(trades, 0.9, n_boot=500, seed=3)
    assert a == b


def test_weeks_resampled_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    trades = [TradeR("A", MONDAY, 1.0)] * 50 + [TradeR("B", MONDAY + timedelta(weeks=1), -1.0)] * 50
    captured: list[np.ndarray] = []

    def fake_quantile(a: np.ndarray, q: float) -> float:
        captured.append(np.asarray(a))
        return 0.0

    monkeypatch.setattr(stats.np, "quantile", fake_quantile)
    expectancy_lower_bound(trades, 0.95, n_boot=200)
    assert set(np.round(captured[0], 12)) <= {-1.0, 0.0, 1.0}
    assert len(set(np.round(captured[0], 12))) == 3


def test_single_week_is_insufficient() -> None:
    trades = [TradeR("A", MONDAY + timedelta(days=d), 1.0) for d in range(5)]
    with pytest.raises(Insufficient):
        expectancy_lower_bound(trades, 0.95)
    with pytest.raises(Insufficient):
        expectancy_lower_bound([], 0.95)


def test_sunday_and_monday_are_different_weeks() -> None:
    sunday = datetime(2026, 1, 11, 23, tzinfo=UTC)
    trades = [TradeR("A", sunday, 1.0), TradeR("A", sunday + timedelta(hours=2), 1.0)]
    assert expectancy_lower_bound(trades, 0.95) == pytest.approx(1.0)


def test_daily_r_zero_fills() -> None:
    trades = [
        TradeR("A", datetime(2026, 1, 1, 3, tzinfo=UTC), 1.0),
        TradeR("B", datetime(2026, 1, 1, 20, tzinfo=UTC), 0.5),
        TradeR("A", datetime(2026, 1, 4, 1, tzinfo=UTC), -1.0),
    ]
    s = daily_r(trades, datetime(2026, 1, 1, 6, tzinfo=UTC), datetime(2026, 1, 5, 6, tzinfo=UTC))
    assert list(s.values) == [1.5, 0.0, 0.0, -1.0, 0.0]
    assert s.index[0].isoformat().startswith("2026-01-01")
    assert len(s) == 5


def test_difference_bound_of_identical_sides_is_zero() -> None:
    trades = _weekly([1.0, -1.0, 2.0, 0.5, -0.5] * 4, per_week=2)
    assert expectancy_difference_lower_bound(trades, trades, 0.99, n_boot=500) == 0.0


def test_difference_bound_shows_a_gain_and_is_deterministic() -> None:
    base = [t for i in range(20) for t in (_weekly([2.0] * 20)[i], _weekly([-1.0] * 20)[i])]
    kept = [t for t in base if t.r > 0]
    bound = expectancy_difference_lower_bound(kept, base, 0.99, n_boot=500, seed=[0, 5])
    assert bound == pytest.approx(1.5)  # every week: 2 against 0.5
    assert bound == expectancy_difference_lower_bound(kept, base, 0.99, n_boot=500, seed=[0, 5])
    assert expectancy_difference_lower_bound(base, kept, 0.99, n_boot=500) < 0


def test_difference_bound_insufficient() -> None:
    base = _weekly([1.0] * 100)
    for kept in ([], base[:1], base[:2]):  # none, one week, and two weeks often not drawn
        with pytest.raises(Insufficient):
            expectancy_difference_lower_bound(kept, base, 0.99, n_boot=500)


def _dips(months: int, dips: list[int]) -> tuple[list[datetime], list[float]]:
    """Monthly closes at equity 100; in the listed months it is 90, back at 100 a month later."""
    start = datetime(2024, 1, 1, tzinfo=UTC)
    closes = [start + timedelta(days=30 * m + 15) for m in range(months)]
    return closes, [90.0 if m in dips else 100.0 for m in range(months)]


def _typical(months: int, dips: list[int]) -> float:
    closes, equity = _dips(months, dips)
    start = datetime(2024, 1, 1, tzinfo=UTC)
    return typical_year_drawdown(closes, equity, 100.0, start, start + timedelta(days=30 * months))


def test_typical_year_drawdown_is_the_median_year() -> None:
    assert _typical(24, [3]) == 0.0  # only the first few 12-month windows contain the dip
    assert _typical(24, list(range(2, 24, 3))) == pytest.approx(0.10)  # every window has one


def test_typical_year_drawdown_under_a_year_is_the_plain_drawdown() -> None:
    assert _typical(6, [2]) == pytest.approx(0.10)
    assert _typical(6, []) == 0.0


def test_typical_year_drawdown_without_trades_is_zero() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    assert typical_year_drawdown([], [], 100.0, start, start + timedelta(days=900)) == 0.0


def test_typical_year_drawdown_window_opens_at_the_current_equity() -> None:
    """Equity falls from 100 to 80 at once, then to 72 every year: windows that open at 80
    measure 10% from there, not 28% from the old peak."""
    start = datetime(2024, 1, 1, tzinfo=UTC)
    closes = [start + timedelta(days=d) for d in range(5, 1500, 20)]
    equity = [72.0 if i % 9 == 8 else 80.0 for i in range(len(closes))]
    end = start + timedelta(days=1500)
    assert typical_year_drawdown(closes, equity, 100.0, start, end) == pytest.approx(0.10)


def test_typical_year_drawdown_includes_the_last_days() -> None:
    """393 days hold one 30-day step; the losses fall after the first 365 days."""
    start = datetime(2024, 1, 1, tzinfo=UTC)
    closes = [start + timedelta(days=d) for d in (10, 366, 390)]
    end = start + timedelta(days=393)
    got = typical_year_drawdown(closes, [100.0, 90.0, 80.0], 100.0, start, end)
    assert got == pytest.approx(0.10)  # median of 0 (first 365 days) and 0.20 (last 365)


def test_typical_year_drawdown_counts_a_loss_on_the_start_equity() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    got = typical_year_drawdown([start], [95.0], 100.0, start, start + timedelta(days=100))
    assert got == pytest.approx(0.05)
