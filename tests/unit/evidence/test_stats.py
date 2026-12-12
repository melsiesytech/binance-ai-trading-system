from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from trading_system.evidence import Insufficient, TradeR, daily_r, expectancy_lower_bound, stats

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
