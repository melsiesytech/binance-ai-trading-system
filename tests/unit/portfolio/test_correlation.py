"""Pair correlation for the CORRELATED_EXPOSURE check: closed candles only, fail closed."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd

from trading_system.portfolio.correlation import pair_correlations

START = datetime(2026, 1, 1, tzinfo=UTC)


def frame(log_returns: np.ndarray, start: datetime = START) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(log_returns))
    return pd.DataFrame(
        {"date": pd.date_range(start, periods=len(close), freq="1h", tz="UTC"), "close": close}
    )


R = np.random.default_rng(3).normal(0, 0.01, 1000)
AT = START + timedelta(hours=999)


def test_identical_and_inverted_series() -> None:
    frames = {"A/USDT": frame(R), "B/USDT": frame(R), "C/USDT": frame(-R)}
    out = pair_correlations(frames.get, "A/USDT", ["B/USDT", "C/USDT"], AT)
    assert out == {"B/USDT": Decimal("1.000000"), "C/USDT": Decimal("-1.000000")}


def test_independent_series_are_near_zero() -> None:
    other = np.random.default_rng(9).normal(0, 0.01, 1000)
    frames = {"A/USDT": frame(R), "B/USDT": frame(other)}
    (value,) = pair_correlations(frames.get, "A/USDT", ["B/USDT"], AT).values()
    assert abs(value) < Decimal("0.15")


def test_short_or_missing_history_fails_closed() -> None:
    frames = {
        "A/USDT": frame(R),
        "B/USDT": frame(R[:100], start=AT - timedelta(hours=99)),  # 100 common candles
    }
    out = pair_correlations(frames.get, "A/USDT", ["B/USDT", "X/USDT"], AT)
    assert out == {"B/USDT": Decimal(1), "X/USDT": Decimal(1)}
    assert pair_correlations(lambda p: None, "A/USDT", ["B/USDT"], AT) == {"B/USDT": Decimal(1)}


def test_flat_series_fails_closed() -> None:
    frames = {"A/USDT": frame(R), "B/USDT": frame(np.zeros(1000))}
    assert pair_correlations(frames.get, "A/USDT", ["B/USDT"], AT) == {"B/USDT": Decimal(1)}


def test_later_candles_do_not_change_the_value() -> None:
    later = np.concatenate([R, -np.abs(R[:200]) * 5])
    a = {"A/USDT": frame(R), "B/USDT": frame(R * 0.5 + np.roll(R, 1))}
    b = {
        "A/USDT": frame(later),
        "B/USDT": frame(np.concatenate([R * 0.5 + np.roll(R, 1), R[:200]])),
    }
    assert pair_correlations(a.get, "A/USDT", ["B/USDT"], AT) == pair_correlations(
        b.get, "A/USDT", ["B/USDT"], AT
    )


def test_only_the_last_window_counts() -> None:
    noise = np.random.default_rng(5).normal(0, 0.01, 1000)
    mixed = np.concatenate([noise[:280], R[280:]])  # equal to A only in the last 720
    frames = {"A/USDT": frame(R), "B/USDT": frame(mixed)}
    assert pair_correlations(frames.get, "A/USDT", ["B/USDT"], AT) == {
        "B/USDT": Decimal("1.000000")
    }
