import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trading_system.features import indicators as ind


def s(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype="float64")


def test_ema_known_values() -> None:
    out = ind.ema(s([1, 2, 3]), 2)
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(5 / 3)
    assert out[2] == pytest.approx(5 / 3 + 2 / 3 * (3 - 5 / 3))


def test_rsi_extremes_and_warmup() -> None:
    up = ind.rsi(s(list(range(1, 40))), 14)
    assert up[:14].isna().all()
    assert up[14:].eq(100).all()
    down = ind.rsi(s(list(range(40, 1, -1))), 14)
    assert down[14:].eq(0).all()


def test_atr_constant_range() -> None:
    n = 30
    high, low, close = s([11.0] * n), s([9.0] * n), s([10.0] * n)
    out = ind.atr(high, low, close, 14)
    assert out[:13].isna().all()
    assert out[13:].round(12).eq(2.0).all()


def test_adx_strong_trend_is_high_and_flat_is_low() -> None:
    n = 120
    close = s([100 + i for i in range(n)])
    trend = ind.adx(close + 0.5, close - 0.5, close, 14)
    assert trend.iloc[-1] > 50
    rng = np.random.default_rng(1)
    noise = s(list(100 + rng.normal(0, 0.3, n)))
    flat = ind.adx(noise + 0.5, noise - 0.5, noise, 14)
    assert flat.iloc[-1] < 25


def test_bollinger_constant_series() -> None:
    mid, upper, lower = ind.bollinger(s([5.0] * 25), 20, 2.0)
    assert mid[19] == 5.0 and upper[19] == 5.0 and lower[19] == 5.0
    assert np.isnan(mid[18])


def test_donchian_excludes_current_candle() -> None:
    high = s([1, 2, 3, 10])
    assert ind.donchian_high(high, 3).tolist()[3] == 3
    assert np.isnan(ind.donchian_high(high, 3)[2])
    low = s([5, 4, 3, 1])
    assert ind.donchian_low(low, 3)[3] == 3


def test_percentile_rank() -> None:
    out = ind.rolling_percentile(s([1, 2, 3, 4, 2]), 4)
    assert np.isnan(out[2])
    assert out[3] == 1.0  # 4 is the largest of 1..4
    assert out[4] == pytest.approx(0.5)  # 2 is <= two of [2,3,4,2]


COLUMNS = st.lists(
    st.floats(min_value=1, max_value=1000, allow_nan=False), min_size=40, max_size=80
)


@settings(max_examples=60, deadline=None)
@given(
    values=COLUMNS, extra=st.lists(st.floats(min_value=1, max_value=1000), min_size=1, max_size=10)
)
def test_no_look_ahead_every_indicator(values: list[float], extra: list[float]) -> None:
    base, longer = s(values), s(values + extra)
    k = len(values)

    def check(f: object) -> None:
        a = f(base)  # type: ignore[operator]
        b = f(longer)[:k]  # type: ignore[operator]
        pd.testing.assert_series_equal(a, b, check_names=False)

    check(lambda x: ind.ema(x, 10))
    check(lambda x: ind.rsi(x, 14))
    check(lambda x: ind.atr(x * 1.01, x * 0.99, x, 14))
    check(lambda x: ind.adx(x * 1.01, x * 0.99, x, 14))
    check(lambda x: ind.bollinger(x, 20, 2.0)[1])
    check(lambda x: ind.donchian_high(x, 20))
    check(lambda x: ind.donchian_low(x, 20))
    check(lambda x: ind.rolling_percentile(x, 20))
    check(lambda x: ind.sma(x, 20))
    check(lambda x: ind.rolling_median(x, 20))
