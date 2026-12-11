from datetime import UTC, datetime

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from trading_system.features.pipeline import FEATURE_COLUMNS, FEATURE_SET_VERSION, build_features

START = datetime(2025, 1, 1, tzinfo=UTC)


def ohlcv(n: int, freq: str, seed: int = 0, start: datetime = START) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame(
        {
            "date": pd.date_range(start, periods=n, freq=freq, tz="UTC"),
            "open": open_,
            "high": np.maximum(open_, close) * 1.003,
            "low": np.minimum(open_, close) * 0.997,
            "close": close,
            "volume": rng.uniform(10, 100, n),
        }
    )


def test_version_and_columns() -> None:
    assert FEATURE_SET_VERSION == "1.0.0"
    out = build_features(ohlcv(300, "1h"), ohlcv(80, "4h", 1))
    assert set(FEATURE_COLUMNS) <= set(out.columns)
    assert len(out) == 300


def test_4h_context_only_after_the_4h_candle_closes() -> None:
    h1 = ohlcv(48, "1h")
    h4 = ohlcv(12, "4h", 1)
    h4["close"] = np.arange(12, dtype=float) + 1000  # close of 4h candle i = 1000 + i
    out = build_features(h1, h4).set_index("date")
    # 1h candle 05:00 closes 06:00: the 4h candle 00:00 (closed 04:00) is visible, 04:00 not
    assert out.loc[pd.Timestamp("2025-01-01 05:00", tz="UTC"), "h4_close"] == 1000
    # 1h candle 07:00 closes 08:00 = the 04:00 4h candle's close
    assert out.loc[pd.Timestamp("2025-01-01 07:00", tz="UTC"), "h4_close"] == 1001
    # before any 4h candle has closed there is no context
    assert np.isnan(out.loc[pd.Timestamp("2025-01-01 02:00", tz="UTC"), "h4_close"])


def test_btc_return_z_uses_reference_series() -> None:
    h1, ref = ohlcv(800, "1h"), ohlcv(800, "1h", 5)
    ref.loc[799, "close"] = ref.loc[798, "close"] * 1.2  # +20% shock
    out = build_features(h1, ohlcv(210, "4h", 1), reference_1h=ref)
    assert out["ref_ret_z"].iloc[-1] > 3


@settings(max_examples=15, deadline=None)
@given(n=st.integers(min_value=250, max_value=400), extra=st.integers(min_value=1, max_value=30))
def test_pipeline_no_look_ahead(n: int, extra: int) -> None:
    full1, full4 = ohlcv(n + extra, "1h", 3), ohlcv((n + extra) // 4 + 2, "4h", 4)
    cut1 = full1.iloc[:n]
    cut4 = full4[full4["date"] < cut1["date"].iloc[-1]]
    a = build_features(cut1, cut4)[FEATURE_COLUMNS]
    b = build_features(full1, full4)[FEATURE_COLUMNS].iloc[:n]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
