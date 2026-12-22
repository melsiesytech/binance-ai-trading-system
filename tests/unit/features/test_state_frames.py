from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h

from trading_system.features.state.frames import align, resample
from trading_system.integrations.freqtrade.pipeline import resample_4h


def test_resample_4h_matches_pipeline() -> None:
    df = synthetic_1h(500, 1, start="2024-01-01 01:00")
    ours = resample(df, 4)[["date", "open", "high", "low", "close", "volume"]]
    pd.testing.assert_frame_equal(ours, resample_4h(df))


def test_resample_sums_taker_columns_and_skips_when_absent() -> None:
    df = synthetic_1h(48, 2)
    out = resample(df, 24)
    assert out["quote_volume"].iloc[0] == pytest.approx(df["quote_volume"].iloc[:24].sum())
    assert out["taker_buy_base"].iloc[1] == pytest.approx(df["taker_buy_base"].iloc[24:].sum())
    assert "quote_volume" not in resample(synthetic_1h(48, 2, taker=False), 24).columns


def test_resample_drops_incomplete_buckets() -> None:
    df = synthetic_1h(24 * 3, 3)
    df = df.drop(index=df.index[30]).reset_index(drop=True)  # 1d bucket 2 has 23 candles
    out = resample(df, 24)
    assert list(out["date"]) == [
        pd.Timestamp("2024-01-01", tz="UTC"),
        pd.Timestamp("2024-01-03", tz="UTC"),
    ]


def test_resample_rejects_unsupported_hours() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        resample(synthetic_1h(48, 4), 8)


def test_align_visible_only_after_close() -> None:
    df = synthetic_1h(72, 5)
    for hours in (4, 24):
        tf = resample(df, hours)
        tf["v"] = np.arange(len(tf), dtype=float)
        out = align(df, tf, hours, ["v"])
        assert out.index.equals(df.index)
        first_visible = out["v"].first_valid_index()
        assert first_visible == hours - 1  # row opening at hours-1 closes at hours
        assert df["date"].iloc[first_visible] == df["date"].iloc[0] + timedelta(hours=hours - 1)
        assert out["v"].iloc[hours - 1] == 0.0
        assert out["v"].iloc[2 * hours - 1] == 1.0
        assert out["v"].iloc[2 * hours - 2] == 0.0


def test_align_keeps_input_row_order_and_index() -> None:
    df = synthetic_1h(48, 6)
    df.index = df.index + 10
    tf = resample(df, 4)
    tf["v"] = tf["close"]
    out = align(df, tf, 4, ["v"])
    assert out.index.equals(df.index)
    assert out["v"].iloc[3] == tf["close"].iloc[0]
