from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from trading_system.features.pipeline import build_features
from trading_system.intelligence.regime.rules import RegimeConfig, classify
from trading_system.models.inputs import MODEL_FEATURES, model_inputs


def _row(**changes: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "atr_pct": 0.01,
        "vol_rank": 0.5,
        "rsi14": np.float64(55.0),
        "ret_z": -0.2,
        "ref_ret_z": 0.1,
        "h4_adx14": 25,
        "h4_ema50_slope": 0.002,
        "h4_ema50": 110.0,
        "h4_ema200": 100.0,
        "volume": 30.0,
        "vol_median20": 20.0,
        "regime_confidence": 0.8,
    }
    return row | changes


def test_model_inputs_derived_values() -> None:
    values = model_inputs(_row(), ["h4_ema_sep", "rel_volume", "rsi14", "h4_adx14"])
    assert values == pytest.approx([0.1, 1.5, 55.0, 25.0])
    assert values is not None and all(type(v) is float for v in values)
    assert model_inputs(pd.Series(_row()), list(MODEL_FEATURES)) is not None


@pytest.mark.parametrize(
    "bad", [math.nan, math.inf, None, "1.0", True, np.bool_(True), pd.NA, 10**400]
)
def test_model_inputs_nan_is_none(bad: Any) -> None:
    assert model_inputs(_row(rsi14=bad), ["atr_pct", "rsi14"]) is None
    assert model_inputs(_row(volume=bad), ["rel_volume"]) is None


def test_missing_input_and_zero_denominator_are_none() -> None:
    row = _row()
    del row["h4_ema200"]
    assert model_inputs(row, ["h4_ema_sep"]) is None
    assert model_inputs(_row(h4_ema200=0.0), ["h4_ema_sep"]) is None
    assert model_inputs(_row(vol_median20=0.0), ["rel_volume"]) is None
    assert model_inputs(_row(vol_median20=np.float64(0.0)), ["rel_volume"]) is None


def test_unknown_feature_is_none() -> None:
    assert model_inputs(_row(close=1.0), ["atr_pct", "close"]) is None


def test_model_features_come_from_the_classified_frame() -> None:
    n = 48
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC"),
            "open": 1.0,
            "high": 1.1,
            "low": 0.9,
            "close": 1.0,
            "volume": 5.0,
        }
    )
    cfg = RegimeConfig(
        min_confidence=0.5,
        trend_adx_min=25,
        range_adx_max=20,
        trend_ema_separation_full=0.02,
        stress_ref_return_z=4,
        stress_own_return_z=5,
        min_quote_volume_24h=0,
        vol_rank_window=24,
        vol_high_above=0.7,
    )
    four = frame.iloc[::4].reset_index(drop=True)
    columns = set(classify(build_features(frame, four, frame), cfg).columns)
    sources = set(MODEL_FEATURES) - {"h4_ema_sep", "rel_volume"}
    assert sources | {"h4_ema50", "h4_ema200", "volume", "vol_median20"} <= columns
