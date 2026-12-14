import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h

from trading_system.features.state import build_state
from trading_system.features.state.registry import CONFIRMABLE_SCOPES, FEATURES
from trading_system.features.state.trend import ema_stack, ols_slope_r2, trend_age
from trading_system.features.state.volatility import garman_klass, parkinson, vol_state

ROOT = Path(__file__).resolve().parents[3]


def test_slope_and_r2_known_values() -> None:
    log_close = pd.Series(np.arange(200) * 0.001)
    slope, r2 = ols_slope_r2(log_close, 24)
    assert slope.iloc[:23].isna().all()
    assert slope.iloc[23:].tolist() == pytest.approx([0.001] * 177, abs=1e-12)
    assert r2.iloc[23:].tolist() == pytest.approx([1.0] * 177, abs=1e-12)


def test_r2_is_zero_for_flat_prices() -> None:
    slope, r2 = ols_slope_r2(pd.Series([np.log(100.0)] * 30), 24)
    assert slope.iloc[-1] == pytest.approx(0.0, abs=1e-15)
    assert r2.iloc[-1] == 0.0


def test_ema_stack_states() -> None:
    up = pd.Series(np.linspace(100, 300, 400))
    down = pd.Series(np.linspace(300, 100, 400))
    flat = pd.Series([100.0] * 400)
    assert ema_stack(up).iloc[:199].isna().all()
    assert ema_stack(up).iloc[-1] == 1.0
    assert ema_stack(down).iloc[-1] == -1.0
    assert ema_stack(flat).iloc[-1] == 0.0


def test_trend_age_counts_and_resets() -> None:
    stack = pd.Series([np.nan, np.nan, 1, 1, 1, 0, 0, -1, -1, 1], dtype=float)
    age = trend_age(stack)
    assert age.iloc[:2].isna().all()
    assert age.iloc[2:].tolist() == [1, 2, 3, 0, 0, 1, 2, 1]


def test_parkinson_and_gk_known_values() -> None:
    n = 40
    high = pd.Series([101.0] * n)
    low = pd.Series([100.0] * n)
    open_ = pd.Series([100.5] * n)
    ln = np.log(101.0 / 100.0)
    assert parkinson(high, low).iloc[-1] == pytest.approx(ln / np.sqrt(4 * np.log(2)))
    assert garman_klass(open_, high, low, open_).iloc[-1] == pytest.approx(np.sqrt(0.5) * ln)
    assert parkinson(high, low).iloc[:23].isna().all()


def test_garman_klass_is_never_negative() -> None:
    n = 30
    flat = pd.Series([100.0] * n)
    big_body = pd.Series([110.0] * n)  # ln(C/O) large, H == L: raw mean is negative
    assert garman_klass(flat, flat, flat, big_body).iloc[-1] == 0.0


def test_vol_state_thresholds() -> None:
    rank = pd.Series([0.2, 0.21, 0.8, 0.79, np.nan])
    out = vol_state(rank)
    assert out.iloc[:4].tolist() == [-1.0, 0.0, 1.0, 0.0]
    assert np.isnan(out.iloc[4])


def test_every_feature_documented() -> None:
    assert FEATURES
    for column, feature in FEATURES.items():
        assert column == feature.column and column.startswith("st_")
        assert feature.definition.strip() and feature.source.strip()
        assert feature.warmup > 0


def test_feature_docs_current() -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "scripts" / "build_feature_docs.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_build_state_refuses_unknown_and_research_only_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = synthetic_1h(300, 1)
    with pytest.raises(ValueError, match="unknown"):
        build_state(df, columns=["st_nope"])
    from trading_system.features.state import registry

    monkeypatch.setitem(
        registry.FEATURES,
        "st_test_universe",
        registry.FeatureDef("st_test_universe", "context", "universe", "1h", "test", "test", 1),
    )
    with pytest.raises(ValueError, match="research-only"):
        build_state(df, columns=["st_test_universe"])


def test_build_state_short_input_gives_nan_columns() -> None:
    df = synthetic_1h(23, 5)
    state = build_state(df)
    assert state.index.equals(df.index)
    for column, feature in FEATURES.items():
        if feature.scope in CONFIRMABLE_SCOPES and feature.warmup > len(df):
            assert state[column].isna().all(), column
    assert state["st_ema_stack_1d"].isna().all()  # no complete 1d candle yet: no raise
    assert state["st_adx14_1d"].isna().all()


def test_build_state_empty_columns_returns_input_unchanged() -> None:
    df = synthetic_1h(300, 6)
    state = build_state(df, columns=[])
    assert state.index.equals(df.index)
    assert state.columns.tolist() == df.columns.tolist()


def test_build_state_all_confirmable_by_default_and_subset() -> None:
    df = synthetic_1h(300, 2)
    full = build_state(df)
    expected = [c for c, f in FEATURES.items() if f.scope in CONFIRMABLE_SCOPES]
    assert set(expected) <= set(full.columns)
    assert full.index.equals(df.index)
    subset = build_state(df, columns=["st_slope_24", "st_atr_pct_4h"])
    assert [c for c in subset.columns if c.startswith("st_")] == ["st_slope_24", "st_atr_pct_4h"]
    pd.testing.assert_series_equal(subset["st_slope_24"], full["st_slope_24"])
    assert df.columns.tolist() == list(synthetic_1h(300, 2).columns)  # input untouched


def test_warmup_matches_first_valid_row() -> None:
    df = synthetic_1h(6000, 3)
    state = build_state(df)
    for column, feature in FEATURES.items():
        first = state[column].first_valid_index()
        assert first == feature.warmup - 1, (column, first, feature.warmup)


def test_sanity_ranges() -> None:
    state = build_state(synthetic_1h(6000, 4))
    assert state["st_r2_168"].dropna().between(0, 1).all()
    assert state["st_vol_state"].dropna().isin([-1, 0, 1]).all()
    assert state["st_ema_stack_sum"].dropna().between(-3, 3).all()
    assert (state["st_atr_pct_1h"].dropna() > 0).all()
    assert state["st_rv_pct_rank"].dropna().between(0, 1).all()
    assert (state["st_trend_age_1h"].dropna() >= 0).all()
