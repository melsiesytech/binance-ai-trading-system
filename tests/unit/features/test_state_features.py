import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h

from trading_system.features.state import build_state
from trading_system.features.state.liquidity import (
    amihud,
    capture_features,
    corwin_schultz,
    cs_spread_30d,
)
from trading_system.features.state.momentum import acceleration, log_return, rsi_divergence
from trading_system.features.state.registry import CONFIRMABLE_SCOPES, FEATURES
from trading_system.features.state.structure import (
    hh_hl_state,
    range_position,
    support_resistance,
    swing_levels,
)
from trading_system.features.state.trend import ema_stack, ols_slope_r2, trend_age
from trading_system.features.state.volatility import garman_klass, parkinson, vol_state
from trading_system.features.state.volume import (
    rel_volume_hod,
    taker_features,
    updown_ratio,
    volume_profile,
)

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
    state = build_state(df, reference_1h=synthetic_1h(6000, 103))
    for column, feature in FEATURES.items():
        if feature.scope not in CONFIRMABLE_SCOPES:
            continue  # research_data columns are not reachable through build_state
        first = state[column].first_valid_index()
        if feature.data_dependent:  # also needs a swing/level to exist: warmup is a lower bound
            assert first is not None and first >= feature.warmup - 1, (column, first)
        else:
            assert first == feature.warmup - 1, (column, first, feature.warmup)


def test_sanity_ranges() -> None:
    state = build_state(synthetic_1h(6000, 4))
    assert state["st_r2_168"].dropna().between(0, 1).all()
    assert state["st_vol_state"].dropna().isin([-1, 0, 1]).all()
    assert state["st_ema_stack_sum"].dropna().between(-3, 3).all()
    assert (state["st_atr_pct_1h"].dropna() > 0).all()
    assert state["st_rv_pct_rank"].dropna().between(0, 1).all()
    assert (state["st_trend_age_1h"].dropna() >= 0).all()


# --- structure --------------------------------------------------------------------------


def _zigzag(knots: list[tuple[int, float]], n: int) -> pd.Series:
    xs, ys = zip(*knots, strict=True)
    return pd.Series(np.interp(np.arange(n), xs, ys))


def test_swing_confirmed_only_after_k_candles() -> None:
    high = pd.Series([1.0, 2, 3, 4, 5, 10, 6, 5, 4, 3, 2, 1])
    low = pd.Series([10.0, 9, 8, 7, 6, 1, 6, 7, 8, 9, 10, 11])
    sw = swing_levels(high, low)
    assert sw["high"].iloc[:7].isna().all()  # the peak is candle 5: visible from row 7
    assert sw["high"].iloc[7:].tolist() == [10.0] * 5
    assert sw["low"].iloc[:7].isna().all()
    assert sw["low"].iloc[7:].tolist() == [1.0] * 5


def test_swing_requires_strictly_higher_than_neighbours() -> None:
    high = pd.Series([1.0, 2, 5, 5, 3, 2, 1])  # a plateau: not strictly above
    sw = swing_levels(high, high)
    assert sw["high"].isna().all()


def test_hh_hl_state() -> None:
    n = 15
    knots = [(0, 8.0), (2, 10.0), (5, 4.0), (7, 12.0), (10, 6.0), (12, 14.0), (14, 12.0)]
    up = _zigzag(knots, n)
    assert hh_hl_state(up, up).iloc[-1] == 1.0  # highs 10, 12 and lows 4, 6 both rising
    assert hh_hl_state(up, up).iloc[:12].isna().all()  # needs two confirmed lows: row 12
    down = 20.0 - up
    assert hh_hl_state(down, down).iloc[-1] == -1.0
    assert hh_hl_state(up, down).iloc[-1] == 0.0  # highs rising, lows falling


def test_support_distance_and_touches() -> None:
    n = 21
    low = pd.Series([95.0] * n)
    low[5], low[10] = 90.0, 90.2
    high = pd.Series([105.0] * n)
    high[7] = 110.0
    close = pd.Series([100.0] * n)
    atr = pd.Series([2.0] * n)
    out = support_resistance(high, low, close, atr)
    assert out["support_dist"].iloc[:7].isna().all()  # the first low is confirmed on row 7
    assert out["support_dist"].iloc[7] == pytest.approx(5.0)
    assert out["touches"].iloc[7] == 1.0
    assert out["resistance_dist"].iloc[:9].isna().all()  # the high is confirmed on row 9
    assert out["resistance_dist"].iloc[9] == pytest.approx(5.0)
    assert out["support_dist"].iloc[20] == pytest.approx((100 - 90.2) / 2.0)  # nearest below
    assert out["touches"].iloc[20] == 2.0  # 90.0 and 90.2 are within 0.5 ATR of 90.2
    assert out["resistance_dist"].iloc[20] == pytest.approx(5.0)


def test_support_ignores_swings_older_than_200_candles() -> None:
    n = 260
    low = pd.Series([95.0] * n)
    low[5] = 90.0
    out = support_resistance(
        pd.Series([105.0] * n), low, pd.Series([100.0] * n), pd.Series([2.0] * n)
    )
    assert out["support_dist"].iloc[204] == pytest.approx(5.0)  # candle 5 is in rows 5..204
    assert np.isnan(out["support_dist"].iloc[205])


def test_range_position_flat_is_half() -> None:
    flat = pd.Series([100.0] * 30)
    assert range_position(flat, flat, flat).iloc[19:].tolist() == [0.5] * 11
    assert range_position(flat, flat, flat).iloc[:19].isna().all()
    high, low, close = pd.Series([10.0] * 25), pd.Series([0.0] * 25), pd.Series([2.5] * 25)
    assert range_position(high, low, close).iloc[-1] == pytest.approx(0.25)


# --- momentum ---------------------------------------------------------------------------


def test_returns_known_values() -> None:
    close = pd.Series([1.0, 2.0, 4.0, 8.0])
    assert log_return(close, 1).iloc[1:].tolist() == pytest.approx([np.log(2)] * 3)
    assert log_return(close, 2).iloc[2:].tolist() == pytest.approx([np.log(4)] * 2)
    assert log_return(close, 2).iloc[:2].isna().all()
    ret24 = pd.Series(np.arange(60, dtype=float))
    accel = acceleration(ret24)
    assert accel.iloc[:24].isna().all()
    assert accel.iloc[24:].tolist() == [24.0] * 36


def test_rsi_divergence_signs() -> None:
    close = pd.Series([10.0] * 27)
    rsi = pd.Series([50.0] * 27)
    close[0], rsi[0] = 10.0, 40.0
    close[24], rsi[24] = 9.0, 60.0  # lower close, higher RSI: bullish
    close[1], rsi[1] = 10.0, 50.0
    close[25], rsi[25] = 11.0, 30.0  # higher close, lower RSI: bearish
    div = rsi_divergence(close, rsi)
    assert div.iloc[:24].isna().all()
    assert div.iloc[24] == 1.0
    assert div.iloc[25] == -1.0
    assert div.iloc[26] == 0.0


# --- volume -----------------------------------------------------------------------------


def _hourly(volume: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=len(volume), freq="1h", tz="UTC")}
    ).assign(volume=volume)


def test_rel_volume_excludes_current_hour() -> None:
    volume = [10.0] * (22 * 24)
    for day in range(22):
        volume[day * 24 + 5] = float(day + 1)  # 05:00 volume of day d is d + 1
    volume[21 * 24 + 5] = 100.0
    df = _hourly(volume)
    out = rel_volume_hod(df["date"], df["volume"])
    assert out.iloc[:480].isna().all()  # needs 20 earlier days
    assert out.iloc[20 * 24 + 5] == pytest.approx(21.0 / np.median(np.arange(1, 21)))
    median = np.median(np.arange(2, 22))  # days 1..20 before day 21
    assert out.iloc[21 * 24 + 5] == pytest.approx(100.0 / median)
    volume[21 * 24 + 5] = 1000.0  # the current candle does not move its own baseline
    again = rel_volume_hod(df["date"], pd.Series(volume))
    assert again.iloc[21 * 24 + 5] == pytest.approx(1000.0 / median)


def test_rel_volume_needs_consecutive_days() -> None:
    df = _hourly([10.0] * (30 * 24))
    df = df.drop(index=range(5 * 24, 6 * 24)).reset_index(drop=True)  # 2024-01-06 is missing
    out = rel_volume_hod(df["date"], df["volume"])
    first = out.first_valid_index()
    assert first is not None
    # a window reaching back over the missing day is refused: first valid is 20 days after it
    assert df["date"].iloc[first] == pd.Timestamp("2024-01-27", tz="UTC")


def test_updown_ratio_known_and_zero_denominator_nan() -> None:
    n = 30
    open_ = pd.Series([100.0] * n)
    close = pd.Series([101.0] * n)
    volume = pd.Series([2.0] * n)
    assert updown_ratio(open_, close, volume).isna().all()  # no down candle: denominator 0
    close[10:] = 99.0  # from row 10 down candles
    out = updown_ratio(open_, close, volume)
    assert out.iloc[:23].isna().all()
    assert out.iloc[23] == pytest.approx((10 * 2.0) / (14 * 2.0))  # rows 0..9 up, 10..23 down
    assert out.iloc[29] == pytest.approx((4 * 2.0) / (20 * 2.0))  # rows 6..9 up, 10..29 down


def _profile_prices(last_price: float) -> pd.Series:
    prices = [100.0, 124.0] + [110.5] * 100 + [111.5] * 50 + [112.5] * 16
    assert len(prices) == 168
    prices[-1] = last_price  # the current candle
    return pd.Series(prices)


def test_volume_profile_known_window() -> None:
    # 24 bins of width 1 over [100, 124]; volume 1 per candle (high = low = close = price).
    # Bin 10 holds ~100 candles (the POC, centre 110.5), bin 11 holds ~50. 70% of 168 = 117.6,
    # so the value area is bins 10..11 (bin 11 is the larger neighbour of the POC).
    atr = pd.Series([2.0] * 168)
    cases = [(110.5, 0.0, 1.0), (111.5, 0.5, 1.0), (112.5, 1.0, 0.0)]
    for last, poc_dist, in_area in cases:
        p = _profile_prices(last)
        out = volume_profile(p, p, p, pd.Series([1.0] * 168), atr)
        assert out["poc_dist"].iloc[:167].isna().all()
        assert out["poc_dist"].iloc[167] == pytest.approx(poc_dist)
        assert out["in_value_area"].iloc[167] == in_area


def test_volume_profile_poc_is_lowest_on_ties_and_flat_window() -> None:
    one, volume = pd.Series([1.0] * 168), pd.Series([1.0] * 168)
    flat = pd.Series([50.0] * 168)
    out = volume_profile(flat, flat, flat, volume, one)
    assert out["poc_dist"].iloc[167] == pytest.approx(0.0)
    assert out["in_value_area"].iloc[167] == 1.0
    tie = pd.Series([100.0] * 72 + [112.0] * 72 + [124.0] * 24)  # bins 0 and 12 tie at 72
    res = volume_profile(tie, tie, tie, volume, one)
    assert res["poc_dist"].iloc[167] == pytest.approx(124.0 - 100.5)  # POC = bin 0 centre


def test_taker_share_requires_column() -> None:
    df = synthetic_1h(60, 1, taker=False)
    with pytest.raises(ValueError, match="taker_buy_base"):
        taker_features(df)


def test_taker_share_known_values() -> None:
    df = _hourly([10.0] * 30).assign(taker_buy_base=[4.0] * 30)
    out = taker_features(df)
    assert list(out.columns) == ["st_taker_buy_share_1h", "st_taker_buy_share_24"]
    assert out["st_taker_buy_share_1h"].tolist() == pytest.approx([0.4] * 30)
    assert out["st_taker_buy_share_24"].iloc[:23].isna().all()
    assert out["st_taker_buy_share_24"].iloc[23:].tolist() == pytest.approx([0.4] * 7)
    zero = _hourly([0.0] * 30).assign(taker_buy_base=[0.0] * 30)
    assert taker_features(zero)["st_taker_buy_share_1h"].isna().all()


# --- liquidity --------------------------------------------------------------------------


def test_corwin_schultz_30d_mean_visible_after_day_closes() -> None:
    n = 40 * 24
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"),
            "open": 100.0,
            "high": 100.5,
            "low": 99.5,
            "close": 100.0,
            "volume": 1.0,
        }
    )
    out = cs_spread_30d(df)
    # identical days: CS of (100.5, 99.5) pairs is 0.0100 (the Phase 9 known value)
    assert out.iloc[: 31 * 24 - 1].isna().all()  # 30 spreads need 31 complete days
    assert out.iloc[31 * 24 - 1] == pytest.approx(0.0100, abs=1e-9)
    assert out.iloc[-1] == pytest.approx(0.0100, abs=1e-9)


def test_corwin_schultz_moved_unchanged() -> None:
    daily = pd.DataFrame(
        {"high": [100.5, 100.5], "low": [99.5, 99.5]},
        index=pd.DatetimeIndex(["2025-06-02", "2025-06-03"], tz="UTC"),
    )
    assert corwin_schultz(daily).iloc[0] == pytest.approx(0.0100, abs=1e-9)


def test_amihud_known_value() -> None:
    n = 40
    close = pd.Series([100.0 if i % 2 == 0 else 110.0 for i in range(n)])
    volume = pd.Series([2.0] * n)
    out = amihud(close, volume)
    assert out.iloc[:24].isna().all()
    # rows 1..24: 12 up-moves into 110 and 12 down-moves into 100, |ln 1.1| each
    expected = np.log(1.1) * (12 / (110.0 * 2.0) + 12 / (100.0 * 2.0)) / 24 * 1e6
    assert out.iloc[24] == pytest.approx(expected)
    zero_volume = volume.copy()
    zero_volume.iloc[10] = 0.0
    assert np.isnan(amihud(close, zero_volume).iloc[24])  # no invented value for a dead hour


def _capture(
    df: pd.DataFrame, spreads: dict[int, list[float]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, depth = [], []
    for candle, values in spreads.items():
        for k, spread in enumerate(values):
            minute = df["date"].iloc[candle] + pd.Timedelta(minutes=k)
            rows.append(
                {
                    "minute": minute,
                    "spread_bps_mean": spread,
                    "known_at": minute + pd.Timedelta(minutes=1),
                }
            )
            depth.append(
                {
                    "minute": minute,
                    "bid_depth_0_5pct_usdt": 100.0 + k,
                    "ask_depth_0_5pct_usdt": 50.0,
                    "known_at": minute + pd.Timedelta(seconds=30),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(depth)


def test_capture_features_hour_mean_and_nan_without_minutes() -> None:
    df = _hourly([1.0] * 4)
    book, depth = _capture(df, {0: [2.0, 4.0], 2: [10.0]})
    out = capture_features(df, book, depth)
    assert list(out.columns) == ["st_cap_spread_bps", "st_cap_depth_usdt"]
    assert out["st_cap_spread_bps"].iloc[0] == pytest.approx(3.0)
    assert out["st_cap_depth_usdt"].iloc[0] == pytest.approx((150.0 + 151.0) / 2)
    assert out["st_cap_spread_bps"].iloc[2] == pytest.approx(10.0)
    assert out["st_cap_spread_bps"].iloc[[1, 3]].isna().all()
    assert out["st_cap_depth_usdt"].iloc[[1, 3]].isna().all()


def test_capture_features_ignores_minutes_known_after_the_candle_closes() -> None:
    df = _hourly([1.0] * 2)
    book, depth = _capture(df, {0: [2.0, 4.0]})
    book.loc[1, "known_at"] = df["date"].iloc[0] + pd.Timedelta(hours=1, minutes=5)  # late
    depth.loc[1, "known_at"] = df["date"].iloc[0] + pd.Timedelta(hours=1, minutes=5)
    out = capture_features(df, book, depth)
    assert out["st_cap_spread_bps"].iloc[0] == pytest.approx(2.0)
    assert out["st_cap_depth_usdt"].iloc[0] == pytest.approx(150.0)
    empty = capture_features(df, book.iloc[:0], depth.iloc[:0])
    assert empty["st_cap_spread_bps"].isna().all()


# --- integration ------------------------------------------------------------------------


def test_build_state_includes_new_families_and_keeps_research_data_out() -> None:
    df = synthetic_1h(1500, 9)
    state = build_state(df, columns=["st_ret_24", "st_quote_vol_24h", "st_swing_high_1h"])
    assert state["st_ret_24"].iloc[24] == pytest.approx(
        np.log(df["close"].iloc[24] / df["close"].iloc[0])
    )
    assert state["st_quote_vol_24h"].iloc[23] == pytest.approx(
        float((df["close"] * df["volume"]).iloc[:24].sum())
    )
    for column in ("st_taker_buy_share_24", "st_cap_spread_bps"):
        assert FEATURES[column].scope == "research_data"
        with pytest.raises(ValueError, match="research-only"):
            build_state(df, columns=[column])
    assert {"st_ret_720", "st_rsi14_1d", "st_vp_poc_dist_atr", "st_amihud_24"} <= set(FEATURES)
