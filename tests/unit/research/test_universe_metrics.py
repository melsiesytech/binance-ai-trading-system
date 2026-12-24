from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from trading_system.research.config import UniverseConfig, load_research_data_config
from trading_system.research.universe.metrics import (
    PairHistory,
    PairMetrics,
    StopFn,
    corwin_schultz,
    daily_from_hourly,
    daily_quote_volume,
    eligibility,
    library_stop_distances,
    listed_since,
    median_daily_quote_volume,
    pair_metrics,
    round_trip_cost,
)
from trading_system.strategies.base import MAX_STOP_DISTANCE
from trading_system.strategies.registry import RegistryItem, load_registry

ROOT = Path(__file__).resolve().parents[3]
AS_OF = datetime(2025, 6, 2, tzinfo=UTC)  # a Monday, 00:00 UTC
H = timedelta(hours=1)


def _shipped() -> UniverseConfig:
    return load_research_data_config(ROOT / "config" / "research" / "data.yaml").universe


def _cfg() -> UniverseConfig:
    """The shipped values with a 10% cost cap, so the cost criterion stays tested (D-99)."""
    return _shipped().model_copy(update={"max_cost_to_stop": Decimal("0.10")})


def _k1h(
    start: datetime,
    hours: int,
    *,
    quote_volume: float = 1e6,
    skip: set[int] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Hourly candles from ``start``; a mild random walk with a 1% high-low range."""
    rng = np.random.default_rng(seed)
    idx = [i for i in range(hours) if i not in (skip or set())]
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, hours)))[idx]
    opens = pd.to_datetime([start + i * H for i in idx], utc=True).astype("datetime64[ns, UTC]")
    df = pd.DataFrame({"open_time": opens})
    df["close_time"] = df["open_time"] + pd.Timedelta(hours=1)
    df["known_at"] = df["close_time"]
    df["open"] = close
    df["high"] = close * 1.005
    df["low"] = close * 0.995
    df["close"] = close
    df["volume"] = quote_volume / close
    df["quote_volume"] = quote_volume
    df["trades"] = 100
    df["taker_buy_base"] = df["volume"] / 2
    df["taker_buy_quote"] = quote_volume / 2
    return df


def _daily(rows: list[tuple[float, float]], start: datetime = AS_OF) -> pd.DataFrame:
    days = pd.DatetimeIndex([start + timedelta(days=i) for i in range(len(rows))])
    return pd.DataFrame(
        {
            "high": [h for h, _ in rows],
            "low": [lo for _, lo in rows],
            "quote_volume": 1.0,
            "known_at": days + pd.Timedelta(days=1),
        },
        index=days,
    )


def _metrics(**kw: object) -> PairMetrics:
    base: dict[str, object] = {
        "symbol": "ABCUSDT",
        "median_quote_volume": 30e6,
        "listed_days": 1000,
        "spread": 0.0002,
        "spread_source": "corwin_schultz",
        "cost": 0.0032,
        "stop_distance": 0.05,
        "cost_to_stop": 0.064,
        "missing_share": 0.0,
        "max_gap_hours": 0.0,
    }
    return PairMetrics(**(base | kw))  # type: ignore[arg-type]


def _constant_stops(value: float) -> StopFn:
    def fn(k1h: pd.DataFrame) -> pd.Series:
        return pd.Series(value, index=pd.DatetimeIndex(k1h["known_at"]))

    return fn


# --- Corwin-Schultz ---------------------------------------------------------------------


def test_cs_known_value() -> None:
    s = corwin_schultz(_daily([(100.5, 99.5), (100.5, 99.5)]))
    assert len(s) == 1
    assert s.index[0] == AS_OF + timedelta(days=1)  # assigned to day t+1
    assert s.iloc[0] == pytest.approx(0.0100, abs=1e-9)


def test_corwin_schultz_moved_unchanged() -> None:
    from trading_system.features.state import liquidity
    from trading_system.research.universe import metrics

    assert metrics.corwin_schultz is liquidity.corwin_schultz
    s = liquidity.corwin_schultz(_daily([(100.5, 99.5), (100.5, 99.5)]))
    assert s.iloc[0] == pytest.approx(0.0100, abs=1e-9)


def test_cs_negative_clipped_to_zero() -> None:
    s = corwin_schultz(_daily([(101.0, 99.0), (102.0, 100.0)]))
    assert s.tolist() == [0.0]


def test_cs_flat_days_zero() -> None:
    s = corwin_schultz(_daily([(100.0, 100.0), (100.0, 100.0), (100.0, 100.0)]))
    assert s.tolist() == [0.0, 0.0]


def test_cs_skips_non_consecutive_days() -> None:
    daily = _daily([(100.5, 99.5), (100.5, 99.5), (100.5, 99.5)])
    daily = daily.drop(daily.index[1])
    assert corwin_schultz(daily).empty


# --- daily bars and volume --------------------------------------------------------------


def test_daily_drops_incomplete_days() -> None:
    k = _k1h(AS_OF, 24 * 3, skip={30})  # day 2 has 23 candles
    k = pd.concat([k, _k1h(AS_OF + timedelta(days=3), 5)])  # day 4 is partial
    daily = daily_from_hourly(k)
    assert list(daily.index) == [AS_OF, AS_OF + timedelta(days=2)]
    assert daily["quote_volume"].iloc[0] == pytest.approx(24e6)
    assert daily["known_at"].iloc[0] == AS_OF + timedelta(days=1)
    first = k[k["open_time"] < AS_OF + timedelta(days=1)]
    assert daily["high"].iloc[0] == first["high"].max()
    assert daily["low"].iloc[0] == first["low"].min()


def test_median_volume_uses_only_days_before_as_of() -> None:
    start = AS_OF - timedelta(days=40)
    k = _k1h(start, 24 * 40, quote_volume=1e6)
    huge = _k1h(AS_OF, 24, quote_volume=1e12)
    before = median_daily_quote_volume(daily_quote_volume(k), AS_OF, 30)
    after = median_daily_quote_volume(daily_quote_volume(pd.concat([k, huge])), AS_OF, 30)
    assert before == after == pytest.approx(24e6)


def test_median_volume_none_without_days() -> None:
    k = _k1h(AS_OF, 48)
    assert median_daily_quote_volume(daily_quote_volume(k), AS_OF, 30) is None


def test_volume_threshold_exact() -> None:
    cfg = _cfg()
    assert eligibility(_metrics(median_quote_volume=20_000_000.0), cfg) == []
    assert eligibility(_metrics(median_quote_volume=19_999_999.0), cfg) == ["volume"]


# --- listing age ------------------------------------------------------------------------


def test_listing_365_days_boundary() -> None:
    cfg = _cfg()
    assert eligibility(_metrics(listed_days=365), cfg) == []
    assert eligibility(_metrics(listed_days=364), cfg) == ["listing_age"]


def test_listing_age_from_candles() -> None:
    cfg = _cfg()
    k = _k1h(AS_OF - timedelta(days=365), 24 * 365)
    m = pair_metrics("ABCUSDT", k, AS_OF, cfg, _constant_stops(0.05))
    assert m.listed_days == 365


def test_relisted_symbol_counts_from_relisting() -> None:
    cfg = _cfg()
    first = datetime(2020, 1, 1, tzinfo=UTC)
    relist = AS_OF - timedelta(days=200)
    delist = relist - timedelta(days=40)  # a 40-day gap, longer than relist_gap_days
    old = _k1h(first, int((delist - first) / H))
    new = _k1h(relist, 24 * 200)
    k = pd.concat([old, new], ignore_index=True)
    since = listed_since(k["open_time"], timedelta(days=cfg.relist_gap_days))
    assert since == relist
    m = pair_metrics("ABCUSDT", k, AS_OF, cfg, _constant_stops(0.05))
    assert m.listed_days == 200
    assert "listing_age" in eligibility(m, cfg)


def test_short_gap_does_not_restart_listing() -> None:
    start = datetime(2020, 1, 1, tzinfo=UTC)
    k = _k1h(start, 24 * 100, skip=set(range(24 * 50, 24 * 70)))  # 20-day outage
    assert listed_since(k["open_time"], timedelta(days=30)) == start


# --- cost vs stop -----------------------------------------------------------------------


def test_cost_rule_exact() -> None:
    cfg = _cfg()
    cost = round_trip_cost(0.0002, cfg)
    assert cost == pytest.approx(0.0032, abs=1e-15)
    ok = _metrics(cost=cost, stop_distance=0.032, cost_to_stop=cost / 0.032)
    bad = _metrics(cost=cost, stop_distance=0.0319, cost_to_stop=cost / 0.0319)
    assert eligibility(ok, cfg) == []
    assert eligibility(bad, cfg) == ["cost"]


def test_cost_limit_is_configurable() -> None:
    cfg = _cfg().model_copy(update={"max_cost_to_stop": Decimal("0.20")})
    cost = round_trip_cost(0.0002, cfg)
    assert eligibility(_metrics(cost=cost, stop_distance=0.0319), cfg) == []


def test_without_a_cost_cap_cost_excludes_no_pair_but_is_measured() -> None:
    cfg = _shipped()
    assert eligibility(_metrics(cost=0.02, stop_distance=0.01, cost_to_stop=2.0), cfg) == []
    assert eligibility(_metrics(cost=None, stop_distance=None, cost_to_stop=None), cfg) == []
    assert eligibility(_metrics(listed_days=364), cfg) == ["listing_age"]
    k = _k1h(AS_OF - timedelta(days=400), 24 * 400, quote_volume=1e6)
    m = pair_metrics("ABCUSDT", k, AS_OF, cfg, _constant_stops(0.01))
    assert eligibility(m, cfg) == []
    assert m.cost_to_stop is not None and m.cost_to_stop > 0.10


def test_cost_cap_must_be_written_out() -> None:
    values = _shipped().model_dump()
    del values["max_cost_to_stop"]
    with pytest.raises(ValidationError):
        UniverseConfig(**values)


# --- data quality -----------------------------------------------------------------------


def _year(skip: set[int]) -> pd.DataFrame:
    return _k1h(AS_OF - timedelta(days=500), 24 * 500, skip=skip)


def _hours_before_as_of(*offsets: int) -> set[int]:
    return {24 * 500 - o for o in offsets}


def test_quality_limits() -> None:
    cfg = _cfg()
    stops = _constant_stops(0.05)
    six_gap = _hours_before_as_of(*range(100, 106))  # 6 consecutive hours
    eight = six_gap | _hours_before_as_of(200, 300)  # 8 missing in the last 8760 h
    ok = pair_metrics("ABCUSDT", _year(eight), AS_OF, cfg, stops)
    assert (ok.missing_share, ok.max_gap_hours) == (pytest.approx(8 / 8760), 6.0)
    assert "data_quality" not in eligibility(ok, cfg)

    nine = pair_metrics("ABCUSDT", _year(eight | _hours_before_as_of(400)), AS_OF, cfg, stops)
    assert "data_quality" in eligibility(nine, cfg)

    seven = pair_metrics("ABCUSDT", _year(_hours_before_as_of(*range(100, 107))), AS_OF, cfg, stops)
    assert seven.max_gap_hours == 7.0
    assert "data_quality" in eligibility(seven, cfg)


def test_gap_before_quality_window_ignored() -> None:
    cfg = _cfg()
    k = _year(set(range(0, 24 * 10)))  # 10-day outage ~490 days ago
    m = pair_metrics("ABCUSDT", k, AS_OF, cfg, _constant_stops(0.05))
    assert (m.missing_share, m.max_gap_hours) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("as_of", "expected"), [(AS_OF, 0.01), (AS_OF + timedelta(minutes=30), 0.02)]
)
def test_stop_window_ends_at_as_of_known_at(as_of: datetime, expected: float) -> None:
    """The stop window is cut by known_at <= as_of: the 00:30 entries count at 00:30 and not
    at 00:00; entries known after as_of never count."""
    k = _k1h(AS_OF - timedelta(days=5), 24 * 5 + 2, seed=1)
    index = [AS_OF - timedelta(hours=h) for h in range(48, -1, -1)]
    index += [AS_OF + timedelta(minutes=30)] * 60 + [AS_OF + H] * 200
    values = [0.01] * 49 + [0.02] * 60 + [0.04] * 200

    def stops(_k: pd.DataFrame) -> pd.Series:
        return pd.Series(values, index=pd.DatetimeIndex(index, tz=UTC))

    assert PairHistory("ABCUSDT", k).stop_distance(as_of, _cfg(), stops) == expected


# --- library stops ----------------------------------------------------------------------


def test_library_stop_distances_from_registry() -> None:
    registry = load_registry(ROOT / "config" / "strategies")
    assert set(registry) == {"trend-pullback", "range-reversion", "vol-breakout"}
    k = _k1h(AS_OF - timedelta(days=120), 24 * 120, seed=3)
    stops = library_stop_distances(registry)(k)
    assert 0 < len(stops) < len(k)  # entry rows only
    assert isinstance(stops.index, pd.DatetimeIndex)
    assert stops.index.max() <= pd.Timestamp(AS_OF)
    assert np.isfinite(stops).all() and (stops > 0).all() and (stops < 1).all()
    assert 0 < float(stops.median()) < 0.2


def test_library_stops_are_causal() -> None:
    registry = load_registry(ROOT / "config" / "strategies")
    k = _k1h(AS_OF - timedelta(days=60), 24 * 60, seed=5)
    fn = library_stop_distances(registry)
    full = fn(k)
    cut = pd.Timestamp(AS_OF - timedelta(days=10))
    part = fn(k[k["known_at"] <= cut])
    head = full[full.index <= cut].sort_index(kind="stable")
    pd.testing.assert_series_equal(
        head.sort_values().reset_index(drop=True),
        part.sort_values().reset_index(drop=True),
        check_names=False,
    )


# --- pair metrics -----------------------------------------------------------------------


def test_metrics_ignore_rows_after_as_of() -> None:
    cfg = _cfg()
    registry = load_registry(ROOT / "config" / "strategies")
    stops = library_stop_distances(registry)
    k = _k1h(AS_OF - timedelta(days=400), 24 * 400, quote_volume=1e6, seed=7)
    later = _k1h(AS_OF, 24 * 20, quote_volume=1e12, seed=8)
    later["high"] *= 1.5
    a = pair_metrics("ABCUSDT", k, AS_OF, cfg, stops)
    b = pair_metrics("ABCUSDT", pd.concat([k, later], ignore_index=True), AS_OF, cfg, stops)
    assert a == b
    assert a.median_quote_volume == pytest.approx(24e6)
    assert a.listed_days == 400
    assert a.spread is not None and a.spread >= 0
    assert a.spread_source == "corwin_schultz"
    assert a.cost == pytest.approx(round_trip_cost(a.spread, cfg))
    assert a.stop_distance is not None and a.stop_distance > 0
    assert a.cost_to_stop == pytest.approx(a.cost / a.stop_distance)
    assert (a.missing_share, a.max_gap_hours) == (0.0, 0.0)


def test_captured_spread_replaces_estimate() -> None:
    cfg = _cfg()
    k = _k1h(AS_OF - timedelta(days=400), 24 * 400)
    m = pair_metrics("ABCUSDT", k, AS_OF, cfg, _constant_stops(0.05), captured_spread=0.0003)
    assert m.spread_source == "capture"
    assert m.spread == 0.0003
    assert m.cost == pytest.approx(round_trip_cost(0.0003, cfg))


def test_no_data_is_insufficient() -> None:
    cfg = _cfg()
    k = _k1h(AS_OF + timedelta(days=1), 48)  # all after as_of
    m = pair_metrics("ABCUSDT", k, AS_OF, cfg, _constant_stops(0.05))
    assert m.median_quote_volume is None and m.listed_days is None and m.spread is None
    assert "insufficient_data" in eligibility(m, cfg)


def test_missing_stop_is_insufficient_not_eligible() -> None:
    cfg = _cfg()
    m = _metrics(stop_distance=None, cost_to_stop=None)
    assert eligibility(m, cfg) == ["insufficient_data"]


def test_eligible_pair_has_no_reasons() -> None:
    cfg = _cfg()
    k = _k1h(AS_OF - timedelta(days=400), 24 * 400, quote_volume=1e6)
    stops = _constant_stops(0.05)
    m = pair_metrics("ABCUSDT", k, AS_OF, cfg, stops, captured_spread=0.0002)
    assert m.median_quote_volume == pytest.approx(24e6)
    assert eligibility(m, cfg) == []
    # the synthetic 1% candle range makes the Corwin-Schultz estimate too wide for a 5% stop
    estimated = pair_metrics("ABCUSDT", k, AS_OF, cfg, stops)
    assert eligibility(estimated, cfg) == ["cost"]


def test_universe_config_values() -> None:
    cfg = _shipped()
    assert cfg.size == 30
    assert cfg.min_median_daily_quote_volume_usdt == 20_000_000
    assert cfg.min_listed_days == 365 and cfg.relist_gap_days == 30
    assert str(cfg.fee_per_side) == "0.001" and str(cfg.slippage_per_side) == "0.0005"
    assert cfg.max_cost_to_stop is None  # no cost cap (D-99)
    assert str(cfg.max_missing_share) == "0.001" and cfg.max_gap_hours == 6
    assert cfg.history_from.isoformat() == "2023-01-02"


# --- fix round 1 ------------------------------------------------------------------------


def _fake_registry(entry_every: int | None) -> Mapping[str, RegistryItem]:
    """One fake strategy: entry every n-th row with a 3% stop; every 20th row carries a 20%
    stop (fails the tradeable gate) and must never be pooled."""

    def signals(features: pd.DataFrame, params: dict[str, float]) -> pd.DataFrame:
        n = len(features)
        pos = np.arange(n)
        close = features["close"].to_numpy(float)
        stop = np.where(pos % 20 == 0, close * 0.8, close * 0.97)
        entry = np.zeros(n, dtype=bool) if entry_every is None else pos % entry_every == 0
        return pd.DataFrame({"entry": entry, "stop": stop})

    item = SimpleNamespace(spec=SimpleNamespace(signals=signals), params={})
    return cast("Mapping[str, RegistryItem]", {"fake": item})


def test_stop_distances_pool_entry_rows_only() -> None:
    k = _k1h(AS_OF - timedelta(days=120), 24 * 120, seed=3)
    stops = library_stop_distances(_fake_registry(10))(k)
    assert 0 < len(stops) < len(k) / 10
    assert np.allclose(stops.to_numpy(float), 0.03)
    assert (stops <= MAX_STOP_DISTANCE).all()


def test_real_registry_stops_are_entry_distances_within_cap() -> None:
    registry = load_registry(ROOT / "config" / "strategies")
    k = _k1h(AS_OF - timedelta(days=200), 24 * 200, seed=11)
    stops = library_stop_distances(registry)(k)
    assert len(stops) < len(k)  # entry rows only, not every candle
    assert (stops > 0).all() and (stops <= MAX_STOP_DISTANCE).all()


def test_pair_without_entries_is_insufficient() -> None:
    cfg = _cfg()
    k = _k1h(AS_OF - timedelta(days=400), 24 * 400)
    m = pair_metrics(
        "ABCUSDT", k, AS_OF, cfg, library_stop_distances(_fake_registry(None)), captured_spread=0.0
    )
    assert m.stop_distance is None and m.cost_to_stop is None
    assert eligibility(m, cfg) == ["insufficient_data"]


def test_young_pair_fails_listing_age_not_data_quality() -> None:
    cfg = _cfg()
    k = _k1h(AS_OF - timedelta(days=100), 24 * 100)
    m = pair_metrics("ABCUSDT", k, AS_OF, cfg, _constant_stops(0.05), captured_spread=0.0002)
    assert (m.missing_share, m.max_gap_hours) == (0.0, 0.0)
    assert eligibility(m, cfg) == ["listing_age"]


def _volume_days(n: int) -> pd.DataFrame:
    days = pd.DatetimeIndex([AS_OF - timedelta(days=i) for i in range(1, n + 1)])
    return pd.DataFrame({"quote_volume": 1e9, "known_at": days + pd.Timedelta(days=1)}, index=days)


def test_median_volume_needs_28_of_30_days() -> None:
    """Final-review ruling: the median needs at least 28 of the 30 days, else None."""
    assert median_daily_quote_volume(_volume_days(27), AS_OF, 30) is None
    assert median_daily_quote_volume(_volume_days(28), AS_OF, 30) == 1e9
    assert median_daily_quote_volume(_volume_days(30), AS_OF, 30) == 1e9


def test_volume_day_counts_with_20_of_24_candles() -> None:
    """A day counts for volume with at least 20 of its 24 candles; its quote volume is the
    sum of the candles present."""
    k = _k1h(AS_OF, 24 * 3, skip={0, 1, 2, 3, 24, 25, 26, 27, 28})  # day 1: 20, day 2: 19
    days = daily_quote_volume(k)
    assert list(days.index) == [AS_OF, AS_OF + timedelta(days=2)]
    assert days["quote_volume"].iloc[0] == pytest.approx(20e6)
    assert days["candles"].tolist() == [20, 24]
    assert days["known_at"].iloc[0] == AS_OF + timedelta(days=1)


def test_one_missing_candle_does_not_remove_volume() -> None:
    cfg = _cfg()
    k = _k1h(AS_OF - timedelta(days=400), 24 * 400, skip={24 * 400 - 30})  # one hour, yesterday
    m = pair_metrics("ABCUSDT", k, AS_OF, cfg, _constant_stops(0.05), captured_spread=0.0002)
    assert m.median_quote_volume == pytest.approx(24e6)
    assert eligibility(m, cfg) == []


def test_pair_metrics_is_the_selection_implementation() -> None:
    """One implementation decides: ``pair_metrics`` is ``PairHistory.evaluate`` with every
    criterion computed, and selection's (first-failure) metrics are a prefix of it."""
    cfg = _cfg()
    k = _k1h(AS_OF - timedelta(days=400), 24 * 400, quote_volume=1e6, seed=9)
    stops = _constant_stops(0.05)
    full, reasons = PairHistory("ABCUSDT", k).evaluate(AS_OF, cfg, stops, None, first_failure=False)
    assert pair_metrics("ABCUSDT", k, AS_OF, cfg, stops) == full
    assert reasons == eligibility(full, cfg)
    first, first_reasons = PairHistory("ABCUSDT", k).evaluate(AS_OF, cfg, stops, None)
    assert first == full and first_reasons == reasons == ["cost"]
