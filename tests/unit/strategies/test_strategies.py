from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from framekit import make_frame
from hypothesis import given, settings
from hypothesis import strategies as st

from trading_system.domain.enums import RegimeLabel, StrategyStatus
from trading_system.strategies.base import MAX_STOP_DISTANCE, TradeView, tradeable
from trading_system.strategies.range_reversion import RangeReversion
from trading_system.strategies.registry import RegistryError, load_registry
from trading_system.strategies.trend_pullback import TrendPullback
from trading_system.strategies.vol_breakout import VolBreakout

ROOT = Path(__file__).resolve().parents[3]
STRATS = ROOT / "config" / "strategies"
P_TREND = {"rsi_dip": 40.0, "atr_mult": 2.0, "target_r": 2.0, "max_hours": 72.0}
P_RANGE = {"bb_period": 20.0, "bb_std": 2.0, "rsi_oversold": 30.0, "swing": 10.0, "max_hours": 48.0}
P_BREAK = {
    "donchian": 20.0,
    "vol_mult": 1.5,
    "atr_mult": 2.0,
    "trail_mult": 2.5,
    "exit_donchian": 10.0,
    "max_hours": 96.0,
}


def trade(**kw: Any) -> TradeView:
    base: dict[str, Any] = {
        "entry_price": 100.0,
        "stop": 98.0,
        "target": 104.0,
        "hours_open": 1.0,
        "highest_close": 100.0,
    }
    return TradeView(**(base | kw))


def test_tradeable_stop_rule() -> None:
    assert MAX_STOP_DISTANCE == 0.045
    entry = pd.Series([100.0, 100.0, 100.0, 100.0])
    stop = pd.Series([96.0, 95.4, 100.0, np.nan])
    assert tradeable(entry, stop).tolist() == [True, False, False, False]


# --- trend pullback ---------------------------------------------------------------


def _dip_then_turn() -> list[float]:
    up = [100 + i * 0.5 for i in range(40)]
    dip = [up[-1] - i * 1.5 for i in range(1, 8)]
    return up + dip + [dip[-1] + 2.0]  # last candle turns up


def test_trend_pullback_signals_on_turn(frame: Any) -> None:
    f = frame(_dip_then_turn())
    out = TrendPullback().signals(f, P_TREND)
    assert out["entry"].iloc[-1]
    assert out["stop"].iloc[-1] == pytest.approx(f["close"].iloc[-1] - 2.0)
    risk = f["close"].iloc[-1] - out["stop"].iloc[-1]
    assert out["target"].iloc[-1] == pytest.approx(f["close"].iloc[-1] + 2 * risk)
    assert out["entry"].sum() == 1


def test_trend_pullback_needs_4h_uptrend(frame: Any) -> None:
    c = _dip_then_turn()
    f = frame(c, h4_ema50=np.array(c) * 0.9, h4_ema200=np.array(c) * 0.95)  # EMA50 < EMA200
    assert not TrendPullback().signals(f, P_TREND)["entry"].any()


def test_trend_pullback_wide_stop_suppressed(frame: Any) -> None:
    f = frame(_dip_then_turn(), atr14=4.0)  # 2 × 4 = 8 > 4.5% of ~110
    assert not TrendPullback().signals(f, P_TREND)["entry"].any()


def test_trend_pullback_exits() -> None:
    s, row = TrendPullback(), {"close": 101.0, "h4_close": 100.0, "h4_ema50": 99.0}
    assert s.exit_reason(trade(), row, P_TREND) is None
    assert s.exit_reason(trade(), row | {"close": 104.0}, P_TREND) == "target"
    assert s.exit_reason(trade(), row | {"h4_close": 98.0}, P_TREND) == "trend_break"
    assert s.exit_reason(trade(hours_open=72), row, P_TREND) == "time_stop"
    assert s.trailing_stop(trade(), row, P_TREND) is None


# --- range reversion --------------------------------------------------------------


def _range_then_drop() -> list[float]:
    rng = np.random.default_rng(0)
    flat = list(100 + rng.normal(0, 0.2, 40))
    return flat + [99.0, 98.2]


def test_range_reversion_signals(frame: Any) -> None:
    f = frame(_range_then_drop())
    out = RangeReversion().signals(f, P_RANGE)
    assert out["entry"].iloc[-1]
    expected_stop = f["low"].iloc[-10:].min() - 0.5
    assert out["stop"].iloc[-1] == pytest.approx(expected_stop)
    assert np.isnan(out["target"].iloc[-1])


def test_range_reversion_near_miss(frame: Any) -> None:
    c = _range_then_drop()
    c[-1] = 99.6  # not below the lower band
    assert not RangeReversion().signals(frame(c), P_RANGE)["entry"].iloc[-1]


def test_range_reversion_exit_at_middle_band() -> None:
    s = RangeReversion()
    assert s.exit_reason(trade(), {"close": 99.0, "mid": 100.0}, P_RANGE) is None
    assert s.exit_reason(trade(), {"close": 100.0, "mid": 100.0}, P_RANGE) == "middle_band"
    assert s.trailing_stop(trade(), {"close": 100.0, "mid": 100.0}, P_RANGE) is None
    assert (
        s.exit_reason(trade(hours_open=48), {"close": 99.0, "mid": 100.0}, P_RANGE) == "time_stop"
    )


# --- volatility breakout ----------------------------------------------------------


def _breakout() -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(2)
    c = list(100 + rng.normal(0, 0.3, 40)) + [103.0]
    v = [100.0] * 40 + [300.0]
    return c, v


def test_vol_breakout_signals(frame: Any) -> None:
    c, v = _breakout()
    out = VolBreakout().signals(frame(c, volume=v), P_BREAK)
    assert out["entry"].iloc[-1]
    assert out["stop"].iloc[-1] == pytest.approx(101.0)


def test_vol_breakout_needs_volume(frame: Any) -> None:
    c, _ = _breakout()
    assert not VolBreakout().signals(frame(c), P_BREAK)["entry"].iloc[-1]


def test_vol_breakout_trailing_only_rises_and_exits() -> None:
    s = VolBreakout()
    row = {"close": 110.0, "atr14": 2.0, "donchian_exit_low": 100.0}
    assert s.trailing_stop(trade(highest_close=110.0, stop=98.0), row, P_BREAK) == pytest.approx(
        105.0
    )
    assert s.trailing_stop(trade(highest_close=101.0, stop=98.0), row, P_BREAK) == 98.0
    assert s.exit_reason(trade(), row | {"close": 99.0}, P_BREAK) == "donchian_exit"
    assert s.exit_reason(trade(hours_open=96), row, P_BREAK) == "time_stop"
    assert s.exit_reason(trade(), row, P_BREAK) is None


@pytest.mark.parametrize(
    "strategy,params",
    [(TrendPullback(), P_TREND), (RangeReversion(), P_RANGE), (VolBreakout(), P_BREAK)],
)
@settings(max_examples=25, deadline=None)
@given(data=st.lists(st.floats(90, 110), min_size=50, max_size=80), extra=st.integers(1, 10))
def test_no_look_ahead(
    strategy: Any, params: dict[str, float], data: list[float], extra: int
) -> None:
    full = make_frame(data + [data[-1]] * extra)
    part = make_frame(data)
    a = strategy.signals(part, params)
    b = strategy.signals(full, params).iloc[: len(data)]
    pd.testing.assert_frame_equal(a, b)


# --- registry ---------------------------------------------------------------------


def test_registry_loads_three_drafts() -> None:
    reg = load_registry(STRATS)
    assert set(reg) == {"trend-pullback", "range-reversion", "vol-breakout"}
    for key, item in reg.items():
        d = item.definition
        assert d.strategy_key == key and d.status is StrategyStatus.DRAFT and d.enabled
        assert d.config_version_id == item.config_version.id
        assert item.config_version.kind == "strategy"
        assert set(d.supported_regimes) == set(item.spec.regimes)
    assert reg["vol-breakout"].spec.regimes == frozenset(
        {RegimeLabel.BREAKOUT, RegimeLabel.TREND_UP}
    )
    assert reg["trend-pullback"].params == P_TREND


def _copy(tmp_path: Path) -> Path:
    d = tmp_path / "s"
    d.mkdir()
    for f in STRATS.glob("*.yaml"):
        (d / f.name).write_text(f.read_text())
    return d


def test_param_out_of_range_refused(tmp_path: Path) -> None:
    d = _copy(tmp_path)
    f = d / "trend-pullback.yaml"
    f.write_text(f.read_text().replace("default: 40", "default: 50"))
    with pytest.raises(RegistryError):
        load_registry(d)


def test_regime_mismatch_refused(tmp_path: Path) -> None:
    d = _copy(tmp_path)
    f = d / "range-reversion.yaml"
    f.write_text(f.read_text().replace("[RANGE]", "[RANGE, TREND_UP]"))
    with pytest.raises(RegistryError):
        load_registry(d)


@pytest.mark.parametrize("label", ["LOW_VOLATILITY", "HIGH_VOLATILITY"])
def test_supported_regimes_refuse_volatility_labels(tmp_path: Path, label: str) -> None:
    d = _copy(tmp_path)
    path = d / "trend-pullback.yaml"
    data = yaml.safe_load(path.read_text())
    data["supported_regimes"].append(label)
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(RegistryError, match=r"volatility labels are a separate axis \(D-87\)"):
        load_registry(d)


def test_hash_changes_with_config(tmp_path: Path) -> None:
    d = _copy(tmp_path)
    before = load_registry(d)["trend-pullback"]
    f = d / "trend-pullback.yaml"
    f.write_text(f.read_text().replace("default: 40", "default: 41"))
    after = load_registry(d)["trend-pullback"]
    assert before.config_version.config_hash != after.config_version.config_hash
    assert before.definition.code_hash == after.definition.code_hash


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("trend-pullback.yaml", "status: DRAFT", "status: VALIDATED"),  # config cannot promote
        ("trend-pullback.yaml", "strategy_key: trend-pullback", "strategy_key: grid-x"),
        ("trend-pullback.yaml", "strategy_key: trend-pullback", "strategy_key: vol-breakout"),
        ("trend-pullback.yaml", "enabled: true", "enabled: [unclosed"),
        ("trend-pullback.yaml", "name: Trend pullback", "name: ''"),
    ],
)
def test_bad_strategy_file_fails_whole_load(tmp_path: Path, name: str, old: str, new: str) -> None:
    d = _copy(tmp_path)
    f = d / name
    assert old in f.read_text()
    f.write_text(f.read_text().replace(old, new))
    with pytest.raises(RegistryError):
        load_registry(d)


def test_empty_registry_refused(tmp_path: Path) -> None:
    with pytest.raises(RegistryError):
        load_registry(tmp_path)


def test_with_params_records_what_runs() -> None:
    from trading_system.strategies.registry import with_params

    item = load_registry(STRATS)["trend-pullback"]
    tweaked = with_params(item, {"rsi_dip": 48.0})  # sensitivity may leave the range
    assert tweaked.params == P_TREND | {"rsi_dip": 48.0}
    assert tweaked.definition.parameters["values"]["rsi_dip"] == 48.0
    assert tweaked.config_version.config_hash != item.config_version.config_hash
    assert tweaked.definition.config_version_id == tweaked.config_version.id
    assert tweaked.definition.code_hash == item.definition.code_hash
    with pytest.raises(RegistryError):
        with_params(item, {"nope": 1.0})
