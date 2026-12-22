from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h
from hypothesis import given, settings
from hypothesis import strategies as st

from trading_system.domain.enums import VOLATILITY_LABELS, RegimeLabel
from trading_system.features.pipeline import build_features, resample_4h
from trading_system.intelligence.regime.rules import (
    RULESET,
    RegimeConfig,
    classify,
    evidence_for,
    load_regime_config,
)

ROOT = Path(__file__).resolve().parents[3]
CFG = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml")

BASE = {
    "close": 100.0,
    "volume": 50.0,
    "atr14": 1.0,
    "atr_pct": 0.01,
    "atr_pct_rank": 0.5,
    "rsi14": 50.0,
    "donchian20_high": 105.0,
    "vol_median20": 40.0,
    "quote_vol_24h": 1e8,
    "ret_z": 0.1,
    "ref_ret_z": 0.1,
    "h4_close": 100.0,
    "h4_ema50": 100.0,
    "h4_ema200": 100.0,
    "h4_adx14": 22.0,
    "h4_ema50_slope": 0.0,
}


def frame(**kw: float) -> pd.DataFrame:
    return pd.DataFrame([BASE | kw])


def label(**kw: float) -> tuple[str, float]:
    out = classify(frame(**kw), CFG)
    return out["regime_label"].iloc[0], float(out["regime_confidence"].iloc[0])


def test_ruleset_version_is_1_1_0() -> None:
    assert RULESET.name == "regime-rules" and RULESET.version == "1.1.0"
    assert RULESET.kind == "ruleset" and len(RULESET.code_hash) == 64


def test_config_is_provisional_and_strict(tmp_path: Path) -> None:
    assert CFG.min_confidence == pytest.approx(0.6)
    bad = tmp_path / "r.yaml"
    bad.write_text((ROOT / "config/intelligence/regime.yaml").read_text() + "extra: 1\n")
    with pytest.raises(ValueError):
        load_regime_config(bad)


def test_trend_up() -> None:
    lab, conf = label(h4_adx14=40, h4_ema50=104, h4_ema200=100, h4_ema50_slope=0.01)
    assert lab == RegimeLabel.TREND_UP and conf == 1.0


def test_trend_down() -> None:
    lab, _ = label(h4_adx14=40, h4_ema50=96, h4_ema200=100, h4_ema50_slope=-0.01)
    assert lab == RegimeLabel.TREND_DOWN


def test_range() -> None:
    lab, conf = label(h4_adx14=12)
    assert lab == RegimeLabel.RANGE and conf == 1.0


def test_breakout_needs_volume() -> None:
    assert label(close=110, volume=80)[0] == RegimeLabel.BREAKOUT
    assert label(close=110, volume=30)[0] != RegimeLabel.BREAKOUT


def test_stress_and_liquidity_take_precedence() -> None:
    trending = {"h4_adx14": 40.0, "h4_ema50": 104.0, "h4_ema200": 100.0, "h4_ema50_slope": 0.01}
    assert label(ref_ret_z=-3.5, **trending)[0] == RegimeLabel.STRESS
    assert label(ret_z=4.5, **trending)[0] == RegimeLabel.STRESS
    assert label(quote_vol_24h=1e6, **trending)[0] == RegimeLabel.LOW_LIQUIDITY
    assert label(quote_vol_24h=1e6, ref_ret_z=5, **trending)[0] == RegimeLabel.STRESS
    # breakout beats trend
    assert label(close=110, volume=80, **trending)[0] == RegimeLabel.BREAKOUT


def test_between_bands_is_uncertain() -> None:
    assert label(h4_adx14=22)[0] == RegimeLabel.UNCERTAIN


def test_low_confidence_abstains() -> None:
    # ADX just past the trend threshold, tiny EMA separation → low confidence
    lab, conf = label(h4_adx14=25.5, h4_ema50=100.1, h4_ema200=100, h4_ema50_slope=0.001)
    assert lab == RegimeLabel.UNCERTAIN
    assert conf < 0.6


def test_missing_features_abstain() -> None:
    lab, conf = label(h4_adx14=np.nan)
    assert lab == RegimeLabel.UNCERTAIN and conf == 0.0


def test_evidence_lists_inputs_and_candidate() -> None:
    row = classify(
        frame(h4_adx14=40.0, h4_ema50=104, h4_ema200=100, h4_ema50_slope=0.01), CFG
    ).iloc[0]
    ev = evidence_for(row)
    assert ev["h4_adx14"] == "40.0" and ev["candidate"] == "TREND_UP"
    assert all(isinstance(v, str) for v in ev.values())


@settings(max_examples=40, deadline=None)
@given(
    st.lists(
        st.tuples(st.floats(5, 60), st.floats(-5, 5), st.floats(1e5, 1e9)), min_size=5, max_size=20
    )
)
def test_row_wise_so_no_look_ahead(rows: list[tuple[float, float, float]]) -> None:
    df = pd.concat(
        [frame(h4_adx14=a, ref_ret_z=z, quote_vol_24h=q) for a, z, q in rows], ignore_index=True
    )
    full = classify(df, CFG)
    part = classify(df.iloc[:-1], CFG)
    pd.testing.assert_frame_equal(
        full.iloc[:-1][["regime_label", "regime_confidence"]],
        part[["regime_label", "regime_confidence"]],
    )


def test_config_type() -> None:
    assert isinstance(CFG, RegimeConfig)


# --- volatility axis (ruleset 1.1.0) -----------------------------------------------------


def _atr_frame(values: list[float]) -> pd.DataFrame:
    return pd.concat([frame(atr_pct=v) for v in values], ignore_index=True)


def _features(n: int = 1200) -> pd.DataFrame:
    raw = synthetic_1h(n, 3, taker=False)
    return build_features(raw, resample_4h(raw), None)


def test_volatility_config_values() -> None:
    assert CFG.vol_rank_window == 720 and CFG.vol_high_above == 0.5
    assert frozenset({"LOW_VOLATILITY", "HIGH_VOLATILITY"}) == VOLATILITY_LABELS


@pytest.mark.parametrize("window", [23, 901])
def test_regime_config_refuses_window_out_of_bounds(tmp_path: Path, window: int) -> None:
    text = (ROOT / "config/intelligence/regime.yaml").read_text()
    bad = tmp_path / "r.yaml"
    bad.write_text(text.replace("vol_rank_window: 720", f"vol_rank_window: {window}"))
    with pytest.raises(ValueError, match="vol_rank_window"):
        load_regime_config(bad)


def test_volatility_axis_median_split() -> None:
    cfg = CFG.model_copy(update={"vol_rank_window": 24})
    rising = [0.01 + 0.001 * i for i in range(48)]
    out = classify(_atr_frame(rising + rising[::-1]), cfg)
    assert (out["vol_label"].iloc[:23] == RegimeLabel.UNCERTAIN).all()
    assert (out["vol_label"].iloc[23:48] == RegimeLabel.HIGH_VOLATILITY).all()
    assert (out["vol_label"].iloc[-20:] == RegimeLabel.LOW_VOLATILITY).all()
    assert out["vol_rank"].iloc[47] == 1.0


def test_volatility_rank_at_the_split_is_low() -> None:
    cfg = CFG.model_copy(update={"vol_rank_window": 24})
    # the last value ranks exactly 12 of 24
    out = classify(_atr_frame([float(i) for i in range(12)] + [100.0] * 11 + [10.5]), cfg)
    assert out["vol_rank"].iloc[-1] == 0.5
    assert out["vol_label"].iloc[-1] == RegimeLabel.LOW_VOLATILITY


def test_volatility_label_is_causal() -> None:
    f = _features()
    full = classify(f, CFG)
    for t in (740, 900, 1100):
        part = classify(f.iloc[: t + 1], CFG)
        pd.testing.assert_frame_equal(
            full.iloc[: t + 1][["vol_rank", "vol_label"]], part[["vol_rank", "vol_label"]]
        )


def test_volatility_uncertain_before_warmup() -> None:
    out = classify(_features(), CFG)
    # atr14 is first known on the 14th candle: the window is full on candle window + 13
    first = CFG.vol_rank_window + 12
    assert (out["vol_label"].iloc[:first] == RegimeLabel.UNCERTAIN).all()
    assert out["vol_label"].iloc[first:].isin([v.value for v in VOLATILITY_LABELS]).all()


def test_volatility_missing_atr_is_uncertain() -> None:
    cfg = CFG.model_copy(update={"vol_rank_window": 24})
    out = classify(_atr_frame([0.01] * 30 + [np.nan]), cfg)
    assert out["vol_label"].iloc[-1] == RegimeLabel.UNCERTAIN


def test_trend_labels_unchanged_by_volatility_axis() -> None:
    f = _features()
    low = classify(f, CFG.model_copy(update={"vol_high_above": 0.1}))
    high = classify(f, CFG.model_copy(update={"vol_high_above": 0.9}))
    columns = ["regime_label", "regime_confidence"]
    pd.testing.assert_frame_equal(low[columns], high[columns])
    assert (low["vol_label"] != high["vol_label"]).any()


def test_evidence_carries_volatility() -> None:
    cfg = CFG.model_copy(update={"vol_rank_window": 24})
    ev = evidence_for(classify(_atr_frame([0.01] * 24), cfg).iloc[-1])
    assert ev["volatility"] == "HIGH_VOLATILITY" and ev["vol_rank"] == "1.0"
