"""The rewired strategies equal the frozen pre-block modules exactly (no tolerance)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h
from framekit import make_frame
from legacy.range_reversion import LegacyRangeReversion
from legacy.trend_pullback import LegacyTrendPullback
from legacy.vol_breakout import LegacyVolBreakout

from trading_system.evidence.inputs import perturbations
from trading_system.features.pipeline import build_features
from trading_system.integrations.freqtrade import pipeline as pl
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.selection import Evidence
from trading_system.strategies.base import TradeView
from trading_system.strategies.registry import RegistryItem, load_registry

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = load_registry(ROOT / "config" / "strategies")
REGIME = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml")
LEGACY: dict[str, Any] = {
    "trend-pullback": LegacyTrendPullback(),
    "range-reversion": LegacyRangeReversion(),
    "vol-breakout": LegacyVolBreakout(),
}
KEYS = sorted(LEGACY)


def _synthetic(seed: int) -> pd.DataFrame:
    df = synthetic_1h(3000, seed)
    return build_features(df, pl.resample_4h(df))


def _framekit() -> list[pd.DataFrame]:
    rng = np.random.default_rng(0)
    up = [100 + i * 0.5 for i in range(40)]
    dip = [up[-1] - i * 1.5 for i in range(1, 8)]
    flat = list(100 + rng.normal(0, 0.2, 40)) + [99.0, 98.2]
    brk = list(100 + rng.normal(0, 0.3, 40)) + [103.0]
    return [
        make_frame(up + dip + [dip[-1] + 2.0]),
        make_frame(flat),
        make_frame(brk, volume=[100.0] * 40 + [300.0]),
        make_frame(list(100 + rng.normal(0, 1.0, 400)), atr14=1.5),
    ]


FRAMES = [_synthetic(s) for s in (1, 2, 3)] + _framekit()


def _param_sets(key: str) -> list[dict[str, float]]:
    base = dict(REGISTRY[key].params)
    return [base, *({**base, **p} for p in perturbations(base, 0.2))]


@pytest.mark.parametrize("key", KEYS)
def test_signals_bit_identical(key: str) -> None:
    new = REGISTRY[key].spec
    old = LEGACY[key]
    entries = 0
    for params in _param_sets(key):
        for frame in FRAMES:
            got = new.signals(frame, params)
            want = old.signals(frame, params)
            pd.testing.assert_frame_equal(got, want, check_exact=True)
            entries += int(got["entry"].sum())
    assert entries > 0, "the identity check must see real entries"


def _samples(key: str, n: int) -> list[tuple[TradeView, dict[str, Any], dict[str, float]]]:
    rng = np.random.default_rng(42)
    frame = FRAMES[int(rng.integers(0, 3))]
    params = dict(REGISTRY[key].params)
    sig = LEGACY[key].signals(frame, params)
    out = []
    for _ in range(n):
        i = int(rng.integers(0, len(frame)))
        row: dict[str, Any] = {**frame.iloc[i].to_dict(), **sig.iloc[i].to_dict()}
        close = float(row["close"])
        entry = close * float(rng.uniform(0.97, 1.03))
        target = None if rng.random() < 0.2 else close * float(rng.uniform(0.98, 1.04))
        trade = TradeView(
            entry_price=entry,
            stop=entry * float(rng.uniform(0.95, 0.99)),
            target=target,
            hours_open=float(rng.uniform(0, 110)),
            highest_close=entry * float(rng.uniform(1.0, 1.06)),
        )
        if rng.random() < 0.3:
            row["h4_close"] = float(row["h4_ema50"]) * float(rng.uniform(0.98, 1.02))
        out.append((trade, row, params))
    return out


@pytest.mark.parametrize("key", KEYS)
def test_exit_reason_identical(key: str) -> None:
    seen: set[str | None] = set()
    for trade, row, params in _samples(key, 500):
        got = REGISTRY[key].spec.exit_reason(trade, row, params)
        assert got == LEGACY[key].exit_reason(trade, row, params)
        seen.add(got)
    assert len(seen) >= 2


@pytest.mark.parametrize("key", KEYS)
def test_trailing_stop_identical(key: str) -> None:
    samples = _samples(key, 500)
    trade, row, params = samples[0]
    nan_row = {**row, "atr14": float("nan")}
    samples.append((trade, nan_row, params))
    for trade, row, params in samples:
        got = REGISTRY[key].spec.trailing_stop(trade, row, params)
        want = LEGACY[key].trailing_stop(trade, row, params)
        assert got == want
        assert type(got) is type(want)


def test_analyse_bit_identical() -> None:
    legacy_registry = {k: dataclasses.replace(item, spec=LEGACY[k]) for k, item in REGISTRY.items()}
    assert all(isinstance(i, RegistryItem) for i in legacy_registry.values())
    # These (bars, seed) pairs select rows under the shipped registry; most other synthetic
    # inputs select none, which would make the comparison vacuous.
    for bars, seed in ((3000, 4), (6000, 2)):
        df = synthetic_1h(bars, seed)
        a = pl.analyse(df, REGISTRY, REGIME, research=True, evidence=Evidence())
        b = pl.analyse(df, legacy_registry, REGIME, research=True, evidence=Evidence())
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        for col in ("ts_selected", "ts_stop", "ts_target"):
            assert col in a.columns
        # Non-vacuity: the comparison must see at least one selected row with a stop.
        assert (a[pl.COL_SELECTED] != "").sum() > 0, "no row was selected"
        assert a[pl.COL_STOP].notna().sum() > 0, "no row carries a stop"
