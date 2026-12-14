"""``analyse`` adds the state columns grammar specs read, through the same ``build_state``."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from features.statekit import synthetic_1h

from trading_system.features.state import build_state
from trading_system.integrations.freqtrade import pipeline as pl
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.selection import Evidence
from trading_system.strategies.grammar import compile as gc
from trading_system.strategies.grammar.model import GrammarSpec, library
from trading_system.strategies.registry import RegistryItem, load_registry

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = load_registry(ROOT / "config" / "strategies")
REGIME = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml")


def _item(feature: str) -> RegistryItem:
    base = library()["trend-pullback"].model_dump(mode="json")
    base["market_state"]["conditions"] = [{"feature": feature, "op": ">=", "value": -1.0}]
    return gc.registry_item(GrammarSpec.model_validate(base))


def _analyse(registry: dict[str, RegistryItem], df: pd.DataFrame) -> pd.DataFrame:
    return pl.analyse(df, registry, REGIME, research=True, evidence=Evidence())


def test_analyse_adds_required_state_columns() -> None:
    df = synthetic_1h(3000, 4)
    out = _analyse({"trend-pullback": _item("st_vol_state")}, df)
    want = build_state(df, columns=["st_vol_state"])["st_vol_state"]
    pd.testing.assert_series_equal(
        out["st_vol_state"].reset_index(drop=True),
        want.reset_index(drop=True),
        check_exact=True,
    )
    assert out["st_vol_state"].notna().any()


def test_analyse_refuses_research_only_features() -> None:
    item = _item("st_macro_window")
    assert not item.spec.confirmable
    with pytest.raises(ValueError, match="research-only"):
        _analyse({"trend-pullback": item}, synthetic_1h(500, 1))


def test_analyse_without_state_specs_unchanged() -> None:
    df = synthetic_1h(3000, 4)
    out = _analyse(dict(REGISTRY), df)
    assert not [c for c in out.columns if str(c).startswith("st_")]
    # the shipped (baseline) specs read no st_ feature, so nothing is merged
    for item in REGISTRY.values():
        assert not [c for c in getattr(item.spec, "features", ()) if c.startswith("st_")]


def test_analyse_state_merge_keeps_frame_shape() -> None:
    df = synthetic_1h(1500, 2)
    plain = _analyse(dict(REGISTRY), df)
    both: dict[str, Any] = dict(REGISTRY) | {"x": dataclasses.replace(_item("st_vol_state"))}
    out = _analyse(both, df)
    assert len(out) == len(plain)
    pd.testing.assert_series_equal(out["date"], plain["date"])
