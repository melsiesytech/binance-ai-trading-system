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


def _positional_state(
    out: pd.DataFrame, df_1h: pd.DataFrame, registry: Any, reference_1h: Any
) -> pd.DataFrame:
    """A baseline without ``_with_state``'s merge: the state columns assigned by position
    (the synthetic frames have unique, ascending dates, so both must agree exactly)."""
    wanted = sorted(
        {c for item in registry.values() for c in getattr(item.spec, "features", ()) or ()
         if str(c).startswith("st_")} - set(out.columns)
    )  # fmt: skip
    if wanted:
        state = build_state(df_1h, reference_1h=reference_1h, columns=wanted)
        out = out.copy()
        for column in wanted:
            out[column] = state[column].to_numpy()
    return out


def test_analyse_without_state_specs_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    df = synthetic_1h(3000, 4)
    out = _analyse(dict(REGISTRY), df)
    assert not [c for c in out.columns if str(c).startswith("st_")]
    # the shipped (baseline) specs read no st_ feature, so nothing is merged
    for item in REGISTRY.values():
        assert not [c for c in getattr(item.spec, "features", ()) if c.startswith("st_")]
    monkeypatch.setattr(pl, "_with_state", lambda out, *_a: out)
    baseline = _analyse(dict(REGISTRY), df)
    pd.testing.assert_frame_equal(out, baseline, check_exact=True)
    assert {pl.COL_SELECTED, pl.COL_STOP, pl.COL_TARGET} <= set(out.columns)
    assert (out[pl.COL_SELECTED] != "").any()  # the comparison covers real selections


def test_analyse_state_merge_keeps_frame_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    df = synthetic_1h(1500, 2)
    both: dict[str, Any] = dict(REGISTRY) | {"x": dataclasses.replace(_item("st_vol_state"))}
    out = _analyse(both, df)
    monkeypatch.setattr(pl, "_with_state", _positional_state)
    baseline = _analyse(both, df)
    pd.testing.assert_frame_equal(out, baseline, check_exact=True)
    assert "st_vol_state" in out.columns and len(out) == len(df)
    for column in (pl.COL_SELECTED, pl.COL_STOP, pl.COL_TARGET):
        pd.testing.assert_series_equal(out[column], baseline[column], check_exact=True)
