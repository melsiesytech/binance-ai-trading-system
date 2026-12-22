"""Rule-block grammar: validation, compilation, and bit-identity with the three modules."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from framekit import make_frame, param_sets, trade_samples
from pydantic import ValidationError
from test_block_identity import FRAMES, KEYS, REGISTRY

from trading_system.features.state.registry import FEATURES
from trading_system.strategies.base import StrategySpec
from trading_system.strategies.blocks import BLOCKS, BLOCKS_CODE_HASH
from trading_system.strategies.grammar import MissingFeatureError
from trading_system.strategies.grammar.compile import GrammarStrategy, compile_spec, registry_item
from trading_system.strategies.grammar.model import (
    GRAMMAR_VERSION,
    LIBRARY_DIR,
    GrammarSpec,
    canonical_json,
    family_key,
    int_params,
    library,
    load_spec,
)

ROOT = Path(__file__).resolve().parents[3]
LIBRARY = library()


def _raw(key: str = "trend-pullback") -> dict[str, Any]:
    return copy.deepcopy(json.loads((LIBRARY_DIR / f"{key}.json").read_text(encoding="utf-8")))


def _refused(raw: dict[str, Any], match: str | None = None) -> None:
    with pytest.raises(ValidationError, match=match):
        GrammarSpec.model_validate(raw)


def test_library_specs_schema_valid() -> None:
    assert sorted(LIBRARY) == KEYS
    assert GRAMMAR_VERSION == "1.0"
    for key, doc in LIBRARY.items():
        assert doc.key == key and doc.version == "1.0.0"
        assert doc.evidence_label == "assumption"
        assert load_spec(LIBRARY_DIR / f"{key}.json") == doc
        yaml_params = REGISTRY[key].definition.parameters["ranges"]
        assert {k: [p.min, p.max] for k, p in doc.params.items()} == yaml_params
        assert {k: p.default for k, p in doc.params.items()} == REGISTRY[key].params
        assert set(doc.market_state.regimes) == set(REGISTRY[key].spec.regimes)
        assert not doc.market_state.conditions


@pytest.mark.parametrize("key", KEYS)
def test_library_grammar_equals_module_signals(key: str) -> None:
    strategy = compile_spec(LIBRARY[key])
    module = REGISTRY[key].spec
    assert strategy.regimes == module.regimes
    entries = 0
    for params in param_sets(dict(REGISTRY[key].params)):
        for frame in FRAMES:
            got = strategy.signals(frame, params)
            want = module.signals(frame, params)
            pd.testing.assert_frame_equal(got, want, check_exact=True)
            entries += int(got["entry"].sum())
    assert entries > 0


@pytest.mark.parametrize("key", KEYS)
def test_library_exits_equal_module(key: str) -> None:
    strategy = compile_spec(LIBRARY[key])
    module = REGISTRY[key].spec
    seen: set[str | None] = set()
    params0 = dict(REGISTRY[key].params)
    samples = trade_samples(FRAMES, lambda fr: module.signals(fr, params0), params0, 500)
    trade, row, params = samples[0]
    samples.append((trade, {**row, "atr14": float("nan")}, params))
    for trade, row, params in samples:
        got = strategy.exit_reason(trade, row, params)
        assert got == module.exit_reason(trade, row, params)
        seen.add(got)
        trail = strategy.trailing_stop(trade, row, params)
        want = module.trailing_stop(trade, row, params)
        assert trail == want
        assert type(trail) is type(want)
    assert len(seen) >= 2


def test_strategy_implements_protocol() -> None:
    s: StrategySpec = compile_spec(LIBRARY["vol-breakout"])
    assert isinstance(s, GrammarStrategy)
    assert s.key == "vol-breakout"


def test_missing_mechanism_refused() -> None:
    raw = _raw()
    del raw["mechanism"]
    _refused(raw, "mechanism")
    raw["mechanism"] = "too short"
    _refused(raw, "mechanism")


def test_no_sources_refused() -> None:
    raw = _raw()
    raw["sources"] = []
    _refused(raw, "sources")
    raw["sources"] = [{"title": "t", "accessed": "2026-12-14"}]
    _refused(raw, "url")


def test_owner_decision_label_refused() -> None:
    raw = _raw()
    raw["evidence_label"] = "owner decision"
    _refused(raw, "evidence_label")


def test_unknown_block_refused() -> None:
    raw = _raw()
    raw["entry"]["trigger"]["block"] = "magic_cross"
    _refused(raw, "magic_cross")


def test_block_kind_mismatch_refused() -> None:
    raw = _raw()
    raw["entry"]["trigger"] = {"block": "rsi_below", "args": {"level": 30}}
    _refused(raw, "kind")
    raw = _raw()
    raw["filters"] = [{"block": "r_target", "args": {"r": 2}}]
    _refused(raw, "kind")


def test_param_reference_unknown_refused() -> None:
    raw = _raw()
    raw["entry"]["trigger"]["args"]["level"] = "$nope"
    _refused(raw, "nope")


def test_literal_arg_outside_bounds_refused() -> None:
    raw = _raw()
    raw["entry"]["trigger"]["args"]["level"] = 99
    _refused(raw, "bounds")
    raw = _raw()
    raw["params"]["rsi_dip"]["max"] = 99
    _refused(raw, "bounds")
    raw = _raw()
    raw["entry"]["trigger"]["args"]["bogus"] = 1
    _refused(raw, "bogus")


def test_four_confirmations_refused() -> None:
    raw = _raw("vol-breakout")
    raw["entry"]["confirmations"] = [raw["entry"]["confirmations"][0]] * 4
    _refused(raw, "confirmations")


def test_time_stop_must_use_max_hours() -> None:
    raw = _raw()
    for e in raw["exits"]:
        if e["block"] == "time_stop":
            e["args"] = {"hours": 72}
    _refused(raw, "max_hours")
    raw = _raw()
    raw["exits"] = [e for e in raw["exits"] if e["block"] != "time_stop"]
    _refused(raw, "time_stop")
    raw = _raw()
    raw["exits"].append(copy.deepcopy(raw["exits"][-1]))
    _refused(raw, "duplicate|exactly one")


def test_unknown_state_feature_refused() -> None:
    raw = _raw()
    raw["market_state"]["conditions"] = [{"feature": "st_nope", "op": ">", "value": 1}]
    _refused(raw, "st_nope")


def test_extra_fields_refused() -> None:
    for extra in ({"code": "import os"}, {"family": "x"}):
        raw = _raw() | extra
        _refused(raw, "Extra")
    raw = _raw()
    raw["entry"]["trigger"]["code"] = "x"
    _refused(raw, "Extra")


def test_tradeable_rule_cannot_be_removed() -> None:
    raw = _raw("vol-breakout")
    raw["entry"] = {
        "trigger": {"block": "donchian_breakout", "args": {"lookback": 20}},
        "confirmations": [],
    }
    raw["params"]["atr_mult"] = {"default": 2.0, "min": 0.5, "max": 6.0}
    strategy = compile_spec(GrammarSpec.model_validate(raw))
    rng = np.random.default_rng(0)
    close = list(100 + rng.normal(0, 0.3, 40)) + [103.0]
    frame = make_frame(close, volume=[100.0] * 40 + [300.0])
    params = {k: p.default for k, p in strategy.doc.params.items()}
    assert strategy.signals(frame, {**params, "atr_mult": 2.0})["entry"].iloc[-1]
    wide = strategy.signals(frame, {**params, "atr_mult": 6.0})
    assert (frame["close"].iloc[-1] - wide["stop"].iloc[-1]) / frame["close"].iloc[-1] > 0.045
    assert not wide["entry"].any()
    assert wide["entry"].dtype == bool


def test_conditions_filter_entries() -> None:
    raw = _raw("vol-breakout")
    raw["market_state"]["conditions"] = [{"feature": "st_ret_24", "op": ">", "value": 0.0}]
    cond = compile_spec(GrammarSpec.model_validate(raw))
    plain = compile_spec(LIBRARY["vol-breakout"])
    params = dict(REGISTRY["vol-breakout"].params)
    frame = FRAMES[2].copy()
    base = plain.signals(frame, params)["entry"]
    assert base.any()
    frame["st_ret_24"] = -1.0
    assert not cond.signals(frame, params)["entry"].any()
    frame["st_ret_24"] = 1.0
    assert cond.signals(frame, params)["entry"].equals(base)
    assert "st_ret_24" in cond.features
    assert cond.confirmable


def test_family_key_ignores_params_and_confirmations() -> None:
    base = LIBRARY["vol-breakout"]
    raw = _raw("vol-breakout")
    raw["params"]["vol_mult"]["default"] = 2.0
    raw["entry"]["confirmations"] = []
    raw["name"] = "other"
    other = GrammarSpec.model_validate(raw)
    assert family_key(other) == family_key(base)
    assert family_key(base) == "trigger=donchian_breakout|filters="


def test_family_key_ignores_market_state_conditions() -> None:
    """Spec, verbatim: family = entry-trigger block type + set of filter block types."""
    tp = LIBRARY["trend-pullback"]
    raw = _raw()
    raw["market_state"]["conditions"] = [
        {"feature": "st_ret_24", "op": ">", "value": 0},
        {"feature": "st_taker_buy_share_24", "op": ">", "value": 0.5},
    ]
    assert family_key(GrammarSpec.model_validate(raw)) == family_key(tp)
    assert "state:" not in family_key(GrammarSpec.model_validate(raw))


def test_family_key_changes_with_trigger_or_filter_set() -> None:
    tp = LIBRARY["trend-pullback"]
    assert family_key(tp) == "trigger=rsi_cross_up|filters=h4_uptrend"
    raw = _raw()
    raw["filters"].append({"block": "atr_pct_rank_between", "args": {"lo": 0.1, "hi": 0.9}})
    assert family_key(GrammarSpec.model_validate(raw)) != family_key(tp)
    raw = _raw()
    raw["filters"].append(dict(raw["filters"][0]))  # a repeated filter type: a set, once
    assert family_key(GrammarSpec.model_validate(raw)) == family_key(tp)
    raw = _raw()
    raw["entry"]["trigger"] = {"block": "donchian_breakout", "args": {"lookback": 20}}
    assert family_key(GrammarSpec.model_validate(raw)) != family_key(tp)


@pytest.mark.parametrize("feature", ["st_xs_mom_rank_168", "st_taker_buy_share_24"])
def test_confirmable_false_for_research_only_feature(feature: str) -> None:
    raw = _raw()
    raw["market_state"]["conditions"] = [{"feature": feature, "op": ">", "value": 0.5}]
    strategy = compile_spec(GrammarSpec.model_validate(raw))
    assert not strategy.confirmable
    assert feature in strategy.features
    assert compile_spec(LIBRARY["trend-pullback"]).confirmable


def test_features_cover_block_reads() -> None:
    f = compile_spec(LIBRARY["trend-pullback"]).features
    assert {"close", "h4_ema50", "h4_ema200", "h4_close"} <= f
    assert f <= {c for b in BLOCKS.values() for c in b.reads}


def test_canonical_json_is_stable() -> None:
    doc = LIBRARY["range-reversion"]
    blob = canonical_json(doc)
    assert b'": ' not in blob and b'", ' not in blob  # compact separators
    assert json.loads(blob)["key"] == "range-reversion"
    assert canonical_json(GrammarSpec.model_validate_json(blob)) == blob


def test_registry_item() -> None:
    doc = LIBRARY["trend-pullback"]
    item = registry_item(doc)
    assert item.definition.status.value == "DRAFT" and item.definition.enabled
    assert item.definition.code_hash == BLOCKS_CODE_HASH
    assert item.params == {k: p.default for k, p in doc.params.items()}
    other = registry_item(doc, {"rsi_dip": 35.0})
    assert other.params["rsi_dip"] == 35.0
    assert other.config_version.config_hash != item.config_version.config_hash
    assert registry_item(doc).config_version.config_hash == item.config_version.config_hash
    with pytest.raises(ValueError, match="unknown"):
        registry_item(doc, {"nope": 1.0})


def test_schema_json_current() -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "scripts" / "build_grammar_schema.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    schema = json.loads(
        (ROOT / "src/trading_system/strategies/grammar/schema.json").read_text(encoding="utf-8")
    )
    assert schema["$id"]
    assert set(schema["$defs"]["BlockRef"]["properties"]["block"]["enum"]) == set(BLOCKS)


def test_all_state_features_are_st_prefixed() -> None:
    assert FEATURES and all(k.startswith("st_") for k in FEATURES)


@pytest.mark.parametrize("value", ["1", "abc", float("nan"), float("inf"), -float("inf")])
def test_condition_value_must_be_finite_number(value: object) -> None:
    raw = _raw()
    raw["market_state"]["conditions"] = [{"feature": "st_ret_24", "op": ">", "value": value}]
    with pytest.raises(ValidationError):
        GrammarSpec.model_validate(raw)


def test_not_equal_condition_rejects_nan_rows() -> None:
    raw = _raw("vol-breakout")
    raw["market_state"]["conditions"] = [{"feature": "st_ret_24", "op": "!=", "value": 5.0}]
    cond = compile_spec(GrammarSpec.model_validate(raw))
    params = dict(REGISTRY["vol-breakout"].params)
    frame = FRAMES[2].copy()
    base = compile_spec(LIBRARY["vol-breakout"]).signals(frame, params)["entry"]
    assert base.any()
    frame["st_ret_24"] = 1.0
    assert cond.signals(frame, params)["entry"].equals(base)
    frame["st_ret_24"] = np.nan
    assert not cond.signals(frame, params)["entry"].any()


def test_missing_feature_column_raises_typed_error() -> None:
    raw = _raw("vol-breakout")
    raw["market_state"]["conditions"] = [{"feature": "st_ret_24", "op": ">", "value": 0}]
    strategy = compile_spec(GrammarSpec.model_validate(raw))
    frame = FRAMES[2]
    assert "st_ret_24" not in frame.columns
    with pytest.raises(MissingFeatureError, match="vol-breakout.*st_ret_24"):
        strategy.signals(frame, dict(REGISTRY["vol-breakout"].params))
    assert issubclass(MissingFeatureError, ValueError)


def test_int_arg_param_needs_whole_number_range() -> None:
    raw = _raw("vol-breakout")
    int_param = next(
        v[1:]
        for ref in [raw["entry"]["trigger"], *raw["filters"], raw["stop"], *raw["exits"]]
        for n, v in ref["args"].items()
        if isinstance(v, str) and BLOCKS[ref["block"]].args[n].kind == "int"
    )
    raw["params"][int_param]["default"] = raw["params"][int_param]["default"] + 0.5
    raw["params"][int_param]["max"] = raw["params"][int_param]["max"] + 0.5
    _refused(raw, "whole numbers")


def test_registry_item_checks_argspec_bounds_not_param_range() -> None:
    doc = LIBRARY["vol-breakout"]
    name = sorted(int_params(doc))[0]
    rng = doc.params[name]
    bounds = [
        BLOCKS[ref.block].args[arg]
        for ref in [doc.entry.trigger, *doc.entry.confirmations, *doc.filters, doc.stop, *doc.exits]
        for arg, v in ref.args.items()
        if v == f"${name}"
    ]
    lo = max(b.min for b in bounds)
    hi = min(b.max for b in bounds)
    assert registry_item(doc, {name: rng.max}).params[name] == rng.max
    # outside the ParamRange but inside the ArgSpec bounds: accepted
    beyond = min(rng.max * 1.2, hi)
    assert beyond > rng.max or hi == rng.max
    assert registry_item(doc, {name: beyond}).params[name] == beyond
    with pytest.raises(ValueError, match="outside"):
        registry_item(doc, {name: hi + 1})
    with pytest.raises(ValueError, match="outside"):
        registry_item(doc, {name: lo - 1})
    with pytest.raises(ValueError, match="not finite"):
        registry_item(doc, {name: float("nan")})


def test_registry_item_accepts_fractional_int_override() -> None:
    doc = LIBRARY["vol-breakout"]
    name = sorted(int_params(doc))[0]
    base = doc.params[name].default
    frac = registry_item(doc, {name: base + 0.7})
    assert frac.params[name] == base + 0.7
    trunc = registry_item(doc, {name: float(int(base + 0.7))})
    for frame in FRAMES:
        pd.testing.assert_frame_equal(
            frac.spec.signals(frame, dict(frac.params)),
            trunc.spec.signals(frame, dict(trunc.params)),
            check_exact=True,
        )


def test_library_dir_in_both_layouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Installed in an image the package sits in site-packages, so the specs are found
    through the config directory; a source checkout uses <repo>/config."""
    from trading_system.strategies.grammar import model

    monkeypatch.setenv("TRADING_SYSTEM_CONFIG_DIR", str(tmp_path))  # the image's config
    assert model._library_dir() == tmp_path / "strategies" / "grammar"
    monkeypatch.setenv("TRADING_SYSTEM_CONFIG_DIR", str(tmp_path / "absent"))
    repo = Path(__file__).resolve().parents[3]
    assert model._library_dir() == repo / "config" / "strategies" / "grammar"


def test_library_fails_closed_without_spec_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import trading_system.strategies.grammar.model as model

    monkeypatch.setattr(model, "LIBRARY_DIR", tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="is missing"):
        library()
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "notes.md").write_text("no spec here")
    monkeypatch.setattr(model, "LIBRARY_DIR", tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="no spec files"):
        library()


def test_family_of_fails_closed_without_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import trading_system.strategies.grammar.model as model
    from trading_system.evidence.trials import family_of

    assert family_of("trend-pullback") == "trigger=rsi_cross_up|filters=h4_uptrend"
    assert family_of("not-in-library") == "not-in-library"
    monkeypatch.setattr(model, "LIBRARY_DIR", tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        family_of("trend-pullback")  # never silently the key


@pytest.mark.parametrize("label", ["LOW_VOLATILITY", "HIGH_VOLATILITY"])
def test_market_state_refuses_volatility_labels(label: str) -> None:
    raw = _raw()
    raw["market_state"]["regimes"] = [*raw["market_state"]["regimes"], label]
    _refused(raw, "volatility labels are a separate axis \\(D-87\\)")
