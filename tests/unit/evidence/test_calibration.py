from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from trading_system.evidence import daily_r
from trading_system.evidence.calibration import (
    REFERENCE_END,
    CalibrationResult,
    SignRefused,
    best_of_null_inputs,
    calibrate,
    set_hash_line,
    sign_gate,
    synthetic_inputs,
)
from trading_system.evidence.gate import GateConfig, load_gate

ROOT = Path(__file__).resolve().parents[3]
GATE_YAML = ROOT / "config/intelligence/gate.yaml"
CFG = load_gate(GATE_YAML)
RISK_DD = Decimal("0.05")


def _cfg(**sections: dict[str, Any]) -> GateConfig:
    """The repo gate with some values replaced and a cheap bootstrap (tests only)."""
    data = CFG.model_dump(mode="json")
    data["bootstrap"]["samples"] = 200
    for section, values in sections.items():
        data[section].update(values)
    return GateConfig.model_validate(data)


LOOSE = {
    "in_sample": {"lower_bound_confidence": "0.5"},
    "deflation": {
        "min_dsr_probability": "0.0001",
        "min_dsr_probability_small_family": "0.0001",
        "max_pbo": "1",
    },
    "holdout": {"min_expectancy_r": "-100", "min_lower_bound_r": "-100"},
    "robustness": {
        "min_positive_window_share": "0",
        "min_perturbed_lower_bound_r": "-100",
        "max_trade_share": "1",
        "max_pair_share": "1",
    },
    "one_slot": {"max_drawdown_share_of_risk_limit": "1", "lower_bound_confidence": "0.5"},
}


def test_synthetic_inputs_shape() -> None:
    inputs = synthetic_inputs(0.2, 400, np.random.default_rng(1))
    assert inputs.candidate == "candidate"
    assert len(inputs.in_sample) == 400
    assert inputs.in_sample_stressed == inputs.in_sample
    assert inputs.holdout_stressed is not None and len(inputs.holdout_stressed) == 80
    assert {t.r for t in inputs.in_sample} <= {2.0, -1.0}
    assert len({t.pair for t in inputs.in_sample}) == 8
    assert all(t.closed < REFERENCE_END for t in inputs.in_sample)
    assert all(t.closed >= REFERENCE_END for t in inputs.holdout_stressed)
    closes = [t.closed for t in inputs.in_sample]
    assert closes == sorted(closes)
    assert len(inputs.windows_r) == 12  # three years of calendar quarters
    assert len(inputs.perturbation_bounds) == 1
    assert inputs.baseline is None and inputs.missing_r_share == 0.0
    assert inputs.family_size == 1
    assert list(inputs.all_selecting_daily.columns) == ["candidate"]
    assert inputs.one_slot.trades == inputs.in_sample
    assert 0.0 < inputs.one_slot.max_drawdown < 1.0
    start = min(closes)
    expected = daily_r(inputs.in_sample, start, REFERENCE_END)
    got = inputs.family_daily["candidate"]
    assert got.index[0] <= expected.index[0]
    assert np.allclose(got.reindex(expected.index).to_numpy(), expected.to_numpy())
    assert got.sum() == pytest.approx(sum(t.r for t in inputs.in_sample))


def test_zero_edge_has_zero_mean_and_planted_edge_shows() -> None:
    rng = np.random.default_rng(3)
    null = synthetic_inputs(0.0, 20_000, rng)
    edge = synthetic_inputs(0.2, 20_000, rng)
    assert np.mean([t.r for t in null.in_sample]) == pytest.approx(0.0, abs=0.04)
    assert np.mean([t.r for t in edge.in_sample]) == pytest.approx(0.2, abs=0.04)


def test_one_slot_drawdown_compounds_risk_fraction() -> None:
    small = synthetic_inputs(0.0, 400, np.random.default_rng(5), risk_fraction=0.001)
    big = synthetic_inputs(0.0, 400, np.random.default_rng(5), risk_fraction=0.01)
    assert big.one_slot.max_drawdown > small.one_slot.max_drawdown


def test_null_best_of_50_selects_max_sharpe_variant() -> None:
    inputs = best_of_null_inputs(400, np.random.default_rng(7), variants=50)
    daily = inputs.all_selecting_daily
    assert daily.shape[1] == 50 and inputs.family_size == 50
    assert inputs.family_daily.equals(daily)
    sharpes = daily.mean() / daily.std(ddof=1)
    assert inputs.candidate == sharpes.idxmax()
    assert daily[inputs.candidate].sum() == pytest.approx(sum(t.r for t in inputs.in_sample))
    assert inputs.holdout_stressed is not None and len(inputs.holdout_stressed) == 80
    assert not daily.isna().any().any()


def test_loose_gate_fails_null_calibration() -> None:
    cfg = _cfg(**LOOSE)
    result = calibrate(cfg, RISK_DD, runs=12, seed=0)
    assert isinstance(result, CalibrationResult)
    assert result.null_single_pass > cfg.calibration.max_null_passes * 12 / 100
    assert result.passed is False


def test_power_counts_planted_edge_passes() -> None:
    cfg = _cfg(**LOOSE, calibration={"power_edge_r": "1.0", "runs": 4, "min_power_passes": 4})
    result = calibrate(cfg, Decimal("1"), runs=4, seed=0)
    assert result.power_pass == 4
    assert result.runs == 4
    assert result.thresholds_sha256 == cfg.thresholds_sha256()


def test_calibration_is_deterministic() -> None:
    cfg = _cfg(**LOOSE)
    a = calibrate(cfg, RISK_DD, runs=4, seed=11)
    b = calibrate(cfg, RISK_DD, runs=4, seed=11)
    assert a == b


def test_passed_scales_targets_to_runs_and_needs_full_run_count() -> None:
    always = _cfg(
        **LOOSE,
        calibration={"runs": 2, "max_null_passes": 2, "min_power_passes": 0},
    )
    assert calibrate(always, RISK_DD, runs=2, seed=0).passed is True
    assert calibrate(always, RISK_DD, runs=1, seed=0).passed is False  # fewer runs than set


def _write_result(path: Path, cfg: GateConfig, *, passed: bool = True) -> Path:
    out = path / "result.json"
    out.write_text(json.dumps({"passed": passed, "thresholds_sha256": cfg.thresholds_sha256()}))
    return out


def _gate_copy(tmp_path: Path) -> Path:
    gate = tmp_path / "gate.yaml"
    gate.write_text(GATE_YAML.read_text())
    return gate


def test_set_hash_line_keeps_comments_and_values(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    before = load_gate(gate)
    set_hash_line(gate, "calibration_sha256", "b" * 64)
    after = load_gate(gate)
    assert after.calibration_sha256 == "b" * 64
    assert after.thresholds_sha256() == before.thresholds_sha256()
    assert gate.read_text().count("#") == GATE_YAML.read_text().count("#")
    with pytest.raises(ValueError, match="hash field"):
        set_hash_line(gate, "max_pbo", "x")


def test_sign_succeeds_after_passing_calibration(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    cfg = load_gate(gate)
    set_hash_line(gate, "calibration_sha256", cfg.thresholds_sha256())
    signed = sign_gate(gate, _write_result(tmp_path, cfg))
    assert signed == cfg.thresholds_sha256()
    assert load_gate(gate).owner_approved and load_gate(gate).calibrated


def test_sign_refused_without_calibration(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    cfg = load_gate(gate)
    with pytest.raises(SignRefused, match="calibration_sha256"):
        sign_gate(gate, _write_result(tmp_path, cfg))
    assert load_gate(gate).approved_sha256 is None


def test_sign_refused_for_failed_result(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    cfg = load_gate(gate)
    set_hash_line(gate, "calibration_sha256", cfg.thresholds_sha256())
    with pytest.raises(SignRefused, match="did not pass"):
        sign_gate(gate, _write_result(tmp_path, cfg, passed=False))
    assert load_gate(gate).approved_sha256 is None


def test_sign_refused_after_threshold_edit(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    cfg = load_gate(gate)
    set_hash_line(gate, "calibration_sha256", cfg.thresholds_sha256())
    result = _write_result(tmp_path, cfg)
    gate.write_text(gate.read_text().replace('max_pbo: "0.2"', 'max_pbo: "0.25"'))
    edited = load_gate(gate)
    assert not edited.calibrated
    with pytest.raises(SignRefused, match="thresholds"):
        sign_gate(gate, result)
    assert load_gate(gate).approved_sha256 is None


def test_edit_after_signing_voids_signature_and_calibration(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    cfg = load_gate(gate)
    set_hash_line(gate, "calibration_sha256", cfg.thresholds_sha256())
    sign_gate(gate, _write_result(tmp_path, cfg))
    gate.write_text(gate.read_text().replace("cscv_splits: 16", "cscv_splits: 14"))
    edited = load_gate(gate)
    assert not edited.owner_approved and not edited.calibrated


def test_synthetic_daily_frame_has_no_gaps() -> None:
    inputs = synthetic_inputs(0.0, 400, np.random.default_rng(2))
    idx = inputs.family_daily.index
    assert isinstance(idx, pd.DatetimeIndex)
    assert (idx[1:] - idx[:-1] == pd.Timedelta(days=1)).all()
