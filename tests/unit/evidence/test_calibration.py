from __future__ import annotations

import dataclasses
import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from unsigned import unsigned_intelligence

from trading_system.evidence import calibration, daily_r
from trading_system.evidence.calibration import (
    REFERENCE_END,
    CalibrationResult,
    CalibrationWriteRefused,
    SignRefused,
    best_of_null_inputs,
    calibrate,
    calibration_key,
    clustered_null_inputs,
    failed_targets,
    record_calibration,
    set_hash_line,
    sign_gate,
    synthetic_inputs,
)
from trading_system.evidence.gate import GateConfig, load_gate

ROOT = Path(__file__).resolve().parents[3]
GATE_YAML = unsigned_intelligence() / "gate.yaml"
CFG = load_gate(GATE_YAML)
RISK_DD = Decimal("0.05")
RISK_RPT = Decimal("0.0025")
WM = 3  # window months
PERIOD: dict[str, int] = {"window_months": WM, "trades_per_year": 133, "holdout_days": 364}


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
    "holdout": {"min_expectancy_r": "-100"},
    "robustness": {
        "min_positive_window_share": "0",
        "min_perturbed_lower_bound_r": "-100",
        "max_trade_share": "1",
        "min_best_pair_out_bound_r": "-100",
    },
    "one_slot": {"max_drawdown_share_of_risk_limit": "1", "lower_bound_confidence": "0.5"},
}


def test_synthetic_inputs_shape() -> None:
    inputs = synthetic_inputs(0.2, 600, np.random.default_rng(1), **PERIOD)
    assert inputs.candidate == "candidate"
    assert len(inputs.in_sample) == 600
    assert inputs.in_sample_stressed == inputs.in_sample
    assert inputs.holdout_stressed is not None and len(inputs.holdout_stressed) == 133
    assert {t.r for t in inputs.in_sample} <= {2.0, -1.0}
    assert len({t.pair for t in inputs.in_sample}) == 8
    assert all(t.closed < REFERENCE_END for t in inputs.in_sample)
    assert all(t.closed >= REFERENCE_END for t in inputs.holdout_stressed)
    closes = [t.closed for t in inputs.in_sample]
    assert closes == sorted(closes)
    assert len(inputs.windows_r) == 18  # 4.5 years; the last days join the last quarter
    assert len(inputs.perturbation_bounds) == 1
    assert inputs.baseline is None and inputs.missing_r_share == 0.0
    assert inputs.family_size == 1
    assert list(inputs.all_selecting_daily.columns) == ["candidate"]
    assert inputs.one_slot.trades == inputs.in_sample
    assert 0.0 < inputs.one_slot.typical_year_drawdown <= inputs.one_slot.max_drawdown < 1.0
    start = min(closes)
    expected = daily_r(inputs.in_sample, start, REFERENCE_END)
    got = inputs.family_daily["candidate"]
    assert got.index[0] <= expected.index[0]
    assert np.allclose(got.reindex(expected.index).to_numpy(), expected.to_numpy())
    assert got.sum() == pytest.approx(sum(t.r for t in inputs.in_sample))


@pytest.mark.parametrize("name", ["single", "best", "clustered"])
def test_every_scenario_has_the_same_period_and_counts(name: str) -> None:
    rng = np.random.default_rng(9)
    inputs = {
        "single": lambda: synthetic_inputs(0.0, 600, rng, **PERIOD),
        "best": lambda: best_of_null_inputs(600, rng, variants=3, **PERIOD),
        "clustered": lambda: clustered_null_inputs(600, rng, **PERIOD),
    }[name]()
    holdout = inputs.holdout_stressed
    assert holdout is not None
    assert (len(inputs.in_sample), len(holdout)) == (600, 133)  # 364 days at 133 a year
    first = REFERENCE_END - timedelta(days=365.25 * 600 / 133)
    assert all(first <= t.closed < REFERENCE_END for t in inputs.in_sample)
    assert min(t.closed for t in inputs.in_sample) < first + timedelta(days=60)
    assert all(REFERENCE_END <= t.closed < REFERENCE_END + timedelta(days=364) for t in holdout)


def test_calibrate_uses_the_configured_rate_and_holdout_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []
    real = calibration.synthetic_inputs

    def spy(*a: Any, **kw: Any) -> Any:
        seen.append(kw)
        return real(*a, **kw)

    monkeypatch.setattr(calibration, "synthetic_inputs", spy)
    calibrate(_cfg(calibration={"trades_per_year": 200}), RISK_DD, RISK_RPT, runs=1, seed=0)
    assert {(kw["trades_per_year"], kw["holdout_days"]) for kw in seen} == {(200, 364)}


def test_zero_edge_has_zero_mean_and_planted_edge_shows() -> None:
    rng = np.random.default_rng(3)
    null = synthetic_inputs(0.0, 20_000, rng, **PERIOD)
    edge = synthetic_inputs(0.2, 20_000, rng, **PERIOD)
    assert np.mean([t.r for t in null.in_sample]) == pytest.approx(0.0, abs=0.04)
    assert np.mean([t.r for t in edge.in_sample]) == pytest.approx(0.2, abs=0.04)


def test_one_slot_drawdown_compounds_risk_fraction() -> None:
    small = synthetic_inputs(0.0, 600, np.random.default_rng(5), risk_fraction=0.001, **PERIOD)
    big = synthetic_inputs(0.0, 600, np.random.default_rng(5), risk_fraction=0.01, **PERIOD)
    assert big.one_slot.max_drawdown > small.one_slot.max_drawdown


def test_null_best_of_50_selects_max_sharpe_variant() -> None:
    inputs = best_of_null_inputs(600, np.random.default_rng(7), variants=50, **PERIOD)
    daily = inputs.all_selecting_daily
    assert daily.shape[1] == 50 and inputs.family_size == 50
    assert inputs.family_daily.equals(daily)
    sharpes = daily.mean() / daily.std(ddof=1)
    assert inputs.candidate == sharpes.idxmax()
    assert daily[inputs.candidate].sum() == pytest.approx(sum(t.r for t in inputs.in_sample))
    assert inputs.holdout_stressed is not None and len(inputs.holdout_stressed) == 133
    assert not daily.isna().any().any()


def test_loose_gate_fails_null_calibration() -> None:
    # 12 runs configured, so the runs rule cannot be the reason; at 12 runs the repo's 5 in
    # 100 null rate rounds to 0 passes; power target 0 so only null targets can fail.
    targets = {"runs": 12, "max_null_passes": 0, "max_null_clustered_passes": 0}
    cfg = _cfg(**LOOSE, calibration=targets | {"min_power_passes": 0})
    result = calibrate(cfg, RISK_DD, RISK_RPT, runs=12, seed=0)
    assert isinstance(result, CalibrationResult)
    assert result.null_single_pass > 0 and result.null_best_of_50_pass > 0
    assert result.passed is False
    names = {f.split(":")[0] for f in failed_targets(cfg, result)}
    assert {"null_single", "null_best_of_50"} <= names
    assert names <= {"null_single", "null_best_of_50", "null_clustered"}  # not runs, not power


def test_power_counts_planted_edge_passes() -> None:
    cfg = _cfg(**LOOSE, calibration={"power_edge_r": "1.0", "runs": 4, "min_power_passes": 4})
    result = calibrate(cfg, Decimal("1"), RISK_RPT, runs=4, seed=0)
    assert result.power_pass == 4
    assert result.runs == 4
    assert result.thresholds_sha256 == cfg.thresholds_sha256()


def test_calibration_is_deterministic() -> None:
    cfg = _cfg(**LOOSE)
    a = calibrate(cfg, RISK_DD, RISK_RPT, runs=4, seed=11)
    b = calibrate(cfg, RISK_DD, RISK_RPT, runs=4, seed=11)
    assert a == b


def test_passed_scales_targets_to_runs_and_needs_full_run_count() -> None:
    always = _cfg(
        **LOOSE,
        calibration={
            "runs": 2,
            "max_null_passes": 2,
            "max_null_clustered_passes": 2,
            "min_power_passes": 0,
        },
    )
    assert calibrate(always, RISK_DD, RISK_RPT, runs=2, seed=0).passed is True
    assert (
        calibrate(always, RISK_DD, RISK_RPT, runs=1, seed=0).passed is False
    )  # fewer runs than set


def _write_result(
    path: Path,
    cfg: GateConfig,
    *,
    counts: tuple[int, int, int, int] = (0, 0, 0, 1000),
    passed: bool | None = None,
    runs: int = 1000,
    risk: tuple[Decimal, Decimal] = (RISK_DD, RISK_RPT),
) -> Path:
    """A calibration JSON as ``write_reports`` writes it; ``passed`` defaults to the truth."""
    result = CalibrationResult(
        *counts,
        runs=runs,
        thresholds_sha256=cfg.thresholds_sha256(),
        risk_max_drawdown=str(risk[0]),
        risk_per_trade=str(risk[1]),
        calibration_sha256=calibration_key(cfg, *risk),
        passed=False,
    )
    result.passed = not failed_targets(cfg, result) if passed is None else passed
    out = path / "result.json"
    out.write_text(json.dumps(dataclasses.asdict(result)))
    return out


def _gate_copy(tmp_path: Path) -> Path:
    gate = tmp_path / "gate.yaml"
    gate.write_text(GATE_YAML.read_text())
    return gate


def _calibrated_copy(tmp_path: Path) -> Path:
    gate = _gate_copy(tmp_path)
    set_hash_line(gate, "calibration_sha256", calibration_key(load_gate(gate), RISK_DD, RISK_RPT))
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


def test_calibration_key_binds_thresholds_and_both_risk_values() -> None:
    key = calibration_key(CFG, RISK_DD, RISK_RPT)
    assert len(key) == 64 and key != CFG.thresholds_sha256()
    assert key == calibration_key(CFG, Decimal("0.050"), Decimal("0.00250"))  # same values
    assert key != calibration_key(CFG, Decimal("0.06"), RISK_RPT)
    assert key != calibration_key(CFG, RISK_DD, Decimal("0.005"))
    assert key != calibration_key(_cfg(), RISK_DD, RISK_RPT)  # other thresholds
    assert CFG.calibrated_for(RISK_DD, RISK_RPT) is False
    calibrated = CFG.model_copy(update={"calibration_sha256": key})
    assert calibrated.calibrated_for(RISK_DD, RISK_RPT)
    assert not calibrated.calibrated_for(RISK_DD, Decimal("0.005"))


def test_gate_code_version_voids_calibration_and_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trading_system.evidence import gate as gate_module

    key = calibration_key(CFG, RISK_DD, RISK_RPT)
    thresholds = CFG.thresholds_sha256()
    signed = CFG.model_copy(update={"calibration_sha256": key, "approved_sha256": thresholds})
    assert signed.calibrated_for(RISK_DD, RISK_RPT) and signed.owner_approved
    monkeypatch.setattr(gate_module, "GATE_CODE_VERSION", gate_module.GATE_CODE_VERSION + ".1")
    assert calibration_key(CFG, RISK_DD, RISK_RPT) != key
    assert CFG.thresholds_sha256() != thresholds
    assert not signed.calibrated_for(RISK_DD, RISK_RPT)
    assert not signed.owner_approved


def test_calibrate_uses_risk_per_trade_and_cfg_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    for name in ("synthetic_inputs", "best_of_null_inputs", "clustered_null_inputs"):
        real = getattr(calibration, name)

        def spy(*a: Any, _real: Any = real, **kw: Any) -> Any:
            seen.append(kw)
            return _real(*a, **kw)

        monkeypatch.setattr(calibration, name, spy)
    cfg = _cfg(robustness={"window_months": 6})
    result = calibrate(cfg, RISK_DD, Decimal("0.004"), runs=1, seed=0)
    assert len(seen) == 4  # null single, best-of, clustered, power
    assert {kw["risk_fraction"] for kw in seen} == {0.004}
    assert {kw["window_months"] for kw in seen} == {6}
    assert result.risk_max_drawdown == "0.05" and result.risk_per_trade == "0.004"
    assert result.calibration_sha256 == calibration_key(cfg, RISK_DD, Decimal("0.004"))


def test_windows_follow_window_months() -> None:
    six = synthetic_inputs(0.0, 600, np.random.default_rng(1), **(PERIOD | {"window_months": 6}))
    assert len(six.windows_r) == 9
    assert not hasattr(calibration, "WINDOW_MONTHS")


def test_clustered_null_is_bursty_with_week_shocks_and_zero_edge() -> None:
    rng = np.random.default_rng(4)
    inputs = clustered_null_inputs(600, rng, **PERIOD)
    assert inputs.candidate == "candidate" and inputs.family_size == 1
    assert list(inputs.all_selecting_daily.columns) == ["candidate"]
    assert len(inputs.in_sample) == 600
    assert inputs.holdout_stressed is not None and len(inputs.holdout_stressed) == 133
    assert {t.r for t in inputs.in_sample} <= {2.0, -1.0}
    weeks = pd.Series(
        1,
        index=[
            pd.Timestamp(t.closed).tz_localize(None).to_period("W-SUN") for t in inputs.in_sample
        ],
    )
    per_week = (
        weeks.groupby(level=0)
        .sum()
        .reindex(pd.period_range(weeks.index.min(), weeks.index.max(), freq="W-SUN"), fill_value=0)
    )
    assert per_week.var() > 3 * per_week.mean()  # bursts: heavily overdispersed counts
    # zero true edge: averaged over many independent draws the mean R is 0 (a single draw
    # is noisy because whole weeks share the shock)
    start, end = calibration._period(3.0)
    rng = np.random.default_rng(5)
    means = [
        np.mean(calibration._draw_clustered(400, rng, start, end, pairs=8).r) for _ in range(400)
    ]
    assert np.mean(means) == pytest.approx(0.0, abs=0.03)


def test_clustered_week_shock_moves_win_rate_by_a_tenth() -> None:
    rng = np.random.default_rng(6)
    draw = calibration._draw_clustered(200_000, rng, *calibration._period(3.0), pairs=8)
    wins = draw.r == 2.0
    rates = [
        wins[draw.week == w].mean() for w in np.unique(draw.week) if (draw.week == w).sum() > 400
    ]
    assert rates and all(
        abs(r - (1 / 3 + 0.1)) < 0.05 or abs(r - (1 / 3 - 0.1)) < 0.05 for r in rates
    )


def test_failed_targets_include_null_clustered() -> None:
    cfg = _cfg()
    result = CalibrationResult(
        0, 0, 60, 1000, 1000, cfg.thresholds_sha256(), "0.05", "0.0025", "", False
    )
    failed = failed_targets(cfg, result)
    assert [f.split(":")[0] for f in failed] == ["null_clustered"]


def test_sign_succeeds_after_passing_calibration(tmp_path: Path) -> None:
    gate = _calibrated_copy(tmp_path)
    cfg = load_gate(gate)
    signed = sign_gate(gate, _write_result(tmp_path, cfg), RISK_DD, RISK_RPT)
    assert signed == cfg.thresholds_sha256()
    after = load_gate(gate)
    assert after.owner_approved and after.calibrated_for(RISK_DD, RISK_RPT)


def test_sign_refused_without_calibration(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    cfg = load_gate(gate)
    with pytest.raises(SignRefused, match="calibration_sha256"):
        sign_gate(gate, _write_result(tmp_path, cfg), RISK_DD, RISK_RPT)
    assert load_gate(gate).approved_sha256 is None


def test_sign_refused_when_calibration_hash_is_only_the_thresholds_hash(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    cfg = load_gate(gate)
    set_hash_line(gate, "calibration_sha256", cfg.thresholds_sha256())
    with pytest.raises(SignRefused, match="calibration_sha256"):
        sign_gate(gate, _write_result(tmp_path, cfg), RISK_DD, RISK_RPT)
    assert load_gate(gate).approved_sha256 is None


@pytest.mark.parametrize(
    "risk", [(Decimal("0.06"), RISK_RPT), (RISK_DD, Decimal("0.005"))], ids=["max_dd", "per_trade"]
)
def test_sign_refused_after_risk_change(tmp_path: Path, risk: tuple[Decimal, Decimal]) -> None:
    gate = _calibrated_copy(tmp_path)
    result = _write_result(tmp_path, load_gate(gate))
    with pytest.raises(SignRefused, match="risk"):
        sign_gate(gate, result, *risk)
    assert load_gate(gate).approved_sha256 is None


def test_sign_refused_for_failed_result(tmp_path: Path) -> None:
    gate = _calibrated_copy(tmp_path)
    cfg = load_gate(gate)
    with pytest.raises(SignRefused, match="did not pass"):
        sign_gate(gate, _write_result(tmp_path, cfg, passed=False), RISK_DD, RISK_RPT)
    assert load_gate(gate).approved_sha256 is None


@pytest.mark.parametrize(
    "counts", [(51, 0, 0, 1000), (0, 51, 0, 1000), (0, 0, 51, 1000), (0, 0, 0, 799)]
)
def test_sign_refused_for_forged_passed_flag(
    tmp_path: Path, counts: tuple[int, int, int, int]
) -> None:
    gate = _calibrated_copy(tmp_path)
    cfg = load_gate(gate)
    forged = _write_result(tmp_path, cfg, counts=counts, passed=True)
    with pytest.raises(SignRefused, match="counts"):
        sign_gate(gate, forged, RISK_DD, RISK_RPT)
    assert load_gate(gate).approved_sha256 is None


def test_sign_refused_for_forged_run_count(tmp_path: Path) -> None:
    gate = _calibrated_copy(tmp_path)
    forged = _write_result(tmp_path, load_gate(gate), counts=(0, 0, 0, 100), runs=100, passed=True)
    with pytest.raises(SignRefused, match="counts"):
        sign_gate(gate, forged, RISK_DD, RISK_RPT)


def test_sign_refused_for_result_missing_counts(tmp_path: Path) -> None:
    gate = _calibrated_copy(tmp_path)
    cfg = load_gate(gate)
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"passed": True, "thresholds_sha256": cfg.thresholds_sha256()}))
    with pytest.raises(SignRefused):
        sign_gate(gate, bare, RISK_DD, RISK_RPT)


def test_sign_refused_after_threshold_edit(tmp_path: Path) -> None:
    gate = _calibrated_copy(tmp_path)
    result = _write_result(tmp_path, load_gate(gate))
    gate.write_text(gate.read_text().replace('max_pbo: "0.2"', 'max_pbo: "0.25"'))
    assert not load_gate(gate).calibrated_for(RISK_DD, RISK_RPT)
    with pytest.raises(SignRefused, match="thresholds"):
        sign_gate(gate, result, RISK_DD, RISK_RPT)
    assert load_gate(gate).approved_sha256 is None


def test_edit_after_signing_voids_signature_and_calibration(tmp_path: Path) -> None:
    gate = _calibrated_copy(tmp_path)
    sign_gate(gate, _write_result(tmp_path, load_gate(gate)), RISK_DD, RISK_RPT)
    gate.write_text(gate.read_text().replace("cscv_splits: 16", "cscv_splits: 14"))
    edited = load_gate(gate)
    assert not edited.owner_approved and not edited.calibrated_for(RISK_DD, RISK_RPT)


def _result_for(cfg: GateConfig) -> CalibrationResult:
    key = calibration_key(cfg, RISK_DD, RISK_RPT)
    return CalibrationResult(
        0, 0, 0, 1000, 1000, cfg.thresholds_sha256(), "0.05", "0.0025", key, True
    )


def test_record_calibration_writes_the_key(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    record_calibration(gate, _result_for(load_gate(gate)))
    assert load_gate(gate).calibrated_for(RISK_DD, RISK_RPT)


def test_record_calibration_refuses_if_thresholds_changed_during_run(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    result = _result_for(load_gate(gate))
    gate.write_text(gate.read_text().replace("cscv_splits: 16", "cscv_splits: 14"))
    before = gate.read_text()
    with pytest.raises(CalibrationWriteRefused, match="changed during"):
        record_calibration(gate, result)
    assert gate.read_text() == before


def test_record_calibration_refuses_a_failed_result(tmp_path: Path) -> None:
    gate = _gate_copy(tmp_path)
    result = _result_for(load_gate(gate))
    result.passed = False
    with pytest.raises(CalibrationWriteRefused):
        record_calibration(gate, result)
    assert load_gate(gate).calibration_sha256 is None


def test_synthetic_daily_frame_has_no_gaps() -> None:
    inputs = synthetic_inputs(0.0, 600, np.random.default_rng(2), **PERIOD)
    idx = inputs.family_daily.index
    assert isinstance(idx, pd.DatetimeIndex)
    assert (idx[1:] - idx[:-1] == pd.Timedelta(days=1)).all()


def test_calibration_inputs_carry_passing_parity() -> None:
    from trading_system.evidence.parity import ParityResult

    for build in (
        lambda: synthetic_inputs(0.2, 600, np.random.default_rng(1), **PERIOD),
        lambda: best_of_null_inputs(600, np.random.default_rng(7), variants=4, **PERIOD),
        lambda: clustered_null_inputs(600, np.random.default_rng(3), **PERIOD),
    ):
        inputs = build()
        n = len(inputs.in_sample)
        assert inputs.parity == ParityResult(n, n, n, 1.0, 0.0, 0.0, 0.0, [], [])


def test_set_hash_line_other_fields(tmp_path: Path) -> None:
    path = tmp_path / "other.yaml"
    path.write_text("# kept\napproved_sha256: null\nx: 1\n")
    set_hash_line(path, "approved_sha256", "c" * 64, fields=("approved_sha256",))
    assert path.read_text() == f"# kept\napproved_sha256: {'c' * 64}\nx: 1\n"
    with pytest.raises(ValueError, match="hash field"):
        set_hash_line(path, "calibration_sha256", "c" * 64, fields=("approved_sha256",))
    assert calibration._stored_result is calibration.stored_result
