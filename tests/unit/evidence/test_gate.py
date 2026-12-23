from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from unsigned import unsigned_intelligence

from trading_system.config.risk import load_risk_config
from trading_system.evidence import TradeR, expectancy_lower_bound
from trading_system.evidence.gate import (
    GATE_CODE_VERSION,
    GateConfig,
    GateInputs,
    GateVerdict,
    OneSlotResult,
    Verdict,
    evaluate_gate,
    load_gate,
)
from trading_system.evidence.parity import ParityResult

ROOT = Path(__file__).resolve().parents[3]
CFG = load_gate(unsigned_intelligence() / "gate.yaml")
RISK_DD = Decimal("0.05")
START = datetime(2023, 1, 2, 9, tzinfo=UTC)
ALL_CHECKS = {
    "in_sample_trades",
    "holdout_trades",
    "missing_r_share",
    "holdout_present",
    "in_sample_lower_bound",
    "dsr",
    "pbo",
    "holdout_expectancy",
    "positive_windows",
    "perturbations",
    "trade_share",
    "best_pair_out",
    "one_slot_drawdown",
    "one_slot_lower_bound",
    "one_slot_vs_baseline",
    "parity",
}


def _parity(
    n: int = 40,
    share: float = 1.0,
    diff: float | None = 0.01,
    freqtrade: int | None = None,
) -> ParityResult:
    ft = n if freqtrade is None else freqtrade
    return ParityResult(n, ft, round(n * share), share, 0.3, 0.3, diff, [], [])


def _trades(n: int, start: datetime = START, step_hours: float = 40.0) -> list[TradeR]:
    """+2, +2, -1 repeating (mean 1 R), spread over 8 pairs and many weeks."""
    return [
        TradeR(
            f"P{i % 8}/USDT", start + timedelta(hours=step_hours * i), -1.0 if i % 3 == 2 else 2.0
        )
        for i in range(n)
    ]


def _daily(sr: float, rows: int = 1000, seed: int = 1) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=rows)
    return (x - x.mean()) / x.std(ddof=1) + sr


def _noise(cols: int, rows: int = 1000, seed: int = 2) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(rows, cols))


def _family(rows: int = 1000) -> pd.DataFrame:
    data = np.column_stack([_daily(0.5, rows), _noise(15, rows)])
    return pd.DataFrame(data, columns=["cand"] + [f"v{i}" for i in range(15)])


def _inputs(**changes: object) -> GateInputs:
    trades = _trades(600)
    base = GateInputs(
        candidate="cand",
        in_sample=trades,
        in_sample_stressed=trades,
        holdout_stressed=_trades(80, START + timedelta(days=1100)),
        windows_r=[0.5] * 12,
        perturbation_bounds=[0.3, 0.2],
        family_daily=_family(),
        all_selecting_daily=pd.DataFrame({"cand": _daily(0.1)}),
        family_size=16,
        one_slot=OneSlotResult(trades=trades, max_drawdown=0.02, typical_year_drawdown=0.02),
        baseline=None,
        missing_r_share=0.0,
        parity=_parity(),
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def _slot(trades: list[TradeR], drawdown: float) -> OneSlotResult:
    return OneSlotResult(trades, max_drawdown=drawdown, typical_year_drawdown=drawdown)


def _run(inputs: GateInputs, risk: Decimal = RISK_DD, cfg: GateConfig = CFG) -> GateVerdict:
    return evaluate_gate(inputs, cfg, risk)


def _check(result: GateVerdict, name: str) -> dict[str, object]:
    return next(c for c in result.checks if c["check"] == name)


def _failed(result: GateVerdict) -> set[str]:
    return {str(c["check"]) for c in result.checks if not c["passed"]}


def test_fixture_passes_and_lists_every_check() -> None:
    result = _run(_inputs())
    assert _failed(result) == set()
    assert result.verdict is Verdict.PASS
    assert {c["check"] for c in result.checks} == ALL_CHECKS
    assert all(set(c) == {"check", "threshold", "measured", "passed"} for c in result.checks)
    assert _check(result, "parity")["threshold"] == (
        "≥ 0.95 trade match, |Δ expectancy| < 0.05 R, ≥ 30 trades"
    )
    assert _check(result, "parity")["measured"] == {
        "screener_trades": 40,
        "freqtrade_trades": 40,
        "matched": 40,
        "match_share": 1.0,
        "expectancy_diff_r": 0.01,
    }


def test_too_few_trades_is_insufficient() -> None:
    trades = _trades(599)
    result = _run(_inputs(in_sample=trades, in_sample_stressed=trades))
    assert result.verdict is Verdict.INSUFFICIENT
    assert _check(result, "in_sample_trades") == {
        "check": "in_sample_trades",
        "threshold": ">= 600",
        "measured": 599,
        "passed": False,
    }
    assert {c["check"] for c in result.checks} == ALL_CHECKS


def test_too_few_holdout_trades_is_insufficient() -> None:
    result = _run(_inputs(holdout_stressed=_trades(29, START + timedelta(days=1100))))
    assert result.verdict is Verdict.INSUFFICIENT
    assert "holdout_trades" in _failed(result)


def test_insufficient_wins_over_fail() -> None:
    trades = _trades(599)
    result = _run(_inputs(in_sample=trades, in_sample_stressed=trades, perturbation_bounds=[-1.0]))
    assert result.verdict is Verdict.INSUFFICIENT


def test_bootstrap_with_one_week_is_insufficient() -> None:
    trades = _trades(600, step_hours=0.2)  # 120 hours: all inside one Monday-start week
    result = _run(_inputs(in_sample=trades, in_sample_stressed=trades))
    assert result.verdict is Verdict.INSUFFICIENT
    check = _check(result, "in_sample_lower_bound")
    assert check["measured"] is None and check["passed"] is False


def test_lower_bound_must_be_positive() -> None:
    stressed = [replace(t, r=t.r - 1.2) for t in _trades(600)]
    result = _run(_inputs(in_sample_stressed=stressed))
    assert result.verdict is Verdict.FAIL
    # no edge left at stressed costs: none without the best pair either
    assert _failed(result) == {"in_sample_lower_bound", "best_pair_out"}
    assert float(_check(result, "in_sample_lower_bound")["measured"]) <= 0  # type: ignore[arg-type]


def test_lower_bound_uses_configured_bootstrap() -> None:
    result = _run(_inputs())
    expected = expectancy_lower_bound(_trades(600), 0.95, n_boot=10_000, seed=0)
    assert _check(result, "in_sample_lower_bound")["measured"] == pytest.approx(expected)


def test_dsr_uses_effective_not_raw_trials() -> None:
    cand = _daily(0.1)
    identical = pd.DataFrame({"cand": cand} | {f"v{i}": cand for i in range(49)})
    noisy = pd.DataFrame(
        np.column_stack([cand, _noise(49)]), columns=["cand"] + [f"v{i}" for i in range(49)]
    )
    same = _run(_inputs(all_selecting_daily=identical))
    independent = _run(_inputs(all_selecting_daily=noisy))
    assert same.verdict is Verdict.PASS
    assert independent.verdict is Verdict.FAIL
    assert _failed(independent) == {"dsr"}


def test_small_family_needs_stricter_dsr() -> None:
    selecting = pd.DataFrame({"cand": _daily(0.056)})
    ok = _run(_inputs(all_selecting_daily=selecting))
    dsr = float(_check(ok, "dsr")["measured"])  # type: ignore[arg-type]
    assert 0.95 < dsr < 0.975  # about 0.96
    assert ok.verdict is Verdict.PASS
    small_family = _family().iloc[:, :15]
    small = _run(_inputs(all_selecting_daily=selecting, family_daily=small_family, family_size=15))
    assert small.verdict is Verdict.FAIL
    assert _failed(small) == {"dsr"}
    assert _check(small, "dsr")["threshold"] == ">= 0.975"


def test_pbo_above_limit_fails() -> None:
    noise = pd.DataFrame(_noise(16, seed=7), columns=[f"v{i}" for i in range(16)])
    result = _run(_inputs(family_daily=noise))
    assert result.verdict is Verdict.FAIL
    assert _failed(result) == {"pbo"}
    assert float(_check(result, "pbo")["measured"]) > 0.2  # type: ignore[arg-type]


def test_pbo_not_applicable_for_small_family() -> None:
    noise = pd.DataFrame(_noise(15, seed=7), columns=[f"v{i}" for i in range(15)])
    result = _run(_inputs(family_daily=noise, family_size=15))
    check = _check(result, "pbo")
    assert check["passed"] is True
    assert check["measured"] == "not applicable: family < 16 (stricter DSR applies)"


def test_holdout_needs_only_a_positive_mean() -> None:
    at = START + timedelta(days=1100)
    flat = [TradeR("P0/USDT", at + timedelta(days=4 * i), 1.0 - 2.0 * (i % 2)) for i in range(80)]
    result = _run(_inputs(holdout_stressed=flat))  # mean exactly 0
    assert result.verdict is Verdict.FAIL
    assert _failed(result) == {"holdout_expectancy"}

    slightly = [replace(t, r=t.r + 0.01) for t in flat]  # far too noisy for any lower bound
    assert expectancy_lower_bound(slightly, 0.80) <= 0
    assert _run(_inputs(holdout_stressed=slightly)).verdict is Verdict.PASS


def test_missing_holdout_fails() -> None:
    result = _run(_inputs(holdout_stressed=None))
    assert result.verdict is Verdict.FAIL
    assert "holdout_present" in _failed(result)
    assert {c["check"] for c in result.checks} == ALL_CHECKS


def test_windows_60pct_positive() -> None:
    ok = _run(_inputs(windows_r=[1.0, 1.0, 1.0, -1.0, None]))
    assert ok.verdict is Verdict.PASS
    assert _check(ok, "positive_windows")["measured"] == pytest.approx(0.6)
    bad = _run(_inputs(windows_r=[1.0, 1.0, None, 0.0, -1.0]))
    assert bad.verdict is Verdict.FAIL
    assert _failed(bad) == {"positive_windows"}


def test_perturbation_bound_negative_fails() -> None:
    result = _run(_inputs(perturbation_bounds=[0.3, -0.01, 0.0]))
    assert result.verdict is Verdict.FAIL
    assert _failed(result) == {"perturbations"}
    assert _run(_inputs(perturbation_bounds=[0.0])).verdict is Verdict.PASS
    assert _run(_inputs(perturbation_bounds=[])).verdict is Verdict.PASS


def test_single_trade_share_over_10pct_fails() -> None:
    trades = _trades(600)
    trades[0] = replace(trades[0], r=90.0)
    result = _run(_inputs(in_sample=trades))
    assert result.verdict is Verdict.FAIL
    assert _failed(result) == {"trade_share"}


def test_trade_share_fails_without_positive_net() -> None:
    losing = [replace(t, r=-1.0) for t in _trades(600)]
    result = _run(_inputs(in_sample=losing))
    assert _failed(result) == {"trade_share"}


def test_best_pair_out() -> None:
    """All the profit comes from P0: without it the other seven pairs lose."""
    trades = _trades(600)
    one_pair = [replace(t, r=5.0 if t.pair == "P0/USDT" else t.r - 1.2) for t in trades]
    result = _run(_inputs(in_sample_stressed=one_pair))
    assert result.verdict is Verdict.FAIL
    assert _failed(result) == {"best_pair_out"}
    check = _check(result, "best_pair_out")
    rest = [t for t in one_pair if t.pair != "P0/USDT"]
    assert check["measured"] == pytest.approx(expectancy_lower_bound(rest, 0.80))
    assert check["threshold"] == "0.80 one-sided bound without the best pair > 0 R"


def test_best_pair_tie_goes_to_the_first_name() -> None:
    """A and B earn the same net R, A steadily and B in swings; C loses a little."""
    pattern = [("A", 1.0), ("B", 5.0), ("A", 1.0), ("B", -3.0), ("C", -0.5)]
    trades = [
        replace(t, pair=f"{pattern[i % 5][0]}/USDT", r=pattern[i % 5][1])
        for i, t in enumerate(_trades(600))
    ]
    without = {
        pair: expectancy_lower_bound([t for t in trades if t.pair != f"{pair}/USDT"], 0.80)
        for pair in "AB"
    }
    assert without["A"] != pytest.approx(without["B"])
    result = _run(_inputs(in_sample_stressed=trades))
    assert _check(result, "best_pair_out")["measured"] == pytest.approx(without["A"])


def test_single_pair_strategy_fails_best_pair_out() -> None:
    trades = [replace(t, pair="BTC/USDT") for t in _trades(600)]
    result = _run(_inputs(in_sample=trades, in_sample_stressed=trades))
    assert result.verdict is Verdict.FAIL  # not INSUFFICIENT: more trades would not help
    assert _failed(result) == {"best_pair_out"}
    assert _check(result, "best_pair_out")["measured"] is None


def test_typical_year_drawdown_limit() -> None:
    trades = _trades(600)
    bad = _run(_inputs(one_slot=OneSlotResult(trades, 0.09, 0.041)), Decimal("0.05"))
    assert bad.verdict is Verdict.FAIL
    assert _failed(bad) == {"one_slot_drawdown"}
    check = _check(bad, "one_slot_drawdown")
    assert check["threshold"] == "median 12-month drawdown <= 0.040" and check["measured"] == 0.041
    # the drawdown over the whole history is not what is limited
    ok = _run(_inputs(one_slot=OneSlotResult(trades, 0.09, 0.039)), Decimal("0.05"))
    assert ok.verdict is Verdict.PASS


def test_one_slot_lower_bound_must_be_positive() -> None:
    losing = [replace(t, r=t.r - 1.2) for t in _trades(600)]
    result = _run(_inputs(one_slot=_slot(losing, 0.02)))
    assert "one_slot_lower_bound" in _failed(result)


def test_candidate_must_not_worsen_baseline() -> None:
    trades = _trades(600)
    better = [replace(t, r=t.r + 0.5) for t in trades]
    worse = [replace(t, r=t.r - 0.5) for t in trades]
    lowers_expectancy = _run(_inputs(baseline=_slot(better, 0.02)))
    assert _failed(lowers_expectancy) == {"one_slot_vs_baseline"}
    raises_drawdown = _run(_inputs(baseline=_slot(worse, 0.01)))
    assert _failed(raises_drawdown) == {"one_slot_vs_baseline"}
    improves = _run(_inputs(baseline=_slot(worse, 0.02)))
    assert improves.verdict is Verdict.PASS


def test_empty_baseline_compares_with_cash() -> None:
    result = _run(_inputs(baseline=None))
    check = _check(result, "one_slot_vs_baseline")
    assert check["passed"] is True and check["measured"] == "vs cash"
    losing = [replace(t, r=-0.1) for t in _trades(600)]
    result = _run(_inputs(baseline=None, one_slot=_slot(losing, 0.02)))
    assert result.verdict is Verdict.FAIL
    assert "one_slot_lower_bound" in _failed(result)


def test_missing_r_over_5pct_is_insufficient() -> None:
    assert _run(_inputs(missing_r_share=0.05)).verdict is Verdict.PASS
    result = _run(_inputs(missing_r_share=0.06))
    assert result.verdict is Verdict.INSUFFICIENT
    assert _failed(result) == {"missing_r_share"}


def test_thresholds_hash_ignores_signatures() -> None:
    signed = CFG.model_copy(update={"approved_sha256": "a" * 64, "calibration_sha256": "b" * 64})
    assert signed.thresholds_sha256() == CFG.thresholds_sha256()
    edited = CFG.model_copy(
        update={"sample": CFG.sample.model_copy(update={"min_in_sample_trades": 601})}
    )
    assert edited.thresholds_sha256() != CFG.thresholds_sha256()
    reseeded = CFG.model_copy(update={"bootstrap": CFG.bootstrap.model_copy(update={"seed": 1})})
    assert reseeded.thresholds_sha256() != CFG.thresholds_sha256()
    assert not CFG.owner_approved
    assert not CFG.calibrated_for(Decimal("0.05"), Decimal("0.0025"))
    approved = CFG.model_copy(update={"approved_sha256": CFG.thresholds_sha256()})
    assert approved.owner_approved


def test_shipped_signature_is_absent_or_current() -> None:
    """A changed threshold or risk value never ships under the old hash lines."""
    cfg = load_gate(ROOT / "config/intelligence/gate.yaml")
    risk = load_risk_config(ROOT / "config/risk/provisional.yaml")
    key = cfg.calibration_key(risk.max_drawdown, risk.risk_per_trade)
    assert cfg.approved_sha256 in (None, cfg.thresholds_sha256())
    assert cfg.calibration_sha256 in (None, key)
    assert cfg.approved_sha256 is None or cfg.calibration_sha256 == key


def test_gate_yaml_loads() -> None:
    cfg = load_gate(ROOT / "config/intelligence/gate.yaml")
    assert cfg.sample.min_in_sample_trades == 600
    assert cfg.sample.min_holdout_trades == 30
    assert cfg.sample.max_missing_r_share == Decimal("0.05")
    assert (cfg.bootstrap.samples, cfg.bootstrap.seed) == (10_000, 0)
    assert cfg.in_sample.lower_bound_confidence == Decimal("0.95")
    assert cfg.in_sample.stress_fee_multiplier == Decimal("2")
    assert cfg.in_sample.stress_slippage_multiplier == Decimal("3")
    assert cfg.deflation.min_dsr_probability == Decimal("0.95")
    assert cfg.deflation.min_dsr_probability_small_family == Decimal("0.975")
    assert cfg.deflation.small_family_below == 16
    assert cfg.deflation.max_pbo == Decimal("0.2")
    assert cfg.deflation.cscv_splits == 16
    assert cfg.holdout.min_expectancy_r == Decimal("0")
    assert cfg.holdout.max_accesses_per_window == 10
    assert cfg.holdout.max_accesses_per_spec == 1
    assert (cfg.holdout.span_days, cfg.holdout.roll_days) == (364, 91)
    assert cfg.robustness.window_months == 3
    assert cfg.robustness.min_positive_window_share == Decimal("0.60")
    assert cfg.robustness.perturbation == Decimal("0.20")
    assert cfg.robustness.max_trade_share == Decimal("0.10")
    assert cfg.robustness.best_pair_out_confidence == Decimal("0.80")
    assert cfg.robustness.min_best_pair_out_bound_r == Decimal("0")
    assert cfg.one_slot.max_drawdown_share_of_risk_limit == Decimal("0.8")
    assert cfg.one_slot.lower_bound_confidence == Decimal("0.80")
    assert cfg.calibration.runs == 1000
    assert cfg.calibration.max_null_passes == 50
    assert cfg.calibration.null_best_of == 50
    assert cfg.calibration.power_edge_r == Decimal("0.2")
    assert cfg.calibration.power_trades == 600
    assert cfg.calibration.trades_per_year == 133
    assert cfg.calibration.min_power_passes == 800
    assert cfg.calibration.max_null_clustered_passes == 50


def test_gate_yaml_rejects_unknown_keys(tmp_path: Path) -> None:
    text = (ROOT / "config/intelligence/gate.yaml").read_text() + "surprise: 1\n"
    path = tmp_path / "gate.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_gate(path)


def test_candidate_must_be_a_selecting_column() -> None:
    with pytest.raises(ValueError, match="candidate"):
        _run(_inputs(candidate="missing"))


@pytest.mark.parametrize("bounds", [[0.3, float("nan")], [float("nan"), 0.3], [0.3, float("inf")]])
def test_non_finite_perturbation_bound_fails(bounds: list[float]) -> None:
    result = _run(_inputs(perturbation_bounds=bounds))
    check = _check(result, "perturbations")
    assert check["passed"] is False
    assert "perturbations" in _failed(result)


@pytest.mark.parametrize("bounds", [[0.3, float("nan")], [float("nan"), 0.3]])
def test_nan_perturbation_measured_shows_offender(bounds: list[float]) -> None:
    measured = _check(_run(_inputs(perturbation_bounds=bounds)), "perturbations")["measured"]
    assert isinstance(measured, float) and np.isnan(measured)


@pytest.mark.parametrize("share", [-0.1, 1.5, float("nan"), float("inf")])
def test_missing_r_share_must_be_a_share(share: float) -> None:
    with pytest.raises(ValueError, match="missing_r_share"):
        _run(_inputs(missing_r_share=share))


@pytest.mark.parametrize("dd", [-0.01, 1.5, float("nan")])
def test_drawdowns_must_be_shares(dd: float) -> None:
    trades = _trades(600)
    with pytest.raises(ValueError, match="one_slot.max_drawdown"):
        _run(_inputs(one_slot=_slot(trades, dd)))
    with pytest.raises(ValueError, match="one_slot.typical_year_drawdown"):
        _run(_inputs(one_slot=OneSlotResult(trades, 0.02, dd)))
    with pytest.raises(ValueError, match="baseline.max_drawdown"):
        _run(_inputs(baseline=_slot(trades, dd)))


@pytest.mark.parametrize(
    "field", ["in_sample", "in_sample_stressed", "holdout_stressed", "one_slot", "baseline"]
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_r_is_rejected(field: str, bad: float) -> None:
    trades = _trades(600)
    broken = [replace(trades[0], r=bad), *trades[1:]]
    value: object = _slot(broken, 0.02) if field in {"one_slot", "baseline"} else broken
    with pytest.raises(ValueError, match=field):
        _run(_inputs(**{field: value}))


def test_family_size_must_match_family_daily() -> None:
    with pytest.raises(ValueError, match="family_size"):
        _run(_inputs(family_size=15))


def _wide_noise_inputs() -> GateInputs:
    data = np.column_stack([_daily(0.1), _noise(30)])
    daily = pd.DataFrame(data, columns=["cand"] + [f"v{i}" for i in range(30)])
    return _inputs(all_selecting_daily=daily)


def test_cluster_cut_is_hashed_and_used() -> None:
    loose = CFG.model_copy(
        update={"deflation": CFG.deflation.model_copy(update={"cluster_cut": Decimal("0.99")})}
    )
    assert loose.thresholds_sha256() != CFG.thresholds_sha256()
    assert CFG.deflation.cluster_cut == Decimal("0.5")
    inputs = _wide_noise_inputs()
    strict_dsr = _check(_run(inputs), "dsr")["measured"]
    loose_dsr = _check(_run(inputs, cfg=loose), "dsr")["measured"]
    assert isinstance(strict_dsr, float) and isinstance(loose_dsr, float)
    assert loose_dsr > strict_dsr  # one effective trial instead of many


def test_baseline_without_trades_passes_expectancy_half() -> None:
    result = _run(_inputs(baseline=_slot([], 0.02)))
    check = _check(result, "one_slot_vs_baseline")
    assert check["passed"] is True
    assert check["measured"]["baseline_expectancy_r"] is None  # type: ignore[index]


def test_gate_config_accepts_only_one_access_per_spec(tmp_path: Path) -> None:
    import yaml

    raw = yaml.safe_load((ROOT / "config/intelligence/gate.yaml").read_text())
    for bad in (2, 0):
        raw["holdout"]["max_accesses_per_spec"] = bad
        path = tmp_path / "gate.yaml"
        path.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match="once per spec is fixed by design"):
            load_gate(path)


def test_extra_independent_trials_raise_the_dsr_bar() -> None:
    """Selecting trials without a verified daily series (legacy imports) still count."""
    cand = _daily(0.15)
    selecting = pd.DataFrame(
        np.column_stack([cand, _noise(9)]), columns=["cand"] + [f"v{i}" for i in range(9)]
    )
    alone = _run(_inputs(all_selecting_daily=selecting))
    crowded = _run(_inputs(all_selecting_daily=selecting, extra_independent_trials=40))
    assert alone.verdict is Verdict.PASS
    assert crowded.verdict is Verdict.FAIL
    assert _failed(crowded) == {"dsr"}
    assert float(_check(crowded, "dsr")["measured"]) < float(  # type: ignore[arg-type]
        _check(alone, "dsr")["measured"]  # type: ignore[arg-type]
    )


def test_extra_independent_trials_must_not_be_negative() -> None:
    with pytest.raises(ValueError, match="extra_independent_trials"):
        _run(_inputs(extra_independent_trials=-1))


def test_single_series_still_deflates_with_extra_trials() -> None:
    """With one Sharpe series the variance floor 1 / n_obs keeps the deflation alive."""
    plain = _run(_inputs())
    crowded = _run(_inputs(extra_independent_trials=20))
    assert float(_check(crowded, "dsr")["measured"]) < float(  # type: ignore[arg-type]
        _check(plain, "dsr")["measured"]  # type: ignore[arg-type]
    )


def test_variance_floor_does_not_bind_when_observed_variance_is_larger() -> None:
    from trading_system.evidence import gate as g
    from trading_system.evidence.overfit import deflated_sharpe_probability, effective_trials

    cols = 12
    data = np.column_stack(
        [_daily(0.5, 200)]
        + [_daily(s, 200, seed=3 + i) for i, s in enumerate(np.linspace(-1.0, 1.0, cols - 1))]
    )
    daily = pd.DataFrame(data, columns=["cand"] + [f"v{i}" for i in range(cols - 1)])
    sharpes = [g._sharpe(daily[c].to_numpy(dtype=float)) for c in daily.columns]
    observed = float(np.var(sharpes, ddof=1))
    assert observed > 1.0 / len(daily)
    column = daily["cand"].to_numpy(dtype=float)
    expected = deflated_sharpe_probability(
        g._sharpe(column),
        len(column),
        float(g.stats.skew(column)),
        float(g.stats.kurtosis(column, fisher=False)),
        effective_trials(daily, cut=0.7),
        observed,
    )
    assert g._dsr(_inputs(all_selecting_daily=daily), 0.7) == expected


# --- gate item 6: parity (Task 12) ------------------------------------------------------


def test_missing_parity_fails() -> None:
    result = _run(_inputs(parity=None))
    assert result.verdict is Verdict.FAIL
    assert _failed(result) == {"parity"}
    assert _check(result, "parity")["measured"] == "not run"


def test_parity_share_below_95pct_fails() -> None:
    result = _run(_inputs(parity=_parity(40, share=0.9)))
    assert result.verdict is Verdict.FAIL and _failed(result) == {"parity"}
    assert _run(_inputs(parity=_parity(40, share=0.95))).verdict is Verdict.PASS


def test_parity_diff_at_limit_fails() -> None:
    assert _failed(_run(_inputs(parity=_parity(diff=0.05)))) == {"parity"}
    assert _failed(_run(_inputs(parity=_parity(diff=None)))) == {"parity"}
    assert _failed(_run(_inputs(parity=_parity(diff=0.0499)))) == set()


def test_parity_too_few_trades_fails() -> None:
    assert _failed(_run(_inputs(parity=_parity(29)))) == {"parity"}
    assert _failed(_run(_inputs(parity=_parity(30)))) == set()
    # the Freqtrade trade count decides, not the screener's
    assert _failed(_run(_inputs(parity=_parity(40, freqtrade=29)))) == {"parity"}


def test_parity_passes() -> None:
    result = _run(_inputs(parity=_parity(35, share=1.0, diff=0.0)))
    assert result.verdict is Verdict.PASS
    assert _check(result, "parity")["passed"] is True


def test_insufficient_still_wins_over_parity_fail() -> None:
    result = _run(_inputs(missing_r_share=0.06, parity=None))
    assert result.verdict is Verdict.INSUFFICIENT
    assert _failed(result) == {"missing_r_share", "parity"}


def test_gate_yaml_has_parity() -> None:
    assert CFG.parity.min_trade_match == Decimal("0.95")
    assert CFG.parity.max_expectancy_diff_r == Decimal("0.05")
    assert CFG.parity.min_trades == 30


def test_code_version_in_thresholds_hash() -> None:
    assert GATE_CODE_VERSION == "13.0"
    old = hashlib.sha256(
        json.dumps(
            CFG.model_dump(mode="json", exclude={"approved_sha256", "calibration_sha256"})
            | {"gate_code_version": "8.0"},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    assert CFG.thresholds_sha256() != old


def test_parity_thresholds_are_hashed() -> None:
    edited = CFG.model_copy(update={"parity": CFG.parity.model_copy(update={"min_trades": 31})})
    assert edited.thresholds_sha256() != CFG.thresholds_sha256()


@pytest.mark.parametrize("change", [{"span_days": 182}, {"roll_days": 30}])
def test_span_edit_in_gate_yaml_is_refused(change: dict[str, int]) -> None:
    """The research tools use holdout.SPAN: another length here would leak the holdout."""
    data = CFG.model_dump(mode="json")
    data["holdout"].update(change)
    with pytest.raises(ValidationError, match=r"holdout\.SPAN"):
        GateConfig.model_validate(data)
