"""The model adoption test (spec 6.6) and its calibration on synthetic trades."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from trading_system.evidence.stats import TradeR
from trading_system.governance import adoption as ad
from trading_system.governance.rules import GovernanceRules, ModelRule, load_rules

ROOT = Path(__file__).resolve().parents[3]
T0 = datetime(2026, 1, 5, tzinfo=UTC)  # a Monday
# Measured with the shipped values (deterministic): the null target of 5 is missed. Nothing is
# tuned to meet it (ruling R1); it is an owner question and blocks signing, as D-82 does.
MEASURED = (12, 96, False, ["null adoptions 12 > 5"])


@pytest.fixture(scope="module")
def rules() -> GovernanceRules:
    return load_rules(ROOT / "config/intelligence/governance.yaml")


@pytest.fixture(scope="module")
def rule(rules: GovernanceRules) -> ModelRule:
    assert rules.models is not None
    return rules.models


def _trades(rs: list[float]) -> list[TradeR]:
    """One trade a day."""
    return [TradeR("BTC/USDT", T0 + timedelta(days=i), r) for i, r in enumerate(rs)]


BASE = [2.0, -1.0, -1.0] * 30  # mean 0
GOOD = [2.0, 2.0, -1.0] * 10  # mean 1


def test_fold_raised(rule: ModelRule) -> None:
    result = ad.fold_raised(2, _trades(GOOD), _trades(BASE), rule)
    assert (result.fold, result.kept, result.baseline_kept, result.raised) == (2, 30, 90, True)
    assert result.bound is not None and result.baseline_bound is not None
    assert result.bound > result.baseline_bound
    assert not ad.fold_raised(2, _trades(BASE), _trades(GOOD), rule).raised
    assert not ad.fold_raised(2, _trades(BASE), _trades(BASE), rule).raised  # not above


def test_fold_raised_needs_min_trades(rule: ModelRule) -> None:
    result = ad.fold_raised(1, _trades(GOOD[:29]), _trades(BASE), rule)
    assert result.bound is not None and result.baseline_bound is not None
    assert result.bound > result.baseline_bound and not result.raised


@pytest.mark.parametrize("side", ["model", "baseline", "empty"])
def test_fold_raised_insufficient_is_not_raised(rule: ModelRule, side: str) -> None:
    one_week = [TradeR("BTC/USDT", T0, 2.0)] * 40
    model = {"model": one_week, "baseline": _trades(GOOD), "empty": []}[side]
    baseline = one_week if side == "baseline" else _trades(BASE)
    result = ad.fold_raised(1, model, baseline, rule)
    assert not result.raised
    assert (result.baseline_bound if side == "baseline" else result.bound) is None


def _fold(number: int, rows: list[tuple[float, dict[str, bool]]]) -> dict[str, Any]:
    start = T0 + timedelta(weeks=20 * number)
    return {
        "fold": number,
        "trades": [
            {
                "pair": "BTC/USDT",
                "closed": (start + timedelta(days=i)).isoformat(),
                "r": r,
                "kept": kept,
            }
            for i, (r, kept) in enumerate(rows)
        ],
    }


def _ladder(linear: str, gbt: str, folds: int = 4) -> list[dict[str, Any]]:
    """Three kinds of trades, 40 of each: kind "a" wins, "b" is mixed, "c" loses. A rung is
    named by the kinds it keeps."""
    rs = {"a": [2.0] * 40, "b": [2.0, -1.0] * 20, "c": [-1.0] * 40}
    rows = [
        (r, {"linear": kind in linear, "gbt": kind in gbt})
        for i in range(40)
        for kind, r in ((k, v[i]) for k, v in rs.items())
    ]
    return [_fold(n, rows) for n in range(1, folds + 1)]


def _raised(result: ad.AdoptionResult, rung: str) -> int:
    return sum(f.raised for f in result.folds[rung])


def test_ladder_gbt_compared_with_adopted_linear(rule: ModelRule) -> None:
    result = ad.ladder_decision(_ladder("ab", "abc"), rule)
    assert result.adopted == "linear"
    assert (_raised(result, "linear"), _raised(result, "gbt")) == (4, 0)
    assert result.folds["gbt"][0].baseline_kept == 80  # what linear kept
    better = ad.ladder_decision(_ladder("ab", "a"), rule)
    assert better.adopted == "gbt" and better.folds["gbt"][0].baseline_kept == 80


def test_ladder_gbt_compared_with_rules_when_linear_not_adopted(rule: ModelRule) -> None:
    result = ad.ladder_decision(_ladder("abc", "ab"), rule)
    assert result.adopted == "gbt" and _raised(result, "linear") == 0
    assert result.folds["gbt"][0].baseline_kept == 120  # every trade


def test_ladder_needs_min_folds_improved(rule: ModelRule) -> None:
    good = _ladder("ab", "abc")
    bad = _ladder("abc", "abc")
    assert ad.ladder_decision([*good[:3], bad[3]], rule).adopted == "linear"
    result = ad.ladder_decision([*good[:2], *bad[2:]], rule)
    assert result.adopted == "rules" and result.reasons


@pytest.mark.parametrize("folds", [3, 5])
def test_ladder_wrong_fold_count_stays_rules(rule: ModelRule, folds: int) -> None:
    result = ad.ladder_decision(_ladder("ab", "a", folds), rule)
    assert result.adopted == "rules"
    assert result.reasons == [f"the ladder has {folds} folds, the rules require 4"]


def _with_runs(rules: GovernanceRules, **changes: Any) -> GovernanceRules:
    assert rules.models is not None
    calibration = rules.models.calibration.model_copy(update=changes)
    models = rules.models.model_copy(update={"calibration": calibration})
    return rules.model_copy(update={"models": models})


@pytest.mark.parametrize(
    "changes",
    [
        {},
        # uneven R values, weeks that a model empties, folds below the trade minimum
        {
            "win_r": Decimal("1.7"),
            "loss_r": Decimal("-0.9"),
            "trades_per_fold": 40,
            "keep_share": Decimal("0.1"),
        },
    ],
)
def test_calibration_matches_the_loop_definition(
    rules: GovernanceRules, changes: dict[str, Any]
) -> None:
    small = _with_runs(rules, runs=4, seed=3, **changes)
    rule = small.models
    assert rule is not None
    counts = []
    for power in (False, True):
        adopted = 0
        for run in range(rule.calibration.runs):
            folds = ad.synthetic_folds(rule.calibration, rule.folds, run, power=power)
            raised = 0
            for number, (baseline, kept) in enumerate(folds, start=1):
                model = [t for t, keep in zip(baseline, kept, strict=True) if keep]
                expected = ad.fold_raised(number, model, baseline, rule)
                raised += expected.raised
            adopted += raised >= rule.min_folds_improved
        counts.append(adopted)
    result = ad.calibrate_adoption(small)
    assert [result.null_adoptions, result.power_adoptions] == counts


def test_fast_bounds_equal_the_loop_definition(rules: GovernanceRules) -> None:
    uneven = _with_runs(rules, win_r=Decimal("1.7"), loss_r=Decimal("-0.9"), trades_per_fold=40)
    rule = uneven.models
    assert rule is not None
    bounds = ad.WeeklyBounds(rule)
    for number, (baseline, kept) in enumerate(
        ad.synthetic_folds(rule.calibration, rule.folds, 0, power=True), start=1
    ):
        model = [t for t, keep in zip(baseline, kept, strict=True) if keep]
        expected = ad.fold_raised(number, model, baseline, rule)
        assert bounds(number, baseline, kept) == expected.bound


def test_synthetic_folds(rule: ModelRule) -> None:
    target = rule.calibration
    folds = ad.synthetic_folds(target, rule.folds, 1, power=True)
    assert len(folds) == 4
    closes = [t.closed for baseline, _ in folds for t in baseline]
    assert closes == sorted(closes) and len(set(closes)) == 600
    for baseline, kept in folds:
        assert len(baseline) == len(kept) == 150
        assert {t.r for t in baseline} == {2.0, -1.0}
        assert baseline[-1].closed - baseline[0].closed < timedelta(weeks=13)


def test_calibration_deterministic(rules: GovernanceRules) -> None:
    small = _with_runs(rules, runs=10)
    assert ad.calibrate_adoption(small) == ad.calibrate_adoption(small)


def test_calibration_reports_numbers(rules: GovernanceRules) -> None:
    """The shipped values, 100 runs: the measured result is pinned (synthetic data)."""
    result = ad.calibrate_adoption(rules)
    print(f"null {result.null_adoptions}, power {result.power_adoptions} of {result.runs}")
    assert result.rules_sha256 == rules.rules_sha256()
    assert (result.runs, result.seed) == (100, 0)
    assert result.to_json()["null_adoptions"] == result.null_adoptions
    measured = (result.null_adoptions, result.power_adoptions, result.passed, result.failed)
    assert measured == MEASURED


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"min_power_adoptions": 101}, ["power adoptions {power} < 101"]),
        ({"max_null_adoptions": 100, "min_power_adoptions": 1}, []),
    ],
)
def test_calibration_targets(
    rules: GovernanceRules, changes: dict[str, Any], failed: list[str]
) -> None:
    result = ad.calibrate_adoption(_with_runs(rules, **changes))
    assert result.failed[-1:] == [f.format(power=result.power_adoptions) for f in failed]
    assert result.passed is (not result.failed)


def test_calibration_without_models_refused(rules: GovernanceRules) -> None:
    with pytest.raises(ValueError, match="models"):
        ad.calibrate_adoption(rules.model_copy(update={"models": None}))
