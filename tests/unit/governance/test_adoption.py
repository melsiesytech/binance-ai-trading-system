"""The model adoption test (spec 6.6) and its calibration on synthetic trades."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trading_system.evidence.stats import Insufficient, TradeR
from trading_system.governance import adoption as ad
from trading_system.governance.rules import GovernanceRules, ModelRule, load_rules

ROOT = Path(__file__).resolve().parents[3]
T0 = datetime(2026, 1, 5, tzinfo=UTC)  # a Monday
# Measured with the shipped values (deterministic). Seeds 1000 and 2000 give (4 at most, 87 at
# least) and pass too (D-92); without the pooled check seed 0 gave 20 null adoptions.
MEASURED = (1, 93, True, [])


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


def test_ladder_needs_pooled_gain(rule: ModelRule, monkeypatch: pytest.MonkeyPatch) -> None:
    """Enough raised folds do not suffice: the gain over all folds must be above 0 (D-92)."""
    assert ad.ladder_decision(_ladder("ab", "abc"), rule).pooled["linear"] > 0  # type: ignore[operator]
    monkeypatch.setattr(ad, "expectancy_difference_lower_bound", lambda *a, **k: 0.0)
    result = ad.ladder_decision(_ladder("ab", "abc"), rule)
    assert result.adopted == "rules" and _raised(result, "linear") == 4
    assert "pooled gain at 0.99: 0.0000 R, needs above 0" in result.reasons[0]


def test_ladder_without_pooled_bound_stays_rules(
    rule: ModelRule, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: Any, **__: Any) -> float:
        raise Insufficient("no")

    monkeypatch.setattr(ad, "expectancy_difference_lower_bound", refuse)
    result = ad.ladder_decision(_ladder("ab", "abc"), rule)
    assert result.adopted == "rules" and result.pooled["linear"] is None


def test_pooled_gain_uses_every_fold_and_its_own_stream(
    rule: ModelRule, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int, int, float, Any]] = []

    def spy(kept: Any, base: Any, confidence: float, *, n_boot: int, seed: Any) -> float:
        calls.append((len(kept), len(base), confidence, seed))
        return 1.0

    monkeypatch.setattr(ad, "expectancy_difference_lower_bound", spy)
    ad.ladder_decision(_ladder("ab", "a"), rule)
    assert calls == [(320, 480, 0.99, [0, 5]), (160, 320, 0.99, [0, 5])]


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


def test_synthetic_folds(rule: ModelRule) -> None:
    target = rule.calibration
    folds = ad.synthetic_folds(target, rule.folds, 1, power=True)
    assert [f["fold"] for f in folds] == [1, 2, 3, 4]
    rows = [row for fold in folds for row in fold["trades"]]
    closes = [datetime.fromisoformat(row["closed"]) for row in rows]
    assert closes == sorted(closes) and len(set(closes)) == 600
    for fold in folds:
        assert len(fold["trades"]) == 150
        assert {row["r"] for row in fold["trades"]} == {2.0, -1.0}
        assert all(set(row["kept"]) == {"linear", "gbt"} for row in fold["trades"])
    # the rungs are separate models: they do not keep the same trades
    assert any(row["kept"]["linear"] != row["kept"]["gbt"] for row in rows)


@pytest.mark.parametrize("power", [False, True])
def test_synthetic_rung_streams(rule: ModelRule, power: bool) -> None:
    """Outcomes come from stream [seed, run, scenario, 0], each rung's picks from its own."""
    target = rule.calibration
    folds = ad.synthetic_folds(target, 1, 3, power=power)
    rows = folds[0]["trades"]
    good = np.arange(150) % 2 == 0
    edge = np.where(good, 0.3, -0.3) if power else np.zeros(150)
    keep = np.where(good, 0.8, 1.0 - 0.8) if power else np.full(150, 0.5)
    stream = [np.random.default_rng([0, 3, int(power), i]) for i in range(3)]
    wins = stream[0].random(150) < (edge + 1.0) / 3.0
    assert [row["r"] for row in rows] == np.where(wins, 2.0, -1.0).tolist()
    for index, rung in ((1, "linear"), (2, "gbt")):
        picks = (stream[index].random(150) < keep).tolist()
        assert [row["kept"][rung] for row in rows] == picks


def test_calibration_counts_ladder_decisions(
    rules: GovernanceRules, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run counts as adopted when the decision adoption really takes leaves the rules."""
    small = _with_runs(rules, runs=4, seed=3)
    seen: list[tuple[int, str]] = []
    real = ad.ladder_decision

    def spy(folds: Sequence[Mapping[str, Any]], rule: ModelRule) -> ad.AdoptionResult:
        result = real(folds, rule)
        assert set(result.folds) == {"linear", "gbt"}
        seen.append((len(folds), result.adopted))
        return result

    monkeypatch.setattr(ad, "ladder_decision", spy)
    result = ad.calibrate_adoption(small)
    assert [folds for folds, _ in seen] == [4] * 8
    counts = [sum(a != "rules" for _, a in part) for part in (seen[:4], seen[4:])]
    assert [result.null_adoptions, result.power_adoptions] == counts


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
