"""The two-year replay of the suspension and retirement rules."""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trading_system.evidence.gate import load_gate
from trading_system.governance import decisions as gd
from trading_system.governance import replay as gp
from trading_system.governance import rules as gr

ROOT = Path(__file__).resolve().parents[3]
RULES = gr.load_rules(ROOT / "config/intelligence/governance.yaml")
PARITY = load_gate(ROOT / "config/intelligence/gate.yaml").parity
CHECKS = ("ninety_days", "second_suspension", "forward_not_holdout", "owner_forced_sticky")


def _rules(replay: dict[str, Any] | None = None, **blocks: dict[str, Any]) -> gr.GovernanceRules:
    """The shipped rules with the given values replaced."""
    update: dict[str, Any] = {
        "suspension": RULES.suspension.model_copy(update=blocks.get("suspension", {})),
        "replay": RULES.replay.model_copy(update=replay or {}),
    }
    for name in ("reinstatement", "retirement"):
        update[name] = getattr(RULES, name).model_copy(update=blocks.get(name, {}))
    return RULES.model_copy(update=update)


@pytest.fixture(scope="module")
def shipped() -> gp.ReplayResult:
    return gp.replay(RULES, runs=100)


def test_replay_is_deterministic() -> None:
    first = gp.replay(_rules(), runs=20, seed=3)
    assert first.to_json() == gp.replay(_rules(), runs=20, seed=3).to_json()
    assert (first.runs, first.seed, first.trades_per_run) == (20, 3, 312)


def test_shipped_rules_replay_result_is_pinned(shipped: gp.ReplayResult) -> None:
    """One replay of seed 0 (runs=100), pinned. The rules are judged on the averaged replay
    (owner decision D-82), pinned in ``test_averaged_replay_is_pinned``."""
    assert shipped.rules_sha256 == RULES.rules_sha256()
    assert (shipped.runs, shipped.seed) == (100, 0)
    assert shipped.detections == 82, shipped.to_json()
    assert shipped.false_suspensions == 10, shipped.to_json()
    assert shipped.early_suspensions == 1, shipped.to_json()
    assert shipped.median_trades_to_suspend == 57.0, shipped.to_json()
    assert shipped.p80_trades_to_suspend == pytest.approx(93.4), shipped.to_json()
    assert shipped.passed is True
    assert shipped.failed == []
    assert shipped.retirement_checks == dict.fromkeys(CHECKS, True)


def test_no_edge_change_result_is_pinned() -> None:
    """Without any decay the "decaying" runs are the stable ones: they are rarely suspended,
    and too late to count as detections."""
    result = gp.replay(
        RULES.model_copy(
            update={
                "replay": RULES.replay.model_copy(
                    update={"decayed_edge_r": RULES.replay.reference_edge_r}
                )
            }
        )
    )
    assert result.false_suspensions == 10, result.to_json()
    assert (result.detections, result.early_suspensions) == (4, 1), result.to_json()
    # the "decaying" path is then the stable one
    assert result.detections + result.early_suspensions <= result.false_suspensions
    assert result.failed == ["detections 4 < 80"]


def test_retirement_checks_all_true(shipped: gp.ReplayResult) -> None:
    assert shipped.retirement_checks == dict.fromkeys(CHECKS, True)


@pytest.mark.parametrize(
    ("blocks", "broken"),
    [
        ({"retirement": {"max_suspended_days": 89}}, "ninety_days"),
        ({"retirement": {"max_suspended_days": 91}}, "ninety_days"),
        ({"retirement": {"max_suspensions": 3}}, "second_suspension"),
        ({"retirement": {"max_suspensions": 1}}, "second_suspension"),
        ({"reinstatement": {"min_lower_bound_r": Decimal("5")}}, "owner_forced_sticky"),
    ],
)
def test_broken_rules_fail_their_retirement_check(blocks: dict[str, Any], broken: str) -> None:
    result = gp.replay(_rules(**blocks), runs=1)
    assert result.retirement_checks[broken] is False
    assert f"retirement check {broken} failed" in result.failed
    assert result.passed is False


def test_failed_lists_misses() -> None:
    rules = RULES.model_copy(
        update={
            "replay": RULES.replay.model_copy(
                update={"min_detections": 101, "max_false_suspensions": 100}
            )
        }
    )
    result = gp.replay(rules)
    assert result.passed is False
    assert result.failed == [f"detections {result.detections} < 101"]


def test_failed_lists_false_suspensions() -> None:
    result = gp.replay(
        _rules(
            {"max_false_suspensions": 0, "min_detections": 1},
            suspension={"threshold_sd": Decimal("5")},
        ),
        runs=20,
    )
    assert result.failed == [f"false suspensions {result.false_suspensions} > 0"]


def test_reference_shared_across_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    references: list[tuple[float, ...]] = []
    original = gd.reference_sigma

    def spy(reference_r: Sequence[float]) -> float:
        references.append(tuple(reference_r))
        return original(reference_r)

    monkeypatch.setattr(gd, "reference_sigma", spy)
    gp.replay(_rules(), runs=5)
    assert len(set(references)) == 1  # one reference, whatever the runs
    assert len(references[0]) == 312 and set(references[0]) == {2.0, -1.0}


def test_reference_is_not_run_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    references: list[list[float]] = []
    original = gd.reference_sigma

    def spy(reference_r: Sequence[float]) -> float:
        references.append(list(reference_r))
        return original(reference_r)

    monkeypatch.setattr(gd, "reference_sigma", spy)
    gp.replay(RULES, runs=1, seed=0)
    edge = float(RULES.replay.reference_edge_r)
    uniforms = np.random.default_rng([0, 0]).random(312)  # run 0's stable path
    assert references[0] != np.where(uniforms < (edge + 1) / 3, 2.0, -1.0).tolist()


def test_unusable_reference_suspends_every_run_at_once() -> None:
    """The replay fails closed as the ops job does: no usable reference suspends at once."""
    result = gp.replay(_rules(suspension={"min_reference_trades": 313}), runs=4)
    assert (result.false_suspensions, result.early_suspensions, result.detections) == (4, 4, 0)


def test_owner_forced_sticky_uses_the_shared_predicate(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(check: gd.Check, *, owner_forced: bool) -> bool:
        return check.fire  # reinstates an owner-forced suspension

    monkeypatch.setattr(gd, "may_reinstate", broken)
    result = gp.replay(_rules(), runs=1)
    assert result.retirement_checks["owner_forced_sticky"] is False
    assert "retirement check owner_forced_sticky failed" in result.failed


def test_forward_not_holdout_fails_if_old_trades_are_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # evidence without validation accepts trades closed before the suspension
    monkeypatch.setattr(gp, "GovernanceEvidence", gp.GovernanceEvidence.model_construct)
    result = gp.replay(_rules(), runs=1)
    assert result.retirement_checks["forward_not_holdout"] is False
    assert "retirement check forward_not_holdout failed" in result.failed


def _loop(rules: gr.GovernanceRules, runs: int, seed: int) -> dict[str, Any]:
    """The replay by its definition: ``suspension_checks`` after every trade, as the ops job
    runs it."""
    target = rules.replay
    trades, onset = round(target.years * 52 * target.trades_per_week), target.decay_after_trades
    w, lo = float(target.win_r), float(target.loss_r)

    def series(uniforms: np.ndarray, edges: list[float]) -> list[float]:
        return [w if u < (e - lo) / (w - lo) else lo for u, e in zip(uniforms, edges, strict=True)]

    stable_edges = [float(target.reference_edge_r)] * trades
    decay_edges = stable_edges[:onset] + [float(target.decayed_edge_r)] * (trades - onset)
    reference = series(np.random.default_rng([seed, 2**32 - 1]).random(trades), stable_edges)

    def first(path: list[float]) -> int | None:
        for n in range(1, trades + 1):
            if gd.suspension_checks(path[:n], reference, None, [rules.suspension], PARITY):
                return n
        return None

    false, firsts = 0, []
    for i in range(runs):
        uniforms = np.random.default_rng([seed, i]).random(trades)
        false += first(series(uniforms, stable_edges)) is not None
        firsts.append(first(series(uniforms, decay_edges)))
    delays = [n - onset for n in firsts if n is not None and n > onset]
    return {
        "false_suspensions": false,
        "early_suspensions": sum(n is not None and n <= onset for n in firsts),
        "detections": sum(d <= target.max_trades_to_suspend for d in delays),
        "median_trades_to_suspend": float(np.median(delays)) if delays else None,
        "p80_trades_to_suspend": float(np.quantile(delays, 0.8)) if delays else None,
    }


@pytest.mark.parametrize(
    ("win", "loss", "seed", "suspension"),
    [
        ("2", "-1", 0, {"threshold_sd": Decimal("5")}),
        ("1.7", "-0.9", 5, {"threshold_sd": Decimal("3"), "bar_r": Decimal("0.1")}),
        ("2", "-1", 1, {"min_reference_trades": 157}),  # no usable reference
    ],
)
def test_matches_loop_definition(
    win: str, loss: str, seed: int, suspension: dict[str, Any]
) -> None:
    """The vectorised replay equals the ops job's check applied after every trade."""
    rules = _rules(
        {"win_r": Decimal(win), "loss_r": Decimal(loss), "years": 1}, suspension=suspension
    )
    result, expected = gp.replay(rules, runs=6, seed=seed), _loop(rules, 6, seed)
    assert {key: getattr(result, key) for key in expected} == expected


def test_shipped_rules_match_loop_definition() -> None:
    """Full two-year runs with the shipped values, through the same decision function."""
    result = gp.replay(RULES, runs=12, seed=0)
    expected = _loop(RULES, 12, 0)
    assert {key: getattr(result, key) for key in expected} == expected
    assert result.false_suspensions + result.early_suspensions + result.detections > 0


@pytest.mark.parametrize(("runs", "seed"), [(0, 0), (1, -1)])
def test_replay_refuses_bad_arguments(runs: int, seed: int) -> None:
    with pytest.raises(ValueError, match="runs must be"):
        gp.replay(RULES, runs=runs, seed=seed)


def test_write_replay(tmp_path: Path) -> None:
    result = gp.replay(_rules(), runs=2)
    json_path, md_path = gp.write_replay(result, tmp_path / "out")
    stem = f"replay-{result.rules_sha256[:8]}-seed0"
    assert (json_path.name, md_path.name) == (f"{stem}.json", f"{stem}.md")
    assert json.loads(json_path.read_text()) == result.to_json()
    assert result.rules_sha256 in md_path.read_text()


@pytest.fixture(scope="module")
def averaged() -> gp.AveragedReplay:
    return gp.averaged_replay(RULES)


def test_averaged_replay_is_pinned(averaged: gp.AveragedReplay) -> None:
    """Owner decision D-82 (2026-12-22, "average over 100 replays"): the shipped rules pass
    on the mean over seeds 0 to 99; 43 of the 100 replays pass on their own."""
    assert gp.REPLAY_RUNS == 100
    assert averaged.rules_sha256 == RULES.rules_sha256()
    assert (averaged.replays, averaged.first_seed, averaged.runs) == (100, 0, 100)
    assert averaged.mean_detections == pytest.approx(81.46), averaged.mean_detections
    assert averaged.mean_false_suspensions == pytest.approx(9.42)
    assert averaged.mean_early_suspensions == pytest.approx(0.39)
    assert averaged.seeds_passing == 43
    assert averaged.retirement_checks == dict.fromkeys(CHECKS, True)
    assert (averaged.passed, averaged.failed) == (True, [])
    assert [r.seed for r in averaged.per_seed] == list(range(100))


def test_averaged_replay_is_the_mean_of_single_replays() -> None:
    rules = _rules({"seed": 7})
    result = gp.averaged_replay(rules, replays=4, runs=10)
    singles = [gp.replay(rules, runs=10, seed=s) for s in range(7, 11)]
    assert [r.seed for r in result.per_seed] == [7, 8, 9, 10]
    assert result.mean_detections == sum(r.detections for r in singles) / 4
    assert result.mean_false_suspensions == sum(r.false_suspensions for r in singles) / 4
    assert result.mean_early_suspensions == sum(r.early_suspensions for r in singles) / 4
    assert result.seeds_passing == sum(r.passed for r in singles)
    assert [r.detections for r in result.per_seed] == [r.detections for r in singles]


def test_averaged_replay_judges_the_mean_not_each_seed(averaged: gp.AveragedReplay) -> None:
    """Targets at the exact means pass (>= and <=); one more detection or one fewer false
    suspension per replay fails."""
    total_d = sum(r.detections for r in averaged.per_seed)
    total_f = sum(r.false_suspensions for r in averaged.per_seed)
    assert (total_d, total_f) == (8146, 942)
    # integer targets: 81 passes, 82 fails; 10 passes, 9 fails
    fail_d = gp.averaged_replay(_rules({"min_detections": 82}), replays=100)
    assert fail_d.failed == ["mean detections 81.46 < 82 over 100 replays"]
    fail_f = gp.averaged_replay(_rules({"max_false_suspensions": 9}), replays=100)
    assert fail_f.failed == ["mean false suspensions 9.42 > 9 over 100 replays"]
    assert not fail_d.passed and not fail_f.passed


def test_averaged_replay_exact_boundary() -> None:
    """The mean is compared as an exact integer sum. Seeds 0 and 1 with 20 runs: detections
    17 and 14 (mean 15.5), false suspensions 5 and 1 (mean exactly 3)."""

    def judged(**targets: int) -> list[str]:
        return gp.averaged_replay(_rules({"runs": 20} | targets), replays=2).failed

    probe = gp.averaged_replay(_rules({"runs": 20}), replays=2)
    assert [(r.detections, r.false_suspensions) for r in probe.per_seed] == [(17, 5), (14, 1)]
    assert judged(min_detections=15, max_false_suspensions=3) == []  # 3 == 3 passes
    assert judged(min_detections=15, max_false_suspensions=2) == [
        "mean false suspensions 3.00 > 2 over 2 replays"
    ]
    assert judged(min_detections=16, max_false_suspensions=3) == [
        "mean detections 15.50 < 16 over 2 replays"
    ]
    # seed 1 alone misses 15 detections and seed 0 alone misses 3 false: only the mean counts
    assert not probe.per_seed[1].detections >= 15 and not probe.per_seed[0].false_suspensions <= 3


def test_averaged_replay_fails_on_a_retirement_check() -> None:
    result = gp.averaged_replay(_rules(retirement={"max_suspensions": 3}), replays=2, runs=1)
    assert "retirement check second_suspension failed" in result.failed
    assert result.passed is False


def test_averaged_replay_refuses_zero_replays() -> None:
    with pytest.raises(ValueError, match="replays must be"):
        gp.averaged_replay(RULES, replays=0)


def test_write_averaged_replay(tmp_path: Path) -> None:
    result = gp.averaged_replay(_rules(), replays=3, runs=2)
    json_path, md_path = gp.write_replay(result, tmp_path / "out")
    assert json_path.name == f"replay-{result.rules_sha256[:8]}.json"
    assert json.loads(json_path.read_text()) == result.to_json()
    text = md_path.read_text()
    assert "Replays: 3 (seeds 0 to 2)" in text and "| 2 |" in text


@pytest.mark.slow
@pytest.mark.skipif(
    bool(os.environ.get("CI")) and sys.version_info < (3, 14), reason="CI: 3.14 only"
)
def test_replay_100_runs_under_60s() -> None:
    start = time.monotonic()
    gp.averaged_replay(RULES)  # 100 replays of 100 runs
    assert time.monotonic() - start < 60
