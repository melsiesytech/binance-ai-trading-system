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
    """The shipped rules with a small bootstrap (fast) and the given values replaced."""
    update: dict[str, Any] = {
        "suspension": RULES.suspension.model_copy(
            update={"bootstrap_samples": 200} | blocks.get("suspension", {})
        ),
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
    """The shipped rules miss both D-82 targets; D-82 is an open owner decision.

    This pins the measured deterministic result (runs=100, seed=0); it is not a pass.
    """
    assert shipped.rules_sha256 == RULES.rules_sha256()
    assert (shipped.runs, shipped.seed) == (100, 0)
    assert shipped.detections == 61, shipped.to_json()
    assert shipped.false_suspensions == 58, shipped.to_json()
    assert shipped.passed is False
    assert shipped.failed == ["detections 61 < 80", "false suspensions 58 > 10"]
    assert shipped.retirement_checks == dict.fromkeys(CHECKS, True)


def test_no_edge_change_result_is_pinned() -> None:
    """Without any decay the stable runs are suspended as often: above the D-82 limit of 10."""
    result = gp.replay(
        RULES.model_copy(
            update={
                "replay": RULES.replay.model_copy(
                    update={"decayed_edge_r": RULES.replay.reference_edge_r}
                )
            }
        )
    )
    assert result.false_suspensions == 58, result.to_json()
    assert "false suspensions 58 > 10" in result.failed
    # the "decaying" path is then the stable one
    assert result.detections + result.early_suspensions <= result.false_suspensions
    assert f"detections {result.detections} < 80" in result.failed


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
            suspension={"percentile": Decimal("0.5")},
        ),
        runs=20,
    )
    assert result.failed == [f"false suspensions {result.false_suspensions} > 0"]


def test_reference_shared_across_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[float, ...], int]] = []
    original = gd.reference_percentile

    def spy(reference_r: Sequence[float], n: int, *args: Any) -> float:
        calls.append((tuple(reference_r), n))
        return original(reference_r, n, *args)

    monkeypatch.setattr(gd, "reference_percentile", spy)
    gp.replay(_rules(), runs=5)
    assert [n for _, n in calls] == list(range(20, 313))  # once per n, whatever the runs
    assert len({reference for reference, _ in calls}) == 1
    assert len(calls[0][0]) == 312 and set(calls[0][0]) == {2.0, -1.0}


def test_reference_is_not_run_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    references: list[list[float]] = []

    def spy(reference_r: Sequence[float], *args: Any) -> float:
        references.append(list(reference_r))
        return -10.0  # no suspensions; only the reference is wanted

    monkeypatch.setattr(gd, "reference_percentile", spy)
    gp.replay(RULES, runs=1, seed=0)
    edge = float(RULES.replay.reference_edge_r)
    uniforms = np.random.default_rng([0, 0]).random(312)  # run 0's stable path
    assert references[0] != np.where(uniforms < (edge + 1) / 3, 2.0, -1.0).tolist()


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


@pytest.mark.parametrize(("win", "loss", "seed"), [("2", "-1", 0), ("1.7", "-0.9", 5)])
def test_matches_loop_definition(win: str, loss: str, seed: int) -> None:
    """The vectorised replay equals the ops job's check applied after every trade."""
    rules = _rules(
        {"win_r": Decimal(win), "loss_r": Decimal(loss), "years": 1},
        suspension={"bootstrap_samples": 100, "percentile": Decimal("0.2")},
    )
    target = rules.replay
    trades, onset, runs = 156, target.decay_after_trades, 6
    w, lo = float(win), float(loss)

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

    result = gp.replay(rules, runs=runs, seed=seed)
    assert result.false_suspensions == false
    assert result.early_suspensions == sum(n is not None and n <= onset for n in firsts)
    assert result.detections == sum(d <= target.max_trades_to_suspend for d in delays)
    assert result.median_trades_to_suspend == (float(np.median(delays)) if delays else None)


@pytest.mark.parametrize(("runs", "seed"), [(0, 0), (1, -1)])
def test_replay_refuses_bad_arguments(runs: int, seed: int) -> None:
    with pytest.raises(ValueError, match="runs must be"):
        gp.replay(RULES, runs=runs, seed=seed)


def test_write_replay(tmp_path: Path) -> None:
    result = gp.replay(_rules(), runs=2)
    json_path, md_path = gp.write_replay(result, tmp_path / "out")
    stem = f"replay-{result.rules_sha256[:8]}"
    assert (json_path.name, md_path.name) == (f"{stem}.json", f"{stem}.md")
    assert json.loads(json_path.read_text()) == result.to_json()
    assert result.rules_sha256 in md_path.read_text()


@pytest.mark.slow
@pytest.mark.skipif(
    bool(os.environ.get("CI")) and sys.version_info < (3, 14), reason="CI: 3.14 only"
)
def test_replay_100_runs_under_60s() -> None:
    start = time.monotonic()
    gp.replay(RULES, runs=100)
    assert time.monotonic() - start < 60
