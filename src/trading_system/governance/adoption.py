"""The model adoption test (spec 6.6) and its calibration on synthetic trades.

A model is a trade filter. It raises a walk-forward fold when the out-of-sample expectancy
lower bound of the trades it keeps is above the bound of the trades it is compared with. A
rung of the ladder is adopted when it raises enough folds and, over all folds together, the
trades it keeps beat the compared ones at ``pooled_confidence`` (D-92). Pure: no ledger, no market
data; only ``write_adoption`` touches the disk."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from trading_system.domain.models import RUNGS
from trading_system.evidence.stats import (
    Insufficient,
    TradeR,
    expectancy_difference_lower_bound,
    expectancy_lower_bound,
)
from trading_system.governance.rules import AdoptionCalibrationTargets, GovernanceRules, ModelRule

_T0 = datetime(2000, 1, 3, tzinfo=UTC)  # a Monday, so a fold covers whole calendar weeks


@dataclass(frozen=True)
class FoldResult:
    fold: int
    kept: int
    baseline_kept: int
    bound: float | None
    baseline_bound: float | None
    raised: bool


@dataclass(frozen=True)
class AdoptionResult:
    folds: dict[str, list[FoldResult]]
    adopted: str
    reasons: list[str]
    # per judged rung: lower bound of kept minus compared mean R over all folds, None without one
    pooled: dict[str, float | None] = field(default_factory=dict)


def fold_raised(
    fold: int, model: Sequence[TradeR], baseline: Sequence[TradeR], rule: ModelRule
) -> FoldResult:
    """Raised only with ``min_fold_trades`` kept trades, both bounds, and the model's above."""

    def bound(trades: Sequence[TradeR]) -> float | None:
        try:
            return expectancy_lower_bound(
                trades,
                float(rule.lower_bound_confidence),
                n_boot=rule.bootstrap_samples,
                seed=[rule.seed, fold],  # type: ignore[arg-type]  # numpy takes a sequence
            )
        except Insufficient:
            return None

    ours, theirs = bound(model), bound(baseline)
    raised = (
        len(model) >= rule.min_fold_trades
        and ours is not None
        and theirs is not None
        and ours > theirs
    )
    return FoldResult(fold, len(model), len(baseline), ours, theirs, raised)


def pooled_gain(
    model: Sequence[TradeR], baseline: Sequence[TradeR], rule: ModelRule
) -> float | None:
    """Lower bound of the gain in mean R over all folds together, or None if undefined."""
    try:
        return expectancy_difference_lower_bound(
            model,
            baseline,
            float(rule.pooled_confidence),
            n_boot=rule.bootstrap_samples,
            seed=[rule.seed, rule.folds + 1],  # folds use [seed, 1..folds]
        )
    except Insufficient:
        return None


def ladder_decision(folds: Sequence[Mapping[str, Any]], rule: ModelRule) -> AdoptionResult:
    """Judge each rung of ``ModelAdoption.folds``, lowest first, against the highest rung below
    it that was adopted (the rules keep every trade)."""
    if len(folds) != rule.folds:
        reason = f"the ladder has {len(folds)} folds, the rules require {rule.folds}"
        return AdoptionResult({}, RUNGS[0], [reason])
    present = {rung for fold in folds for trade in fold["trades"] for rung in trade["kept"]}
    results: dict[str, list[FoldResult]] = {}
    reasons: list[str] = []
    pooled: dict[str, float | None] = {}
    adopted = RUNGS[0]
    for rung in RUNGS[1:]:
        if rung not in present:
            continue
        judged = []
        all_model: list[TradeR] = []
        all_baseline: list[TradeR] = []
        for fold in folds:
            model: list[TradeR] = []
            baseline: list[TradeR] = []
            for row in fold["trades"]:
                closed = datetime.fromisoformat(row["closed"])
                trade = TradeR(row["pair"], closed, float(row["r"]))
                if row["kept"][rung]:
                    model.append(trade)
                if adopted == RUNGS[0] or row["kept"][adopted]:
                    baseline.append(trade)
            judged.append(fold_raised(fold["fold"], model, baseline, rule))
            all_model += model
            all_baseline += baseline
        results[rung] = judged
        count = sum(f.raised for f in judged)
        gain = pooled[rung] = pooled_gain(all_model, all_baseline, rule)
        shown = "none" if gain is None else f"{gain:.4f}"
        reasons.append(
            f"{rung} against {adopted}: raised {count} of {rule.folds} folds, needs "
            f"{rule.min_folds_improved}; pooled gain at {rule.pooled_confidence}: {shown} R, "
            "needs above 0"
        )
        if count >= rule.min_folds_improved and gain is not None and gain > 0:
            adopted = rung
    return AdoptionResult(results, adopted, reasons, pooled)


@dataclass(frozen=True)
class AdoptionCalibration:
    rules_sha256: str
    runs: int
    seed: int
    null_adoptions: int
    power_adoptions: int
    passed: bool
    failed: list[str]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def missed_targets(
    target: AdoptionCalibrationTargets, null_adoptions: int, power_adoptions: int
) -> list[str]:
    failed = []
    if null_adoptions > target.max_null_adoptions:
        failed.append(f"null adoptions {null_adoptions} > {target.max_null_adoptions}")
    if power_adoptions < target.min_power_adoptions:
        failed.append(f"power adoptions {power_adoptions} < {target.min_power_adoptions}")
    return failed


def synthetic_folds(
    target: AdoptionCalibrationTargets, folds: int, run: int, *, power: bool
) -> list[dict[str, Any]]:
    """One run, shaped as ``ModelAdoption.folds`` rows that ``ladder_decision`` reads: per
    fold every trade, and which of them each rung above the rules keeps.

    Each rung is an independent model. Null: no trade has an edge and a model keeps at
    random. Power: every second trade has ``+planted_edge_r`` and the others
    ``-planted_edge_r``; a model tells them apart with probability ``planted_accuracy``."""
    n = target.trades_per_fold
    win, loss = float(target.win_r), float(target.loss_r)
    good = np.arange(n) % 2 == 0
    if power:
        planted = float(target.planted_edge_r)
        edge = np.where(good, planted, -planted)
        accuracy = float(target.planted_accuracy)
        keep = np.where(good, accuracy, 1.0 - accuracy)
    else:
        edge = np.zeros(n)
        keep = np.full(n, float(target.keep_share))
    width = timedelta(weeks=target.weeks_per_fold)
    # one stream per rung index: 0 (the rules) draws the outcomes, the others the picks
    streams = [
        np.random.default_rng([target.seed, run, int(power), index]) for index in range(len(RUNGS))
    ]
    out = []
    for fold in range(folds):
        rs = np.where(streams[0].random(n) < (edge - loss) / (win - loss), win, loss).tolist()
        kept = {
            rung: (streams[index].random(n) < keep).tolist()
            for index, rung in enumerate(RUNGS[1:], start=1)
        }
        start = _T0 + width * fold
        trades = [
            {
                "pair": "BTC/USDT",
                "closed": (start + width * i / n).isoformat(),
                "r": r,
                "kept": {rung: picks[i] for rung, picks in kept.items()},
            }
            for i, r in enumerate(rs)
        ]
        out.append({"fold": fold + 1, "trades": trades})
    return out


def calibrate_adoption(rules: GovernanceRules) -> AdoptionCalibration:
    """How often the whole ladder adopts some model when none has skill (null) and when each
    finds a planted edge (power), decided by ``ladder_decision`` as adoption is.
    Deterministic; raises ``ValueError`` without a models section."""
    rule = rules.models
    if rule is None:
        raise ValueError("governance rules have no models section")
    target = rule.calibration
    adoptions = []
    for power in (False, True):
        adopted = 0
        for run in range(target.runs):
            folds = synthetic_folds(target, rule.folds, run, power=power)
            adopted += ladder_decision(folds, rule).adopted != RUNGS[0]
        adoptions.append(adopted)
    null, found = adoptions
    failed = missed_targets(target, null, found)
    return AdoptionCalibration(
        rules_sha256=rules.rules_sha256(),
        runs=target.runs,
        seed=target.seed,
        null_adoptions=null,
        power_adoptions=found,
        passed=not failed,
        failed=failed,
    )


def _markdown(result: AdoptionCalibration) -> str:
    lines = [
        "# Model adoption calibration",
        "",
        "Synthetic trades; this tests the adoption test, not any model or strategy.",
        "",
        f"- Result: {'PASS' if result.passed else 'FAIL'}",
        f"- Rules hash: `{result.rules_sha256}`",
        f"- Runs: {result.runs}, seed: {result.seed}",
        f"- Models without skill adopted: {result.null_adoptions}",
        f"- Models that find the planted edge adopted: {result.power_adoptions}",
    ]
    if result.failed:
        lines += ["", "## Missed", ""] + [f"- {miss}" for miss in result.failed]
    return "\n".join(lines) + "\n"


def write_adoption(result: AdoptionCalibration, out_dir: Path) -> tuple[Path, Path]:
    """``adoption-<first 8 of the rules hash>.json`` and ``.md`` in ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"adoption-{result.rules_sha256[:8]}"
    json_path, md_path = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(result.to_json(), indent=2, sort_keys=True) + "\n")
    md_path.write_text(_markdown(result))
    return json_path, md_path
