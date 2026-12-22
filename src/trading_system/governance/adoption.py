"""The model adoption test (spec 6.6) and its calibration on synthetic trades.

A model is a trade filter. It raises a walk-forward fold when the out-of-sample expectancy
lower bound of the trades it keeps is above the bound of the trades it is compared with. A
rung of the ladder is adopted when it raises enough folds. Pure: no ledger, no market data;
only ``write_adoption`` touches the disk."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from trading_system.domain.models import RUNGS
from trading_system.evidence.stats import Insufficient, TradeR, expectancy_lower_bound, week_key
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


def _raised(kept: int, bound: float | None, baseline: float | None, rule: ModelRule) -> bool:
    return (
        kept >= rule.min_fold_trades
        and bound is not None
        and baseline is not None
        and bound > baseline
    )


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
    raised = _raised(len(model), ours, theirs, rule)
    return FoldResult(fold, len(model), len(baseline), ours, theirs, raised)


def ladder_decision(folds: Sequence[Mapping[str, Any]], rule: ModelRule) -> AdoptionResult:
    """Judge each rung of ``ModelAdoption.folds``, lowest first, against the highest rung below
    it that was adopted (the rules keep every trade)."""
    if len(folds) != rule.folds:
        reason = f"the ladder has {len(folds)} folds, the rules require {rule.folds}"
        return AdoptionResult({}, RUNGS[0], [reason])
    present = {rung for fold in folds for trade in fold["trades"] for rung in trade["kept"]}
    results: dict[str, list[FoldResult]] = {}
    reasons: list[str] = []
    adopted = RUNGS[0]
    for rung in RUNGS[1:]:
        if rung not in present:
            continue
        judged = []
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
        results[rung] = judged
        count = sum(f.raised for f in judged)
        reasons.append(
            f"{rung} against {adopted}: raised {count} of {rule.folds} folds, needs "
            f"{rule.min_folds_improved}"
        )
        if count >= rule.min_folds_improved:
            adopted = rung
    return AdoptionResult(results, adopted, reasons)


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
) -> list[tuple[list[TradeR], npt.NDArray[np.bool_]]]:
    """One run: per fold, every trade (the rules keep them all) and which the model keeps.

    Null: no trade has an edge and the model keeps at random. Power: every second trade has
    ``+planted_edge_r`` and the others ``-planted_edge_r``; the model tells them apart with
    probability ``planted_accuracy``."""
    n = target.trades_per_fold
    win, loss = float(target.win_r), float(target.loss_r)
    good = np.arange(n) % 2 == 0
    if power:
        planted = float(target.planted_edge_r)
        edge = np.where(good, planted, -planted)
        keep_share = float(target.planted_accuracy)
        keep = np.where(good, keep_share, 1.0 - keep_share)
    else:
        edge = np.zeros(n)
        keep = np.full(n, float(target.keep_share))
    width = timedelta(weeks=target.weeks_per_fold)
    rng = np.random.default_rng([target.seed, run, int(power)])
    out = []
    for fold in range(folds):
        rs = np.where(rng.random(n) < (edge - loss) / (win - loss), win, loss)
        kept = rng.random(n) < keep
        start = _T0 + width * fold
        trades = [TradeR("BTC/USDT", start + width * i / n, r) for i, r in enumerate(rs.tolist())]
        out.append((trades, kept))
    return out


class WeeklyBounds:
    """``expectancy_lower_bound`` as ``fold_raised`` calls it, for synthetic folds. Every run
    has the same close times, so the weeks of a fold and the resampled week picks are worked
    out once. Equal to the loop definition to the last bit."""

    def __init__(self, rule: ModelRule) -> None:
        self._rule = rule
        self._weeks: dict[int, list[slice]] = {}
        self._picks: dict[tuple[int, int], npt.NDArray[np.int64]] = {}

    def _slices(self, fold: int, trades: Sequence[TradeR]) -> list[slice]:
        if fold not in self._weeks:
            keys = [week_key(t.closed) for t in trades]  # in time order
            starts = [i for i, k in enumerate(keys) if i == 0 or k != keys[i - 1]]
            ends = [*starts[1:], len(keys)]
            self._weeks[fold] = [slice(a, b) for a, b in zip(starts, ends, strict=True)]
        return self._weeks[fold]

    def __call__(
        self, fold: int, trades: Sequence[TradeR], kept: npt.NDArray[np.bool_]
    ) -> float | None:
        rs = np.array([t.r for t in trades])
        weeks = [rs[s][kept[s]].tolist() for s in self._slices(fold, trades)]
        weeks = [w for w in weeks if w]
        k = len(weeks)
        if k < 2:
            return None
        rule = self._rule
        if (fold, k) not in self._picks:
            rng = np.random.default_rng([rule.seed, fold])
            self._picks[fold, k] = rng.integers(0, k, size=(rule.bootstrap_samples, k))
        picks = self._picks[fold, k]
        sums = np.array([sum(w) for w in weeks], dtype=float)
        counts = np.array([len(w) for w in weeks], dtype=float)
        means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
        return float(np.quantile(means, 1.0 - float(rule.lower_bound_confidence)))


def calibrate_adoption(rules: GovernanceRules) -> AdoptionCalibration:
    """How often the adoption test adopts a model with no skill (null) and one that finds a
    planted edge (power). Deterministic; raises ``ValueError`` without a models section."""
    rule = rules.models
    if rule is None:
        raise ValueError("governance rules have no models section")
    target = rule.calibration
    bounds = WeeklyBounds(rule)
    adoptions = []
    for power in (False, True):
        adopted = 0
        for run in range(target.runs):
            raised = 0
            folds = synthetic_folds(target, rule.folds, run, power=power)
            for number, (trades, kept) in enumerate(folds, start=1):
                every = np.ones(len(trades), dtype=bool)
                raised += _raised(
                    int(kept.sum()),
                    bounds(number, trades, kept),
                    bounds(number, trades, every),
                    rule,
                )
            adopted += raised >= rule.min_folds_improved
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
