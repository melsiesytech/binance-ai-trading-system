"""Two-year replay of the suspension and retirement rules on synthetic trades (spec 6.5).

A decaying strategy must be suspended within a stated number of trades and a stable one
rarely. Trades are ``win_r`` or ``loss_r`` with the probability that gives the wanted edge.
One reference of one-slot trades is shared by every run; run ``i`` draws one series of
uniforms, which makes both its stable and its decaying path. The suspension rule is the
CUSUM shortfall rule of ``decisions.suspension_checks`` (D-82): a run is suspended at the
first trade count from ``min_dry_run_trades`` on at which the tally is above the threshold,
which is when the ops job's check fires (it judges the highest tally since
``min_dry_run_trades``, ``decisions.max_shortfall``, so a missed run of the job changes
nothing). The reference check and the threshold come from the same decision functions, and
the tally is the same recursion as ``decisions.cusum_shortfall``, computed for all runs at
once (the tests hold it equal to the per-trade loop). Retirement and reinstatement are fixed
timelines through the decision functions.

The rules are judged on ``averaged_replay`` (owner decision D-82, 2026-12-22, "average over
100 replays"): ``REPLAY_RUNS`` independent replays, seeds ``replay.seed`` to
``replay.seed + REPLAY_RUNS - 1``, pass iff the mean detections reach ``min_detections`` and
the mean false suspensions stay at or below ``max_false_suspensions`` (and every retirement
check passes). Pure: no ledger, no market data; only ``write_replay`` touches the disk."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from trading_system.domain.governance import GovernanceEvidence, trades_digest
from trading_system.governance import decisions
from trading_system.governance.rules import GovernanceRules, SuspensionRule

_Floats = npt.NDArray[np.float64]
_T0 = datetime(2000, 1, 3, tzinfo=UTC)  # any Monday: the timelines only use differences
_REFERENCE_STREAM = 2**32 - 1  # the reference's rng stream; no run index reaches it
# Owner decision D-82 (2026-12-22): the replay is judged on the mean over this many
# independent replays (seeds replay.seed, replay.seed + 1, ...). A code constant, not a rule
# value: governance.yaml has no key for it, so a change of it needs a governance code version
# bump (rules.GOVERNANCE_CODE_VERSION), which voids any signature.
REPLAY_RUNS = 100


@dataclass(frozen=True)
class ReplayResult:
    """``trades_to_suspend`` counts trades after the onset of the decay, over the decaying
    runs whose first suspension came after it (also those too late to be detections)."""

    rules_sha256: str
    runs: int
    seed: int
    trades_per_run: int
    detections: int
    early_suspensions: int
    false_suspensions: int
    median_trades_to_suspend: float | None
    p80_trades_to_suspend: float | None
    retirement_checks: dict[str, bool]
    passed: bool
    failed: list[str]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _series(uniforms: _Floats, edges: _Floats | float, win_r: float, loss_r: float) -> _Floats:
    """Trades with expectancy ``edges``: ``win_r`` with probability
    ``(edge - loss_r) / (win_r - loss_r)``, otherwise ``loss_r``."""
    return np.where(uniforms < (edges - loss_r) / (win_r - loss_r), win_r, loss_r)


def _shortfall_paths(paths: _Floats, bar_r: float) -> _Floats:
    """The tally after each trade of each row: ``decisions.cusum_shortfall`` on every prefix,
    with the same floating-point operations in the same order."""
    out = np.empty_like(paths)
    tally = np.zeros(paths.shape[0])
    for j in range(paths.shape[1]):
        tally = np.maximum(0.0, tally + (bar_r - paths[:, j]))
        out[:, j] = tally
    return out


def _first_suspensions(
    rule: SuspensionRule, reference: Sequence[float], paths: _Floats
) -> list[int | None]:
    """For each row, the first trade count at which ``decisions.suspension_checks`` fires (no
    parity check; the trades are finite): the first count from ``min_dry_run_trades`` on
    whose tally is above the threshold, or None."""
    if decisions.reference_problem(reference, [rule]) is not None:
        return [1] * paths.shape[0]  # no usable reference: suspended at once
    threshold = decisions.shortfall_threshold(rule, decisions.reference_sigma(reference))
    first_n = rule.min_dry_run_trades
    above = _shortfall_paths(paths, float(rule.bar_r))[:, first_n - 1 :] > threshold
    return [first_n + int(row.argmax()) if row.any() else None for row in above]


def _forward_evidence(suspended_at: datetime, rs: Sequence[float]) -> GovernanceEvidence:
    """A forward test of one trade every two days from the suspension on."""
    trades = [
        {"pair": "BTC/USDT", "closed": (suspended_at + timedelta(days=2 * i)).isoformat(), "r": r}
        for i, r in enumerate(rs, start=1)
    ]
    return _evidence(suspended_at, suspended_at + timedelta(days=2 * len(rs) + 1), trades)


def _evidence(
    data_from: datetime, data_to: datetime, trades: list[dict[str, Any]]
) -> GovernanceEvidence:
    return GovernanceEvidence(
        recorded_at=data_to,
        kind="forward_test",
        spec_hash="0" * 64,
        strategy_key="replay",
        version="1.0.0",
        data_from=data_from,
        data_to=data_to,
        costs={},
        pairs=["BTC/USDT"],
        trades=trades,
        trades_sha256=trades_digest(trades),
        engine_version="replay",
    )


def _retirement_checks(rules: GovernanceRules) -> dict[str, bool]:
    count = rules.reinstatement.min_forward_trades
    winners = [float(rules.replay.win_r)] * count
    losers = [float(rules.replay.loss_r)] * count

    def forward_test(suspended_at: datetime, rs: Sequence[float]) -> decisions.Check:
        trades = _forward_evidence(suspended_at, rs).trade_rs()
        return decisions.reinstatement_check(trades, rules.reinstatement, None)

    def retired(suspensions: int, since: datetime, now: datetime) -> bool:
        return decisions.retirement_check(suspensions, since, now, [rules.retirement]).fire

    failing = forward_test(_T0, losers)
    passing = forward_test(_T0, winners)
    again = _T0 + timedelta(days=2 * count + 7)  # suspended again, after the reinstatement

    early = {"pair": "BTC/USDT", "closed": (_T0 - timedelta(hours=1)).isoformat(), "r": 1.0}
    try:
        _evidence(_T0, _T0 + timedelta(days=1), [early])
        refused = False
    except ValueError:
        refused = True

    return {
        "ninety_days": (
            not decisions.may_reinstate(failing, owner_forced=False)
            and not retired(1, _T0, _T0 + timedelta(days=89, hours=23))
            and retired(1, _T0, _T0 + timedelta(days=90))
        ),
        "second_suspension": (
            not retired(1, _T0, _T0)
            and decisions.may_reinstate(passing, owner_forced=False)
            and retired(2, again, again)
        ),
        "forward_not_holdout": refused,
        "owner_forced_sticky": passing.fire
        and not decisions.may_reinstate(passing, owner_forced=True),
    }


def replay(
    rules: GovernanceRules, *, runs: int | None = None, seed: int | None = None
) -> ReplayResult:
    """Run the replay of ``rules``; ``runs`` and ``seed`` default to the rule set's."""
    target = rules.replay
    runs = target.runs if runs is None else runs
    seed = target.seed if seed is None else seed
    if runs < 1 or seed < 0:
        raise ValueError(f"runs must be at least 1 and seed at least 0: {runs}, {seed}")
    trades = round(target.years * 52 * target.trades_per_week)
    win, loss = float(target.win_r), float(target.loss_r)
    edge, decayed = float(target.reference_edge_r), float(target.decayed_edge_r)
    onset = target.decay_after_trades
    decaying = np.where(np.arange(trades) < onset, edge, decayed)

    draws = np.random.default_rng([seed, _REFERENCE_STREAM]).random(trades)
    reference = _series(draws, edge, win, loss).tolist()
    uniforms = np.stack([np.random.default_rng([seed, i]).random(trades) for i in range(runs)])
    stable = _first_suspensions(rules.suspension, reference, _series(uniforms, edge, win, loss))
    decay = _first_suspensions(rules.suspension, reference, _series(uniforms, decaying, win, loss))

    false = sum(at is not None for at in stable)
    early = sum(at is not None and at <= onset for at in decay)
    delays = [at - onset for at in decay if at is not None and at > onset]
    detections = sum(d <= target.max_trades_to_suspend for d in delays)
    checks = _retirement_checks(rules)

    failed: list[str] = []
    if detections < target.min_detections:
        failed.append(f"detections {detections} < {target.min_detections}")
    if false > target.max_false_suspensions:
        failed.append(f"false suspensions {false} > {target.max_false_suspensions}")
    failed += [f"retirement check {name} failed" for name, ok in checks.items() if not ok]
    return ReplayResult(
        rules_sha256=rules.rules_sha256(),
        runs=runs,
        seed=seed,
        trades_per_run=trades,
        detections=detections,
        early_suspensions=early,
        false_suspensions=false,
        median_trades_to_suspend=float(np.median(delays)) if delays else None,
        p80_trades_to_suspend=float(np.quantile(delays, 0.8)) if delays else None,
        retirement_checks=checks,
        passed=not failed,
        failed=failed,
    )


@dataclass(frozen=True)
class SeedResult:
    """One replay's counts within an averaged replay."""

    seed: int
    detections: int
    early_suspensions: int
    false_suspensions: int
    passed: bool


@dataclass(frozen=True)
class AveragedReplay:
    """The replay as the rules are judged (owner decision D-82): ``replays`` replays of
    ``runs`` runs each, seeds ``first_seed`` on. ``seeds_passing`` counts the replays that
    pass on their own; it is reported, not judged."""

    rules_sha256: str
    replays: int
    first_seed: int
    runs: int
    trades_per_run: int
    mean_detections: float
    mean_false_suspensions: float
    mean_early_suspensions: float
    seeds_passing: int
    retirement_checks: dict[str, bool]
    per_seed: list[SeedResult]
    passed: bool
    failed: list[str]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def averaged_replay(
    rules: GovernanceRules, *, replays: int = REPLAY_RUNS, runs: int | None = None
) -> AveragedReplay:
    """``replays`` replays of ``rules`` with seeds ``replay.seed`` to
    ``replay.seed + replays - 1``, each exactly ``replay(rules, runs=runs, seed=s)``. Passes
    iff the mean detections are at least ``min_detections``, the mean false suspensions at
    most ``max_false_suspensions`` and every retirement check passes. The means are compared
    as exact integer sums (``sum >= target x replays``), so no rounding decides."""
    if replays < 1:
        raise ValueError(f"replays must be at least 1: {replays}")
    target = rules.replay
    first = target.seed
    results = [replay(rules, runs=runs, seed=first + k) for k in range(replays)]
    per_seed = [
        SeedResult(r.seed, r.detections, r.early_suspensions, r.false_suspensions, r.passed)
        for r in results
    ]
    detections = sum(r.detections for r in results)
    false = sum(r.false_suspensions for r in results)
    early = sum(r.early_suspensions for r in results)
    # fixed timelines, the same in every replay; a check passes only if it passed in all
    checks = {
        name: all(r.retirement_checks[name] for r in results)
        for name in results[0].retirement_checks
    }

    failed: list[str] = []
    if detections < target.min_detections * replays:
        failed.append(
            f"mean detections {detections / replays:.2f} < {target.min_detections} "
            f"over {replays} replays"
        )
    if false > target.max_false_suspensions * replays:
        failed.append(
            f"mean false suspensions {false / replays:.2f} > {target.max_false_suspensions} "
            f"over {replays} replays"
        )
    failed += [f"retirement check {name} failed" for name, ok in checks.items() if not ok]
    return AveragedReplay(
        rules_sha256=rules.rules_sha256(),
        replays=replays,
        first_seed=first,
        runs=results[0].runs,
        trades_per_run=results[0].trades_per_run,
        mean_detections=detections / replays,
        mean_false_suspensions=false / replays,
        mean_early_suspensions=early / replays,
        seeds_passing=sum(r.passed for r in results),
        retirement_checks=checks,
        per_seed=per_seed,
        passed=not failed,
        failed=failed,
    )


def _markdown(result: ReplayResult) -> str:
    lines = [
        "# Governance replay",
        "",
        "Synthetic trades; this tests the suspension and retirement rules, not any strategy.",
        "",
        f"- Result: {'PASS' if result.passed else 'FAIL'}",
        f"- Rules hash: `{result.rules_sha256}`",
        f"- Runs: {result.runs}, seed: {result.seed}, trades per run: {result.trades_per_run}",
        f"- Decaying runs suspended in time: {result.detections}",
        f"- Decaying runs suspended before the decay: {result.early_suspensions}",
        f"- Stable runs suspended: {result.false_suspensions}",
        "- Trades from the decay to suspension (runs suspended after it): median "
        f"{result.median_trades_to_suspend}, 80th percentile {result.p80_trades_to_suspend}",
        "",
        "## Retirement checks",
        "",
    ]
    lines += [
        f"- {name}: {'pass' if ok else 'FAIL'}" for name, ok in result.retirement_checks.items()
    ]
    if result.failed:
        lines += ["", "## Missed", ""] + [f"- {miss}" for miss in result.failed]
    return "\n".join(lines) + "\n"


def _averaged_markdown(result: AveragedReplay) -> str:
    lines = [
        "# Governance replay (averaged)",
        "",
        "Synthetic trades; this tests the suspension and retirement rules, not any strategy.",
        "Judged on the mean over the replays (owner decision D-82).",
        "",
        f"- Result: {'PASS' if result.passed else 'FAIL'}",
        f"- Rules hash: `{result.rules_sha256}`",
        f"- Replays: {result.replays} (seeds {result.first_seed} to "
        f"{result.first_seed + result.replays - 1}), runs per replay: {result.runs}, "
        f"trades per run: {result.trades_per_run}",
        f"- Mean decaying runs suspended in time: {result.mean_detections}",
        f"- Mean decaying runs suspended before the decay: {result.mean_early_suspensions}",
        f"- Mean stable runs suspended: {result.mean_false_suspensions}",
        f"- Replays passing on their own: {result.seeds_passing} of {result.replays}",
        "",
        "## Retirement checks",
        "",
    ]
    lines += [
        f"- {name}: {'pass' if ok else 'FAIL'}" for name, ok in result.retirement_checks.items()
    ]
    if result.failed:
        lines += ["", "## Missed", ""] + [f"- {miss}" for miss in result.failed]
    lines += ["", "## Per seed", "", "| seed | detections | early | false | passed |"]
    lines += ["|---|---|---|---|---|"] + [
        f"| {r.seed} | {r.detections} | {r.early_suspensions} | {r.false_suspensions} | "
        f"{'yes' if r.passed else 'no'} |"
        for r in result.per_seed
    ]
    return "\n".join(lines) + "\n"


def write_replay(result: ReplayResult | AveragedReplay, out_dir: Path) -> tuple[Path, Path]:
    """``replay-<first 8 of the rules hash>.json`` and ``.md`` in ``out_dir`` for the
    averaged replay; ``replay-<hash8>-seed<seed>`` for a single one."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(result, AveragedReplay):
        stem, text = f"replay-{result.rules_sha256[:8]}", _averaged_markdown(result)
    else:
        stem, text = f"replay-{result.rules_sha256[:8]}-seed{result.seed}", _markdown(result)
    json_path, md_path = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(result.to_json(), indent=2, sort_keys=True) + "\n")
    md_path.write_text(text)
    return json_path, md_path
