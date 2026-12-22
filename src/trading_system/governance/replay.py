"""Two-year replay of the suspension and retirement rules on synthetic trades (spec 6.5).

A decaying strategy must be suspended within a stated number of trades and a stable one
rarely. Trades are ``win_r`` or ``loss_r`` with the probability that gives the wanted edge.
One reference of one-slot trades is shared by every run; run ``i`` draws one series of
uniforms, which makes both its stable and its decaying path. The suspension percentile
comes from ``decisions.reference_percentile``, once per trade count, and the cumulative
mean is compared with it after every trade, as the ops job does. Retirement and
reinstatement are fixed timelines through the decision functions. Pure: no ledger, no
market data; only ``write_replay`` touches the disk."""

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
from trading_system.governance.rules import GovernanceRules

_Floats = npt.NDArray[np.float64]
_T0 = datetime(2000, 1, 3, tzinfo=UTC)  # any Monday: the timelines only use differences
_REFERENCE_STREAM = 2**32 - 1  # the reference's rng stream; no run index reaches it
_TIE = 1e-9  # closer than this, the mean is recomputed exactly as the decision rule does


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


def _floors(rules: GovernanceRules, reference: Sequence[float], trades: int) -> _Floats:
    """The suspension floor after each trade count from ``min_dry_run_trades`` to
    ``trades``."""
    rule = rules.suspension
    return np.array(
        [
            decisions.reference_percentile(
                reference, n, rule.percentile, rule.bootstrap_samples, rule.seed
            )
            for n in range(rule.min_dry_run_trades, trades + 1)
        ],
        dtype=float,
    )


def _first_suspension(path: _Floats, floors: _Floats, first_n: int) -> int | None:
    """The trade count at which the cumulative mean is first below its floor."""
    means = (np.cumsum(path) / np.arange(1, len(path) + 1))[first_n - 1 :]
    below = means < floors
    for i in np.flatnonzero(np.abs(means - floors) < _TIE):
        below[i] = np.mean(path[: first_n + i]) < floors[i]
    hits = np.flatnonzero(below)
    return first_n + int(hits[0]) if hits.size else None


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
    floors = _floors(rules, reference, trades)
    first_n = rules.suspension.min_dry_run_trades

    early = false = 0
    delays: list[int] = []
    for i in range(runs):
        uniforms = np.random.default_rng([seed, i]).random(trades)
        stable = _series(uniforms, edge, win, loss)
        false += _first_suspension(stable, floors, first_n) is not None
        at = _first_suspension(_series(uniforms, decaying, win, loss), floors, first_n)
        if at is None:
            continue
        if at <= onset:
            early += 1
        else:
            delays.append(at - onset)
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


def write_replay(result: ReplayResult, out_dir: Path) -> tuple[Path, Path]:
    """``replay-<first 8 of the rules hash>.json`` and ``.md`` in ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"replay-{result.rules_sha256[:8]}"
    json_path, md_path = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(result.to_json(), indent=2, sort_keys=True) + "\n")
    md_path.write_text(_markdown(result))
    return json_path, md_path
