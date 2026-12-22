"""The decision rules (spec 6.5): screen, confirm, suspend, reinstate and retire.

Pure functions on records and raw per-trade R; nothing here reads a file or the ledger, or
changes a status. Rules that reduce risk (suspend, retire) fire if any given rule set fires;
reinstatement needs every one. Unusable input never promotes, and suspends."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

import numpy as np

from trading_system.domain.research import ParityCheck, ResearchTrial
from trading_system.evidence.gate import ParityGate
from trading_system.evidence.inputs import parity_result
from trading_system.evidence.parity import ParityResult, passes, result_metrics
from trading_system.evidence.stats import Insufficient, TradeR, expectancy_lower_bound
from trading_system.governance.rules import (
    GovernanceRules,
    ReinstatementRule,
    RetirementRule,
    RuleState,
    ScreenRule,
    SuspensionRule,
)


@dataclass(frozen=True)
class Check:
    """One rule's verdict: whether it fires, and why (or why not)."""

    fire: bool
    rule: str
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


def reference_percentile(
    reference_r: Sequence[float], n: int, percentile: Decimal, samples: int, seed: int
) -> float:
    """The ``percentile`` quantile of ``samples`` means of ``n`` draws with replacement from
    ``reference_r``; reproducible per ``(seed, n)``."""
    values = np.asarray(reference_r, dtype=float)
    rng = np.random.default_rng([seed, n])
    picks = rng.integers(0, len(values), size=(samples, n))
    return float(np.quantile(values[picks].mean(axis=1), float(percentile)))


def screen_check(trial: ResearchTrial | None, rule: ScreenRule) -> Check:
    """Enough trades and a high enough point expectancy in the spec's trial."""
    name = "screen.trial"
    if trial is None:
        return Check(False, name, "no trial for this spec")
    metrics: Any = trial.metrics
    if trial.engine == "screener":
        metrics = metrics.get("standalone")
        if not isinstance(metrics, dict):
            return Check(False, name, "malformed metric: standalone")
    elif trial.engine != "freqtrade":
        return Check(False, name, f"a trial of engine {trial.engine} cannot screen")
    trades, expectancy = metrics.get("trades"), metrics.get("expectancy_r")
    if type(trades) is not int or trades < 0:
        return Check(False, name, f"malformed metric: trades = {trades!r}")
    if type(expectancy) not in (int, float) or not math.isfinite(expectancy):
        return Check(False, name, f"malformed metric: expectancy_r = {expectancy!r}")
    fire = trades >= rule.min_trades and Decimal(repr(float(expectancy))) > rule.min_expectancy_r
    reason = (
        f"{trades} trades (at least {rule.min_trades}), expectancy {expectancy:.4f} R "
        f"(above {rule.min_expectancy_r})"
    )
    return Check(fire, name, reason, {"trades": trades, "expectancy_r": expectancy})


def _measured(check: ParityCheck) -> tuple[ParityResult | None, str]:
    """The recomputed result, or None and why there is none."""
    try:
        result = parity_result(check)
    except ValueError as exc:
        return None, str(exc)
    if result is None:
        return None, f"parity check refused: {check.metrics.get('reason', 'no reason recorded')}"
    return result, ""


def _parity_passes(result: ParityResult, gate: ParityGate) -> bool:
    return passes(
        result,
        min_trade_match=gate.min_trade_match,
        max_expectancy_diff_r=gate.max_expectancy_diff_r,
        min_trades=gate.min_trades,
    )


def _parity_reason(result: ParityResult) -> str:
    return (
        f"match share {result.match_share:.4f}, expectancy difference "
        f"{result.expectancy_diff_r} R, {result.freqtrade_trades} Freqtrade trades"
    )


def confirm_check(check: ParityCheck | None, gate: ParityGate) -> Check:
    """Parity recomputed from the check's counts; the stored ``passed`` is never read."""
    name = "confirm.parity"
    if check is None:
        return Check(False, name, "no parity check for this spec")
    result, why = _measured(check)
    if result is None:
        return Check(False, name, why)
    return Check(_parity_passes(result, gate), name, _parity_reason(result), result_metrics(result))


def _expectancy_check(
    dry_run_r: Sequence[float], reference_r: Sequence[float], rules: Sequence[SuspensionRule]
) -> Check | None:
    n = len(dry_run_r)
    for rule in rules:
        if n < rule.min_dry_run_trades:
            continue
        mean = float(np.mean(dry_run_r))
        floor = reference_percentile(
            reference_r, n, rule.percentile, rule.bootstrap_samples, rule.seed
        )
        if mean < floor:
            return Check(
                True,
                "suspend.expectancy",
                f"dry-run expectancy {mean:.4f} R over {n} trades is below the "
                f"{rule.percentile} quantile {floor:.4f} R of the one-slot simulation",
                {
                    "trades": n,
                    "expectancy_r": mean,
                    "percentile": str(rule.percentile),
                    "percentile_r": floor,
                },
            )
    return None


def suspension_checks(
    dry_run_r: Sequence[float],
    reference_r: Sequence[float] | None,
    parity_after_entry: ParityCheck | None,
    rule_sets: Sequence[SuspensionRule],
    gate_parity: ParityGate,
) -> list[Check]:
    """Every suspension rule that fires. An empty ``rule_sets`` is the caller's case (rules
    unusable)."""
    checks: list[Check] = []
    usable = bool(reference_r) and all(math.isfinite(r) for r in reference_r or ())
    if not usable:
        checks.append(Check(True, "suspend.no_reference", "no usable one-slot reference"))
    if not all(math.isfinite(r) for r in dry_run_r):
        checks.append(Check(True, "suspend.data", "non-finite R among the dry-run trades"))
    elif usable and reference_r is not None:
        below = _expectancy_check(dry_run_r, reference_r, rule_sets)
        if below is not None:
            checks.append(below)
    if parity_after_entry is not None:
        result, why = _measured(parity_after_entry)
        if result is None:
            checks.append(Check(True, "suspend.data", why))
        elif not _parity_passes(result, gate_parity):
            checks.append(
                Check(True, "suspend.parity", _parity_reason(result), result_metrics(result))
            )
    return checks


def reinstatement_check(
    forward: Sequence[TradeR], rule: ReinstatementRule, signed_rule: ReinstatementRule | None
) -> Check:
    """The forward test after a suspension passes every given rule set."""
    name = "reinstate.forward"
    n = len(forward)
    bounds: list[float] = []
    for each in (r for r in (rule, signed_rule) if r is not None):
        if n < each.min_forward_trades:
            return Check(
                False,
                name,
                f"{n} forward trades, {each.min_forward_trades} needed",
                {"trades": n},
            )
        try:
            bound = expectancy_lower_bound(
                forward,
                float(each.lower_bound_confidence),
                n_boot=each.bootstrap_samples,
                seed=each.seed,
            )
        except Insufficient as exc:
            return Check(False, name, str(exc), {"trades": n})
        bounds.append(bound)
        if not bound > float(each.min_lower_bound_r):
            return Check(
                False,
                name,
                f"lower bound {bound:.4f} R is not above {each.min_lower_bound_r}",
                {"trades": n, "lower_bound_r": bound},
            )
    return Check(
        True,
        name,
        f"{n} forward trades, lower bound {min(bounds):.4f} R",
        {"trades": n, "lower_bound_r": min(bounds)},
    )


def may_reinstate(check: Check, *, owner_forced: bool) -> bool:
    """A passing forward test reinstates, unless the owner forced the suspension."""
    return check.fire and not owner_forced


def retirement_check(
    suspensions: int,
    suspended_since: datetime,
    now: datetime,
    rule_sets: Sequence[RetirementRule],
) -> Check:
    """Suspended too often, or for too long, under any rule set."""
    suspended = now - suspended_since
    metrics = {"suspensions": suspensions, "suspended_days": suspended.days}
    if any(suspensions >= rule.max_suspensions for rule in rule_sets):
        return Check(True, "retire.suspended_twice", f"suspended {suspensions} times", metrics)
    fire = any(suspended >= timedelta(days=rule.max_suspended_days) for rule in rule_sets)
    return Check(fire, "retire.suspended_days", f"suspended for {suspended.days} days", metrics)


def risk_rule_sets(state: RuleState) -> list[GovernanceRules]:
    """The rule sets that suspension and retirement run with: the file's and the last signed
    one. Empty means the rules are unusable and the caller fails closed: neither exists, or a
    signed event exists whose stored rules are unusable (the file alone could be a loosening
    of them)."""
    # ``signed`` needs a usable snapshot, so an unusable one is never signed: no rule set the
    # file alone defines may replace the signed one it could be loosening
    if state.snapshot_unusable:
        return []
    sets: list[GovernanceRules] = []
    for rules in (state.current, state.signed_snapshot):
        if rules is not None and all(rules.rules_sha256() != s.rules_sha256() for s in sets):
            sets.append(rules)
    return sets
