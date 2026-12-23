"""The autonomous governance job (Phase 11; replaces the D-39 drift pause).

Every run evaluates the registry strategies and every strategy whose newest ledger row is
live (PAPER, legacy VALIDATED) or SUSPENDED, also when its key left the registry or the
registry cannot be read (``strategy_keys``; an unreadable registry is the persisting
condition ``governance.registry``). For each, the risk-reducing steps come first and always
run, signed or not (spec 6.5):

1. a live (PAPER, legacy VALIDATED) strategy is suspended when a suspension rule fires under
   any usable rule set (the current file and the last signed set), when the rules are
   unusable (``suspend.rules_unusable``), or when it cannot be evaluated (``suspend.error``);
2. a SUSPENDED strategy is retired when a retirement rule fires (never without usable rules:
   it then stays SUSPENDED, which opens no trades).

Parity after entry is judged on the newest check over any pair set and on the newest check
over the full allowlist; either failing suspends. A risk-reducing step that fails or is
refused blocks every forward step of that strategy in the same run, and is reported as a
persisting condition (``GovernanceRun.conditions``) that the ops ``Alerter`` de-duplicates.

Only then, and only when ``freeze_reasons`` is empty (governance rules signed, gate signed and
calibrated, kill switch off), may one forward step run per registry strategy: DRAFT/BACKTESTED
-> SCREENED, SCREENED -> CONFIRMED, CONFIRMED -> PAPER (through ``check_promotion``), or
SUSPENDED -> PAPER on forward evidence (a forward test at gate.yaml's current stress
multipliers, and a one-slot reference of the current engine over the current allowlist). The
write into PAPER re-checks, inside its transaction, that no other strategy is live, the kill
switch is off and, for a reinstatement, that the owner does not hold the suspension.

After the strategies, ``governance.models.run_models`` takes the model steps (spec 6.6) with
the same freeze reasons: a model is retired always, signed or not (critical alert for an ACTIVE
one); it moves forward (RESEARCH -> CANDIDATE -> VALIDATED -> ACTIVE, one step per run) only
when promotion is open. Its transitions are ``GovernanceRun.model_transitions``.

The job never creates, sizes or approves a trade, never writes ``config/``, and every
statistic is recomputed here from raw per-trade R. Fail closed: anything doubtful means no
promotion, and a live strategy that cannot be evaluated is suspended."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from trading_system.config.risk import RiskConfig, load_risk_config
from trading_system.domain.enums import StrategyStatus
from trading_system.domain.governance import GovernanceEvidence, StrategyTransition
from trading_system.domain.intelligence import LIVE_STATUSES, StrategyDefinition
from trading_system.domain.models import ModelTransition
from trading_system.domain.research import ParityCheck, ResearchTrial
from trading_system.domain.versions import ConfigVersion
from trading_system.evidence.gate import GateConfig, ParityGate, load_gate
from trading_system.evidence.inputs import SCHEMA, latest_full_parity, report_spec_hash
from trading_system.governance import owner
from trading_system.governance import rules as gr
from trading_system.governance.decisions import (
    Check,
    confirm_check,
    cusum_shortfall,
    max_shortfall,
    may_reinstate,
    reference_problem,
    reference_sigma,
    reinstatement_check,
    retirement_check,
    risk_rule_sets,
    screen_check,
    shortfall_threshold,
    suspension_checks,
)
from trading_system.governance.library import LibraryRow, governance_header, library_view
from trading_system.governance.models import run_models
from trading_system.governance.provenance import forward_mismatch, reference_mismatch
from trading_system.governance.states import (
    RuleStamp,
    TransitionRefused,
    apply_transition,
    identity,
)
from trading_system.integrations.freqtrade.guard import load_allowlist
from trading_system.intelligence.evaluation.ledger_view import trade_outcomes
from trading_system.intelligence.evaluation.trades import TradeOutcome
from trading_system.models.artefact import default_models_dir
from trading_system.ops.alerts import Alert, CheckState
from trading_system.ops.scheduler import JobResult
from trading_system.persistence.ledger import Ledger
from trading_system.risk import controls
from trading_system.strategies.promotion import (
    FIRST_USE,
    PROMOTED,
    PromotionRefused,
    check_promotion,
    promoted_at,
    promotion_record,
    read_report,
)

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_US = timedelta(microseconds=1)
_REASON_MAX = 300
SUSPENDED_KIND = "strategy.suspended"
RETIRED_KIND = "strategy.retired"
RULES_CONDITION = "governance.rules"
REGISTRY_CONDITION = "governance.registry"
_DONE = frozenset({StrategyStatus.SUSPENDED, StrategyStatus.RETIRED})
_HELD = frozenset({StrategyStatus.SUSPENDED})
REINSTATED_KIND = "strategy.reinstated"
_FORWARD_KIND = {
    StrategyStatus.SCREENED: "strategy.screened",
    StrategyStatus.CONFIRMED: "strategy.confirmed",
}
# The first firing check names the suspension (spec order: reference, data, parity, results).
_ORDER = {"suspend.no_reference": 0, "suspend.data": 1, "suspend.parity": 2}
# Never used to judge anything: suspension_checks only reads the parity thresholds when a
# parity check after entry exists, and without a usable gate that case is an error.
_NO_PARITY = ParityGate(
    min_trade_match=Decimal(1), max_expectancy_diff_r=Decimal("1e-9"), min_trades=1
)


@dataclass(frozen=True)
class GovernancePaths:
    """``reports_dir / "validation"`` holds the ``validate`` reports; ``models_dir`` the model
    artefacts (read only)."""

    config_dir: Path
    reports_dir: Path
    models_dir: Path = field(default_factory=default_models_dir)


@dataclass(frozen=True)
class GovernanceRun:
    """What one run did: the transitions it wrote, why promotion is frozen (empty: open),
    one note per strategy and step, and the owner's one-off alerts (a suspension, retirement,
    promotion or reinstatement). ``failed``: a write the job wanted to make (a suspension or
    retirement) did not happen. ``conditions``: states that persist from run to run (the rules
    unusable, a risk-reducing step that could not be done), keyed ``governance.rules`` and
    ``governance.check.<key>``; the ops service passes them to ``Alerter.observe`` so a
    persisting condition is alerted once per repeat window, not every run."""

    transitions: list[StrategyTransition]
    frozen: list[str]
    notes: list[str]
    alerts: list[Alert]
    failed: bool = False
    conditions: dict[str, CheckState] = field(default_factory=dict)
    model_transitions: list[ModelTransition] = field(default_factory=list)


def condition_alerts(run: GovernanceRun) -> list[Alert]:
    """The run's conditions that are not ok, as alerts (for callers without an ``Alerter``)."""
    return [
        Alert(state.level, key, f"{key}: {state.detail}")
        for key, state in run.conditions.items()
        if state.level != "ok"
    ]


def find_promotion_report(validation_dir: Path, spec: str) -> Path | None:
    """The newest file, by name, that is a schema-3 report of exactly ``spec`` with a
    first-use holdout. Unreadable files are skipped."""
    try:
        files = sorted(
            (p for p in validation_dir.glob("*.json") if p.is_file()),
            key=lambda p: p.name,
            reverse=True,
        )
    except OSError:
        return None
    for path in files:
        try:
            data = json.loads(path.read_bytes())
            if not isinstance(data, dict) or data.get("schema") != SCHEMA:
                continue
            if report_spec_hash(data) != spec:
                continue
            hold = data.get("holdout")
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(hold, dict) and hold.get("label") == FIRST_USE:
            return path
    return None


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:_REASON_MAX]


def _alert_text(d: StrategyDefinition, to: StrategyStatus, check: Check) -> str:
    return f"{d.strategy_key} {d.version} {to.value} ({check.rule}): {check.reason}. " + (
        "It opens no new trades."
    )


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


@dataclass
class _Run:
    ledger: Ledger
    paths: GovernancePaths
    now: datetime
    state: gr.RuleState
    sets: list[gr.GovernanceRules]
    gate: GateConfig | None
    risk: RiskConfig | None
    frozen: list[str]
    stamp: RuleStamp
    transitions: list[StrategyTransition] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
    conditions: dict[str, CheckState] = field(default_factory=dict)
    failed: bool = False
    blocked: set[str] = field(default_factory=set)
    """Keys whose risk-reducing step failed or was refused in this run: no forward step."""
    registry: frozenset[str] = frozenset()
    """The registry keys: only they may take a forward step (the bot loads only them)."""
    _outcomes: list[TradeOutcome] | None = None
    _allowlist: list[str] | None = None

    # -- shared reads ----------------------------------------------------------------------

    def outcomes(self) -> list[TradeOutcome]:
        if self._outcomes is None:
            self._outcomes = trade_outcomes(self.ledger)
        return self._outcomes

    def allowlist(self) -> list[str]:
        """The full pair allowlist, as ``research parity`` uses it (raises if unreadable)."""
        if self._allowlist is None:
            self._allowlist = load_allowlist(self.paths.config_dir / "freqtrade" / "pairs.json")
        return self._allowlist

    def full_parity(self, spec: str, after: datetime | None = None) -> ParityCheck | None:
        """The newest ParityCheck of ``spec`` (recorded after ``after``) over exactly the full
        allowlist; a check over a narrowed pair set does not count."""
        return latest_full_parity(self.ledger, spec, self.allowlist(), after)

    def parity_after(self, spec: str, after: datetime) -> ParityCheck | None:
        """The newest ParityCheck of ``spec`` recorded after ``after``, over any pair set."""
        rows = self.ledger.recorded_since(ParityCheck, after, spec_hash=spec)
        return next((r for r in rows if r.recorded_at > after), None)  # newest first

    # -- persisting conditions -----------------------------------------------------------------

    def trouble(self, key: str, detail: str) -> None:
        """A risk-reducing step of ``key`` could not be done: critical until it can."""
        name = f"governance.check.{key}"
        before = self.conditions.get(name)
        text = detail if before is None else f"{before.detail}; {detail}"
        self.conditions[name] = CheckState("critical", text[: _REASON_MAX * 2])
        self.blocked.add(key)
        self.failed = True

    # -- writing -----------------------------------------------------------------------------

    def change(
        self,
        d: StrategyDefinition,
        to: StrategyStatus,
        check: Check,
        evidence: dict[str, Any],
        kind: str,
        payload: dict[str, Any] | None = None,
    ) -> StrategyDefinition | None:
        """One status change by the rules; None (and a note) if it was refused."""
        at = max(self.now, d.recorded_at + _US)
        try:
            row, record = apply_transition(
                self.ledger,
                d,
                to,
                trigger="rules",
                rule=check.rule,
                reason=(check.reason or check.rule)[:500],
                evidence=evidence,
                stamp=self.stamp,
                event_kind=kind,
                now=at,
                event_payload=payload,
            )
        except TransitionRefused as exc:
            self.notes.append(f"{d.strategy_key}: {to.value} refused: {exc}")
            return None
        self.transitions.append(record)
        return row

    def reduce(
        self, d: StrategyDefinition, to: StrategyStatus, check: Check, evidence: dict[str, Any]
    ) -> StrategyDefinition | None:
        """A risk-reducing change, with a critical alert. A write that fails or is refused
        blocks every forward step of the strategy in this run. It is a persisting condition,
        unless the strategy is already SUSPENDED or RETIRED by a newer row (the other change
        won the race)."""
        key = d.strategy_key
        kind = SUSPENDED_KIND if to is StrategyStatus.SUSPENDED else RETIRED_KIND
        try:
            row = self.change(d, to, check, evidence, kind)
        except Exception as exc:  # the ledger refused the write: tell the owner, try next run
            row = None
            self.notes.append(f"{key}: {to.value} not written: {_error(exc)}")
        if row is None:
            self.blocked.add(key)
            try:
                newest = self.ledger.latest(StrategyDefinition, strategy_key=key)
            except Exception as exc:
                newest = None
                self.notes.append(f"{key}: re-reading the status failed: {_error(exc)}")
            if newest is not None and newest.id != d.id and newest.status in _DONE:
                self.notes.append(f"{key}: already {newest.status.value} (changed meanwhile)")
                return None
            self.trouble(
                key,
                f"{key} {d.version} should be {to.value} ({check.rule}) but the change was "
                "not written; the job retries every run.",
            )
            return None
        self.alerts.append(
            Alert("critical", f"governance.{d.strategy_key}", _alert_text(d, to, check))
        )
        return row

    # -- step 2: suspension ------------------------------------------------------------------

    def entry_time(self, d: StrategyDefinition, spec: str) -> datetime:
        """When the current dry-run began: the newest transition of ``spec`` into PAPER (the
        promotion or the reinstatement); for a legacy VALIDATED row without one, its
        promotion event; else the row itself."""
        for t in self.ledger.recorded_since(StrategyTransition, _EPOCH, spec_hash=spec):
            if t.to_status is StrategyStatus.PAPER:
                return t.recorded_at
        return promoted_at(self.ledger, d) or d.recorded_at

    def reference(self, spec: str) -> GovernanceEvidence | None:
        """The newest one-slot reference of ``spec``; a stored row that no longer validates
        (for example trades that do not match their hash) counts as missing."""
        try:
            ref = self.ledger.latest(GovernanceEvidence, kind="one_slot_reference", spec_hash=spec)
            if ref is not None:
                ref.trade_rs()
        except ValueError:
            return None
        return ref

    def evaluate_live(self, d: StrategyDefinition, spec: str) -> tuple[list[Check], dict[str, Any]]:
        entry = self.entry_time(d, spec)
        rows = self.ledger.recorded_since(StrategyDefinition, _EPOCH, strategy_key=d.strategy_key)
        same = {r.id for r in rows if identity(self.ledger, r) == spec}
        mine = sorted(
            (
                o
                for o in self.outcomes()
                if o.definition_id in same and o.closed_at is not None and o.closed_at > entry
            ),
            key=lambda o: o.closed_at or entry,
        )
        dry_run_r = [o.r_multiple for o in mine]
        ref = self.reference(spec)
        reference_r = None if ref is None else [t.r for t in ref.trade_rs()]
        # Both the newest check after entry (any pair set) and the newest full-allowlist one are
        # judged: either failing suspends, so a narrowed pass cannot hide a full failure.
        parity = self.parity_after(spec, entry)
        full = self.full_parity(spec, after=entry)
        candidates = [parity] if parity is not None else []
        if full is not None and (parity is None or full.id != parity.id):
            candidates.append(full)
        if candidates and self.gate is None:
            raise ValueError("gate.yaml unusable: the parity check after entry cannot be judged")
        gate_parity = _NO_PARITY if self.gate is None else self.gate.parity
        suspension = [r.suspension for r in self.sets]
        first = candidates[0] if candidates else None
        checks = suspension_checks(dry_run_r, reference_r, first, suspension, gate_parity)
        for extra in candidates[1:]:
            seen = {(c.rule, c.reason) for c in checks}
            checks += [
                c
                for c in suspension_checks(dry_run_r, reference_r, extra, suspension, gate_parity)
                if c.rule in ("suspend.parity", "suspend.data") and (c.rule, c.reason) not in seen
            ]
        checks.sort(key=lambda c: _ORDER.get(c.rule, len(_ORDER)))
        n = len(dry_run_r)
        mean = _finite(sum(dry_run_r) / n) if n else None
        evidence: dict[str, Any] = {
            "entry_at": entry.isoformat(),
            "n": n,
            "mean_r": mean,
            "cusum_r": None,
            "threshold_r": None,
            "sigma_ref": None,
            "reference_id": None if ref is None else str(ref.id),
            "reference_trades": 0 if reference_r is None else len(reference_r),
            "parity_check_id": None if first is None else str(first.id),
            "full_parity_check_id": None if full is None else str(full.id),
            "checks": [{"rule": c.rule, "reason": c.reason, "metrics": c.metrics} for c in checks],
        }
        evidence |= self.shortfall(checks, dry_run_r, reference_r)
        return checks, evidence

    def shortfall(
        self, checks: list[Check], dry_run_r: list[float], reference_r: list[float] | None
    ) -> dict[str, float | None]:
        """The highest shortfall tally since ``min_dry_run_trades`` (D-82; with fewer trades,
        the tally so far), its threshold and the reference SD: those of the expectancy check
        if it fired, otherwise of the first rule set; None where they cannot be
        computed (no usable reference, or non-finite trades)."""
        keys = ("cusum_r", "threshold_r", "sigma_ref")
        for c in checks:
            if c.rule == "suspend.expectancy":
                return {key: float(c.metrics[key]) for key in keys}
        rules = [r.suspension for r in self.sets]
        if reference_r is None or reference_problem(reference_r, rules) is not None:
            return dict.fromkeys(keys)
        rule, sigma = rules[0], reference_sigma(reference_r)
        bar = float(rule.bar_r)
        tally = (  # before min_dry_run_trades nothing is judged: the tally so far
            cusum_shortfall(dry_run_r, bar)
            if len(dry_run_r) < rule.min_dry_run_trades
            else max_shortfall(dry_run_r, bar, rule.min_dry_run_trades)
        )
        return {
            "cusum_r": _finite(tally),
            "threshold_r": _finite(shortfall_threshold(rule, sigma)),
            "sigma_ref": _finite(sigma),
        }

    def suspend_live(self, d: StrategyDefinition, spec: str) -> StrategyDefinition:
        """Step 2: returns the current row afterwards (SUSPENDED if a rule fired)."""
        if not self.sets:
            why = self.state.error or gr.UNUSABLE_SNAPSHOT
            check = Check(True, "suspend.rules_unusable", f"governance rules unusable: {why}")
            evidence: dict[str, Any] = {"checks": [{"rule": check.rule, "reason": check.reason}]}
        else:
            try:
                checks, evidence = self.evaluate_live(d, spec)
            except Exception as exc:  # cannot be evaluated: suspend (fail closed)
                checks = [Check(True, "suspend.error", _error(exc))]
                evidence = {"error": _error(exc)}
            if not checks:
                n, mean = evidence["n"], evidence["mean_r"]
                shown = "n/a" if mean is None else f"{mean:.4f} R"
                self.notes.append(f"{d.strategy_key}: PAPER, {n} dry-run trades, mean {shown}")
                return d
            check = checks[0]
        return self.reduce(d, StrategyStatus.SUSPENDED, check, evidence) or d

    # -- step 3: retirement --------------------------------------------------------------------

    def suspension_of(self, d: StrategyDefinition) -> StrategyTransition | None:
        """The transition that made the current SUSPENDED row."""
        for t in self.ledger.recorded_since(
            StrategyTransition, _EPOCH, strategy_key=d.strategy_key
        ):
            if t.definition_id == d.id and t.to_status is StrategyStatus.SUSPENDED:
                return t
        return None

    def retire_suspended(self, d: StrategyDefinition, spec: str) -> StrategyDefinition:
        if not self.sets:
            self.notes.append(f"{d.strategy_key}: SUSPENDED; no usable rules to retire it by")
            return d
        try:
            into = [
                t
                for t in self.ledger.recorded_since(StrategyTransition, _EPOCH, spec_hash=spec)
                if t.to_status is StrategyStatus.SUSPENDED
            ]
            since = into[0].recorded_at if into else d.recorded_at
            check = retirement_check(len(into), since, self.now, [r.retirement for r in self.sets])
        except Exception as exc:
            self.notes.append(f"{d.strategy_key}: retirement check failed: {_error(exc)}")
            self.trouble(d.strategy_key, f"retirement check failed: {_error(exc)}")
            return d
        if not check.fire:
            self.notes.append(f"{d.strategy_key}: SUSPENDED ({check.reason})")
            return d
        evidence = {"suspensions": len(into), "suspended_since": since.isoformat()}
        return self.reduce(d, StrategyStatus.RETIRED, check, evidence | check.metrics) or d

    # -- step 5: forward ----------------------------------------------------------------------

    def forward(self, d: StrategyDefinition, spec: str) -> None:
        rules = self.state.current
        if rules is None or self.gate is None or self.risk is None:  # frozen; checked by caller
            return
        status = d.status
        if status in (StrategyStatus.DRAFT, StrategyStatus.BACKTESTED):
            trial = self.ledger.latest(ResearchTrial, spec_hash=spec, selecting=True)
            check = screen_check(trial, rules.screen)
            evidence = {"trial_id": None if trial is None else str(trial.id)} | check.metrics
            self.advance(d, StrategyStatus.SCREENED, check, evidence)
        elif status is StrategyStatus.SCREENED:
            parity = self.full_parity(spec)
            check = confirm_check(parity, self.gate.parity)
            evidence = {"parity_check_id": None if parity is None else str(parity.id)}
            self.advance(d, StrategyStatus.CONFIRMED, check, evidence | check.metrics)
        elif status is StrategyStatus.CONFIRMED:
            self.promote(d, spec, self.gate, self.risk)
        elif status is StrategyStatus.SUSPENDED:
            self.reinstate(d, spec)

    def advance(
        self, d: StrategyDefinition, to: StrategyStatus, check: Check, evidence: dict[str, Any]
    ) -> None:
        if not check.fire:
            self.notes.append(f"{d.strategy_key}: stays {d.status.value} ({check.reason})")
            return
        self.change(d, to, check, evidence, _FORWARD_KIND[to])

    def promote(self, d: StrategyDefinition, spec: str, gate: GateConfig, risk: RiskConfig) -> None:
        path = find_promotion_report(self.paths.reports_dir / "validation", spec)
        if path is None:
            self.notes.append(f"{d.strategy_key}: stays CONFIRMED (no first-use report for it)")
            return
        config = self.ledger.get(ConfigVersion, d.config_version_id)
        if config is None:
            self.notes.append(f"{d.strategy_key}: stays CONFIRMED (config version missing)")
            return
        rules = self.state.current
        section = None if rules is None else rules.regime_cells
        cell_params = None if section is None else section.params()
        # the reference must be long enough for every rule set suspension runs with (D-76)
        min_reference = max((r.suspension.min_reference_trades for r in self.sets), default=None)
        try:
            report, digest = read_report(path)
            reasons = check_promotion(
                report,
                d,
                config.config_hash,
                gate,
                self.ledger,
                risk.max_drawdown,
                risk.risk_per_trade,
                allowlist=self.allowlist(),
                cell_params=cell_params,
                min_reference_trades=min_reference,
            )
            if reasons:
                self.notes.append(f"{d.strategy_key}: stays CONFIRMED: {'; '.join(reasons)}")
                return
            evidence, payload = promotion_record(
                self.ledger,
                d,
                spec,
                report,
                digest,
                path.name,
                gate,
                allowlist=self.allowlist(),
                cell_params=cell_params,
                min_reference_trades=min_reference,
            )
        except PromotionRefused as exc:
            self.notes.append(f"{d.strategy_key}: stays CONFIRMED: {exc}")
            return
        check = Check(True, "promote.gate", f"evidence gate passed on {path.name}")
        if self.change(d, StrategyStatus.PAPER, check, evidence, PROMOTED, payload) is not None:
            self.alerts.append(
                Alert(
                    "info",
                    f"governance.{d.strategy_key}",
                    f"{d.strategy_key} {d.version} promoted to PAPER (promote.gate) on "
                    f"{path.name}.",
                )
            )

    def reinstate(self, d: StrategyDefinition, spec: str) -> None:
        suspension = self.suspension_of(d)
        if suspension is None:
            self.notes.append(f"{d.strategy_key}: stays SUSPENDED (no suspension on record)")
            return
        if owner.owner_forced(self.ledger, d):
            self.notes.append(f"{d.strategy_key}: stays SUSPENDED (suspended by the owner)")
            return
        ref = self.reference(spec)
        reference_r = [] if ref is None else [t.r for t in ref.trade_rs()]
        # another engine or pair set counts as missing here (suspension still uses it)
        mismatch = None if ref is None else reference_mismatch(ref, self.allowlist())
        if mismatch or not reference_r or not all(math.isfinite(r) for r in reference_r):
            why = "" if mismatch is None else f": the newest was {mismatch}"
            self.notes.append(
                f"{d.strategy_key}: stays SUSPENDED (no usable one-slot reference{why})"
            )
            return
        since = suspension.recorded_at
        forward = next(
            (
                e
                for e in self.ledger.recorded_since(
                    GovernanceEvidence, _EPOCH, kind="forward_test", spec_hash=spec
                )
                if e.data_from == since
            ),
            None,
        )
        if forward is None:
            self.notes.append(f"{d.strategy_key}: stays SUSPENDED (no forward test since {since})")
            return
        if self.gate is None:  # checked by forward(); never reinstate without it
            return
        stale = forward_mismatch(forward, self.gate.in_sample)
        if stale is not None:
            self.notes.append(f"{d.strategy_key}: stays SUSPENDED (forward test unusable: {stale})")
            return
        if not self.sets or len(self.sets) > 2:
            self.notes.append(f"{d.strategy_key}: stays SUSPENDED (no usable rule sets)")
            return
        check = reinstatement_check(
            forward.trade_rs(),
            self.sets[0].reinstatement,
            self.sets[1].reinstatement if len(self.sets) > 1 else None,
        )
        # read again: the owner may have forced the suspension while the test ran (the write
        # checks it once more inside its transaction)
        forced = owner.owner_forced(self.ledger, d)
        if forced:
            self.notes.append(f"{d.strategy_key}: stays SUSPENDED (suspended by the owner)")
            return
        if not may_reinstate(check, owner_forced=forced):
            self.notes.append(f"{d.strategy_key}: stays SUSPENDED ({check.reason})")
            return
        evidence = {
            "forward_test_id": str(forward.id),
            "suspension_transition_id": str(suspension.id),
            "suspended_at": since.isoformat(),
        } | check.metrics
        if self.change(d, StrategyStatus.PAPER, check, evidence, REINSTATED_KIND) is not None:
            self.alerts.append(
                Alert(
                    "info",
                    f"governance.{d.strategy_key}",
                    f"{d.strategy_key} {d.version} reinstated to PAPER (reinstate.forward): "
                    f"{check.reason}.",
                )
            )

    # -- one strategy ---------------------------------------------------------------------------

    def strategy(self, key: str) -> None:
        d = self.ledger.latest(StrategyDefinition, strategy_key=key)
        if d is None:
            self.notes.append(f"{key}: no ledger row")
            return
        try:
            spec = identity(self.ledger, d)
        except TransitionRefused as exc:
            self.notes.append(f"{key}: {exc}")
            self.trouble(key, f"{key}: {exc}")
            return
        start = d
        if d.status in LIVE_STATUSES:
            d = self.suspend_live(d, spec)
        if d.status is StrategyStatus.SUSPENDED:
            d = self.retire_suspended(d, spec)
        if d is not start or self.frozen or key in self.blocked:
            # at most one change per strategy and run; nothing forward while frozen or after a
            # risk-reducing step failed or was refused
            return
        if key not in self.registry:
            self.notes.append(f"{key}: not in the registry (risk-reducing steps only)")
            return
        try:
            self.forward(d, spec)
        except Exception as exc:  # anything doubtful: no promotion
            self.notes.append(f"{key}: forward step failed: {_error(exc)}")


def _load[T](loader: Callable[[Path], T], path: Path, label: str) -> tuple[T | None, str | None]:
    try:
        return loader(path), None
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return None, f"{label} unusable: {_error(exc)}"


@dataclass(frozen=True)
class Freeze:
    """The rule state and why promotion is frozen now (empty: open)."""

    state: gr.RuleState
    gate: GateConfig | None
    risk: RiskConfig | None
    frozen: list[str]
    kill_switch: bool


def current_freeze(ledger: Ledger, paths: GovernancePaths) -> Freeze:
    """Read only. An unreadable ledger raises; unusable gate or risk files freeze."""
    intelligence = paths.config_dir / "intelligence"
    state = gr.rule_state(intelligence / "governance.yaml", ledger)
    gate, gate_error = _load(load_gate, intelligence / "gate.yaml", "gate.yaml")
    risk, risk_error = _load(
        load_risk_config, paths.config_dir / "risk" / "provisional.yaml", "risk config"
    )
    kill_switch = controls.emergency_stop_active(ledger)
    frozen = [e for e in (gate_error, risk_error) if e is not None]
    frozen += gr.freeze_reasons(
        state,
        gate if risk is not None else None,
        risk.max_drawdown if risk is not None else Decimal(0),
        risk.risk_per_trade if risk is not None else Decimal(0),
        kill_switch,
    )
    return Freeze(state, gate, risk, frozen, kill_switch)


def governance_view(
    ledger: Ledger, keys: Sequence[str], paths: GovernancePaths
) -> tuple[list[LibraryRow], dict[str, Any]]:
    """The strategy library and governance header for the daily report. The header raises
    on an unreadable ledger; the library is fail-soft."""
    freeze = current_freeze(ledger, paths)
    header = governance_header(freeze.state, freeze.frozen, freeze.kill_switch)
    return library_rows(ledger, keys, paths), header


def library_rows(ledger: Ledger, keys: Sequence[str], paths: GovernancePaths) -> list[LibraryRow]:
    try:
        allowlist = load_allowlist(paths.config_dir / "freqtrade" / "pairs.json")
    except (OSError, ValueError):
        allowlist = None
    gate, _ = _load(load_gate, paths.config_dir / "intelligence" / "gate.yaml", "gate.yaml")
    rules, _ = _load(
        gr.load_rules, paths.config_dir / "intelligence" / "governance.yaml", "governance.yaml"
    )
    return library_view(
        ledger,
        keys,
        paths.reports_dir / "validation",
        allowlist=allowlist,
        parity_gate=None if gate is None else gate.parity,
        model_rule=None if rules is None else rules.models,
    )


def _read_registry(registry: Callable[[], Sequence[str]]) -> tuple[list[str], str | None]:
    try:
        return list(dict.fromkeys(registry())), None
    except Exception as exc:  # the ledger keys are still evaluated
        return [], _error(exc)


def _with_held(ledger: Ledger, listed: Sequence[str]) -> list[str]:
    newest: dict[str, StrategyStatus] = {}
    for row in ledger.recorded_since(StrategyDefinition, _EPOCH):  # newest first
        newest.setdefault(row.strategy_key, row.status)
    held = {k for k, status in newest.items() if status in LIVE_STATUSES or status in _HELD}
    return [*listed, *sorted(held - set(listed))]


def strategy_keys(
    ledger: Ledger, registry: Callable[[], Sequence[str]]
) -> tuple[list[str], str | None]:
    """The registry keys, then every other key whose newest ledger row is live or SUSPENDED
    (sorted), so a live strategy is always evaluated. If the registry cannot be read, the
    ledger keys alone and why. An unreadable ledger raises."""
    listed, error = _read_registry(registry)
    return _with_held(ledger, listed), error


def run_once(
    ledger: Ledger,
    keys: Sequence[str] | Callable[[], Sequence[str]],
    paths: GovernancePaths,
    now: datetime,
) -> GovernanceRun:
    """One governance pass. ``keys`` are the registry keys (or a callable that reads them);
    every live or SUSPENDED ledger strategy is evaluated too (``strategy_keys``), but only
    registry keys may take a forward step. An unreadable ledger raises (nothing can be judged
    or written); unusable gate or risk files only freeze promotion."""
    listed, registry_error = _read_registry(keys if callable(keys) else (lambda: keys))
    names = _with_held(ledger, listed)
    freeze = current_freeze(ledger, paths)
    state, gate, risk, frozen = freeze.state, freeze.gate, freeze.risk, freeze.frozen
    sets = risk_rule_sets(state)
    run = _Run(ledger, paths, now, state, sets, gate, risk, frozen, gr.stamp(state, gate))
    if registry_error is None:
        run.registry = frozenset(listed)
        run.conditions[REGISTRY_CONDITION] = CheckState("ok", "ok")
    else:
        run.failed = True
        run.conditions[REGISTRY_CONDITION] = CheckState(
            "critical",
            f"strategy registry unreadable ({registry_error}): only live and SUSPENDED "
            "strategies are evaluated, and nothing moves forward.",
        )
    if not sets:
        run.conditions[RULES_CONDITION] = CheckState(
            "critical",
            f"Governance rules unusable ({state.error or gr.UNUSABLE_SNAPSHOT}): promotion is "
            "frozen and every PAPER strategy is suspended until the rules are fixed and signed.",
        )
    elif state.current is None:
        run.conditions[RULES_CONDITION] = CheckState(
            "critical",
            f"governance.yaml unusable ({state.error}): promotion is frozen; suspension and "
            "retirement run with the last signed rules.",
        )
    else:
        run.conditions[RULES_CONDITION] = CheckState("ok", "ok")
    for key in names:
        run.strategy(key)
        run.conditions.setdefault(f"governance.check.{key}", CheckState("ok", "ok"))
    models: list[ModelTransition] = []
    try:  # after the strategies: a model follows its strategy's status of this run
        rule = None if state.current is None else state.current.models
        moved = run_models(ledger, paths.models_dir, rule, run.stamp, frozen, now)
        models = moved.transitions
        run.notes += moved.notes
        run.alerts += [Alert(a.level, a.key, a.message) for a in moved.alerts]
        run.failed |= moved.failed
        run.conditions |= {
            key: CheckState("ok", "ok") if detail is None else CheckState("critical", detail)
            for key, detail in moved.conditions.items()
        }
    except Exception as exc:  # the strategy steps above stand; tell the owner
        run.failed = True
        run.notes.append(f"model steps failed: {_error(exc)}")
    return GovernanceRun(
        run.transitions, frozen, run.notes, run.alerts, run.failed, run.conditions, models
    )


def governance_job(
    ledger: Ledger,
    keys: Callable[[], Sequence[str]],
    paths: GovernancePaths,
    observe: Callable[[str, CheckState, datetime], None] | None = None,
) -> Callable[[datetime], JobResult]:
    """``keys`` reads the registry keys on every run (``run_once``). ``observe`` (the ops
    ``Alerter.observe``) receives the run's persisting conditions, so each is alerted once per
    repeat window; without it they become alerts of this run."""

    def job(now: datetime) -> JobResult:
        result = run_once(ledger, keys, paths, now)
        head = (
            f"promotion frozen: {'; '.join(result.frozen)}" if result.frozen else "promotion open"
        )
        moved = [
            f"model {t.name} {t.version} {t.from_status.value} -> {t.to_status.value} ({t.rule})"
            for t in result.model_transitions
        ]
        done = [*moved, *result.notes]
        summary = "; ".join([head, *(done or ([] if result.frozen else ["nothing to do"]))])
        alerts = list(result.alerts)
        if observe is None:
            alerts += condition_alerts(result)
        else:
            for key, state in result.conditions.items():
                observe(key, state, now)
        return JobResult(not result.failed, summary, alerts)

    return job
