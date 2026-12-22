"""The strategy library: what is known about every strategy, for the daily report and
``governance library``. It only reads (the ledger and the ``validate`` report files) and
never raises: an item that cannot be read is None (or empty) with a note.

``latest_trial``, ``parity``, ``gate_verdict``, ``reference_trades`` and the dry-run numbers
belong to the current spec hash. ``suspensions`` counts that spec's suspensions, as the
retirement rule does. ``by_market_state`` is by strategy key. Only selecting trials are
shown: a perturbed or cost-stress run is not the strategy's result. The dry-run numbers
are every closed dry-run trade of the spec, over all its periods in PAPER; the suspension
rule judges only those since the newest entry. A note is one line; a database error is
named by its type only (its text can hold the query and connection details)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.governance import GovernanceEvidence, StrategyTransition
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.domain.research import ResearchTrial
from trading_system.evidence.gate import ParityGate
from trading_system.evidence.inputs import SCHEMA, latest_full_parity, report_spec_hash
from trading_system.evidence.trials import family_of, selecting_trials
from trading_system.governance import owner
from trading_system.governance.decisions import confirm_check
from trading_system.governance.rules import RuleState
from trading_system.governance.states import identity
from trading_system.intelligence.evaluation.ledger_view import trade_outcomes
from trading_system.intelligence.evaluation.trades import TradeOutcome
from trading_system.persistence.ledger import Ledger

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_NOTE_MAX = 200


@dataclass(frozen=True)
class LibraryRow:
    """One strategy. ``since`` is when the current row was recorded."""

    key: str
    version: str | None = None
    status: str | None = None
    spec_hash: str | None = None
    since: datetime | None = None
    last_rule: str | None = None
    suspensions: int | None = None
    owner_forced: bool | None = None
    family: str | None = None
    family_selecting_trials: int | None = None
    latest_trial: dict[str, Any] | None = None
    parity: dict[str, Any] | None = None
    gate_verdict: str | None = None
    reference_trades: int | None = None
    by_market_state: dict[str, dict[str, Any]] = field(default_factory=dict)
    dry_run_trades: int | None = None
    dry_run_mean_r: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self) | {"since": None if self.since is None else self.since.isoformat()}


def governance_header(
    state: RuleState, frozen: Sequence[str], kill_switch_on: bool
) -> dict[str, Any]:
    return {
        "signed": state.signed,
        "frozen": list(frozen),
        "kill_switch": kill_switch_on,
        "rules_sha256": None if state.current is None else state.current.rules_sha256(),
    }


def _note(text: str) -> str:
    """One line, at most ``_NOTE_MAX`` characters."""
    return " ".join(text.split())[:_NOTE_MAX]


def _failure(exc: BaseException) -> str:
    if isinstance(exc, SQLAlchemyError):
        return type(exc).__name__
    return f"{type(exc).__name__}: {exc}"


def _attempt[T](notes: list[str], label: str, read: Callable[[], T]) -> T | None:
    try:
        return read()
    except Exception as exc:  # fail soft: a view, it decides nothing
        notes.append(_note(f"{label} unreadable: {_failure(exc)}"))
        return None


def _trial_metrics(trial: ResearchTrial) -> dict[str, Any]:
    if trial.engine != "screener":
        return trial.metrics
    alone = trial.metrics["standalone"]
    if not isinstance(alone, dict):
        raise ValueError("malformed metric: standalone")
    return alone


def _latest_trial(ledger: Ledger, spec: str) -> dict[str, Any] | None:
    trial = ledger.latest(ResearchTrial, spec_hash=spec, selecting=True)
    if trial is None:
        return None
    metrics = _trial_metrics(trial)
    return {
        "engine": trial.engine,
        "trades": metrics.get("trades"),
        "expectancy_r": metrics.get("expectancy_r"),
        "lower_bound_r": metrics.get("lower_bound_r"),
        "data_from": f"{trial.data_from:%Y-%m-%d}",
        "data_to": f"{trial.data_to:%Y-%m-%d}",
    }


def _by_market_state(ledger: Ledger, key: str) -> dict[str, dict[str, Any]]:
    trial = ledger.latest(ResearchTrial, strategy_key=key, engine="screener", selecting=True)
    if trial is None:
        return {}
    by = _trial_metrics(trial).get("by_regime", {})
    return {str(state): dict(result) for state, result in by.items()}


def _parity(
    ledger: Ledger,
    spec: str,
    allowlist: Sequence[str] | None,
    gate: ParityGate | None,
    notes: list[str],
) -> dict[str, Any] | None:
    """The newest full-allowlist check; ``passed`` is recomputed from its counts."""
    if allowlist is None or gate is None:
        notes.append("parity not judged: pair allowlist or gate.yaml unusable")
        return None
    check = latest_full_parity(ledger, spec, allowlist)
    if check is None:
        return None
    verdict = confirm_check(check, gate)
    if not verdict.metrics:
        notes.append(_note(f"parity: {verdict.reason}"))
    return {
        "passed": verdict.fire,
        "match_share": verdict.metrics.get("match_share"),
        "expectancy_diff_r": verdict.metrics.get("expectancy_diff_r"),
        "at": check.recorded_at.isoformat(),
    }


def _gate_verdict(directory: Path, key: str, spec: str, notes: list[str]) -> str | None:
    """``gate_v2.verdict`` of the newest (by name) schema-2 report of ``spec``. An
    unreadable report of this strategy that is newer leaves the verdict unknown. Only names
    ``<key>-<version>-<YYYYmmddTHHMMSS>.json`` (as ``validate`` writes them) are this
    strategy's: ``<key>-*`` would also match a longer key."""
    name = re.compile(rf"{re.escape(key)}-\d+\.\d+\.\d+-\d{{8}}T\d{{6}}\.json")
    mine = [p for p in directory.glob(f"{key}-*.json") if name.fullmatch(p.name)]
    for path in sorted(mine, key=lambda p: p.name, reverse=True):
        try:
            data = json.loads(path.read_bytes())
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
            if data.get("schema") != SCHEMA or report_spec_hash(data) != spec:
                continue
            return str(data["gate_v2"]["verdict"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            notes.append(_note(f"report {path.name} unreadable: {type(exc).__name__}"))
            return None
    return None


def _reference_trades(ledger: Ledger, spec: str) -> int | None:
    ref = ledger.latest(GovernanceEvidence, kind="one_slot_reference", spec_hash=spec)
    return None if ref is None else len(ref.trade_rs())


def _row(
    ledger: Ledger,
    key: str,
    d: StrategyDefinition,
    validation_dir: Path,
    allowlist: Sequence[str] | None,
    gate: ParityGate | None,
    outcomes: list[TradeOutcome] | None,
    trials: list[ResearchTrial] | None,
    notes: list[str],
) -> LibraryRow:
    def transitions() -> list[StrategyTransition]:  # newest first
        return ledger.recorded_since(StrategyTransition, _EPOCH, strategy_key=key)

    history = _attempt(notes, "transitions", transitions)
    spec = _attempt(notes, "spec hash", lambda: identity(ledger, d))
    family = _attempt(notes, "family", lambda: family_of(key))
    count = None
    if family is not None and trials is not None:
        # earlier trials are filed under the key itself (as the gate counts them)
        names = {key, family}
        count = sum(t.family in names for t in trials)
    suspensions = dry = mean = trial = parity = verdict = reference = None
    if spec is not None:
        if history is not None:
            suspensions = sum(
                t.spec_hash == spec and t.to_status is StrategyStatus.SUSPENDED for t in history
            )
        trial = _attempt(notes, "latest trial", lambda: _latest_trial(ledger, spec))
        parity = _attempt(notes, "parity", lambda: _parity(ledger, spec, allowlist, gate, notes))
        verdict = _attempt(
            notes,
            "validation reports",
            lambda: _gate_verdict(validation_dir, key, spec, notes),
        )
        reference = _attempt(notes, "reference", lambda: _reference_trades(ledger, spec))

        def mine() -> list[float]:
            if outcomes is None:
                raise ValueError("closed trades unreadable")
            rows = ledger.recorded_since(StrategyDefinition, _EPOCH, strategy_key=key)
            same = {r.id for r in rows if identity(ledger, r) == spec}
            return [o.r_multiple for o in outcomes if o.definition_id in same]

        rs = _attempt(notes, "dry-run trades", mine)
        if rs is not None:
            dry, mean = len(rs), sum(rs) / len(rs) if rs else None
    return LibraryRow(
        key=key,
        version=d.version,
        status=d.status.value,
        spec_hash=spec,
        since=d.recorded_at,
        last_rule=history[0].rule if history else None,
        suspensions=suspensions,
        owner_forced=_attempt(notes, "owner force", lambda: owner.owner_forced(ledger, d)),
        family=family,
        family_selecting_trials=count,
        latest_trial=trial,
        parity=parity,
        gate_verdict=verdict,
        reference_trades=reference,
        by_market_state=_attempt(notes, "market states", lambda: _by_market_state(ledger, key))
        or {},
        dry_run_trades=dry,
        dry_run_mean_r=mean,
        notes=notes,
    )


def library_view(
    ledger: Ledger,
    keys: Sequence[str],
    validation_dir: Path,
    *,
    allowlist: Sequence[str] | None,
    parity_gate: ParityGate | None,
) -> list[LibraryRow]:
    """One row per key with a ledger row (or that cannot be read). ``allowlist`` (the full
    pair allowlist) and ``parity_gate`` are None when unusable: parity is then not judged."""
    shared: list[str] = []
    outcomes = _attempt(shared, "closed trades", lambda: trade_outcomes(ledger))
    trials = _attempt(shared, "family trials", lambda: selecting_trials(ledger))  # read once
    out: list[LibraryRow] = []
    for key in keys:
        notes = list(shared)
        try:
            d = ledger.latest(StrategyDefinition, strategy_key=key)
            if d is None:
                continue
            row = _row(
                ledger, key, d, validation_dir, allowlist, parity_gate, outcomes, trials, notes
            )
        except Exception as exc:  # fail soft
            notes.append(_note(f"strategy unreadable: {_failure(exc)}"))
            row = LibraryRow(key=key, notes=notes)
        out.append(row)
    return out
