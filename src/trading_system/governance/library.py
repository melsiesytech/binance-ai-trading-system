"""The strategy library: what is known about every strategy, for the daily report and
``governance library``. It only reads (the ledger and the ``validate`` report files) and
never raises: an item that cannot be read is None (or empty) with a note.

``latest_trial``, ``parity``, ``gate_verdict``, ``reference_trades`` and the dry-run numbers
belong to the current spec hash. ``suspensions`` counts that spec's suspensions, as the
retirement rule does. ``by_market_state`` is by strategy key. Only selecting trials are
shown: a perturbed or cost-stress run is not the strategy's result. The dry-run numbers
are every closed dry-run trade of the spec, over all its periods in PAPER; the suspension
rule judges only those since the newest entry. ``cells`` are the regime cells stored with
the current spec's newest promotion. ``model`` is the current spec's ACTIVE trade filter,
or else its furthest-progressed one that is not RETIRED. A note is one line; a database error is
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

from trading_system.domain.enums import ModelStatus, StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.governance import GovernanceEvidence, StrategyTransition
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.domain.models import RUNGS, ModelArtefact
from trading_system.domain.research import ResearchTrial
from trading_system.evidence.gate import ParityGate
from trading_system.evidence.inputs import SCHEMA, latest_full_parity, report_spec_hash
from trading_system.evidence.trials import family_of, selecting_trials
from trading_system.governance import owner
from trading_system.governance.adoption import ladder_decision
from trading_system.governance.decisions import confirm_check
from trading_system.governance.models import adoption_for
from trading_system.governance.rules import ModelRule, RuleState
from trading_system.governance.states import identity
from trading_system.intelligence.evaluation.ledger_view import trade_outcomes
from trading_system.intelligence.evaluation.trades import TradeOutcome
from trading_system.models.registry import model_status
from trading_system.persistence.ledger import Ledger
from trading_system.strategies.promotion import PROMOTED

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_NOTE_MAX = 200
# how far a model is in its life: the tie-break between the rungs of one ladder
_PROGRESS = (ModelStatus.RESEARCH, ModelStatus.CANDIDATE, ModelStatus.VALIDATED, ModelStatus.ACTIVE)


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
    cells: list[dict[str, Any]] | None = None
    model: dict[str, Any] | None = None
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


def _cells(ledger: Ledger, key: str, spec: str) -> list[dict[str, Any]] | None:
    """The cells of the newest promotion of any row of ``spec``, or None without one (or
    when it was recorded without cells). Malformed cells raise."""
    rows = ledger.recorded_since(StrategyDefinition, _EPOCH, strategy_key=key)
    same = {str(r.id) for r in rows if identity(ledger, r) == spec}
    events = ledger.recorded_since(SystemEvent, _EPOCH, kind=PROMOTED)  # newest first
    event = next((e for e in events if e.payload.get("definition_id") in same), None)
    cells = None if event is None else event.payload.get("cells")
    if not cells:
        return None
    for cell in cells:
        bound = cell["lower_bound_r"]
        names = (cell["trend"], cell["volatility"], cell["group"])
        if not all(isinstance(n, str) for n in names) or not (
            bound is None or isinstance(bound, int | float)
        ):
            raise ValueError("malformed cell")
    return [dict(cell) for cell in cells]


def _raised_folds(
    ledger: Ledger, art: ModelArtefact, rule: ModelRule | None, notes: list[str]
) -> tuple[int | None, bool]:
    """How many folds the model's rung raised under ``rule``, and whether its ladder adopts
    that rung. None with a note when that cannot be judged."""

    def unknown(why: str) -> tuple[None, bool]:
        notes.append(_note(f"model {art.name} {art.version}: raised folds unknown: {why}"))
        return None, False

    if rule is None:
        return unknown("no usable models section in governance.yaml")
    try:
        adoption = adoption_for(ledger, art)
        if adoption is None:
            return unknown("no adoption record names this model")
        decision = ladder_decision(adoption.folds, rule)
    except Exception as exc:  # fail soft
        return unknown(_failure(exc))
    judged = decision.folds.get(art.rung)
    if judged is None:
        return unknown("; ".join(decision.reasons) or "the rung was not judged")
    return sum(f.raised for f in judged), decision.adopted == art.rung


def _model(
    ledger: Ledger, spec: str, rule: ModelRule | None, notes: list[str]
) -> dict[str, Any] | None:
    """The trade filter of ``spec`` to show: the ACTIVE one if there is one, else the
    furthest in its life that is not RETIRED. Between equals: the newest, then the adopted
    one, then the higher rung. Another ACTIVE filter (never expected) is named in a note."""
    records = ledger.recorded_since(ModelArtefact, _EPOCH, spec_hash=spec, use="trade_filter")
    live = [(art, model_status(ledger, art.model_version_id)) for art in records]
    live = [(art, status) for art, status in live if status is not ModelStatus.RETIRED]
    if not live:
        return None
    best = max((_PROGRESS.index(status), art.recorded_at) for art, status in live)
    judged = []
    for art, status in live:
        if (_PROGRESS.index(status), art.recorded_at) != best:
            continue
        why: list[str] = []
        raised, adopted = _raised_folds(ledger, art, rule, why)
        order = (adopted, RUNGS.index(art.rung))
        judged.append((order, art, status, raised, why))
    _, art, status, raised, why = max(judged, key=lambda j: j[0])
    notes.extend(why)
    notes.extend(
        _note(f"active filter is {other.name} {other.version}, not the model shown")
        for other, other_status in live
        if other_status is ModelStatus.ACTIVE and other.id != art.id
    )
    return {
        "name": art.name,
        "version": art.version,
        "rung": art.rung,
        "status": status.value,
        "raised_folds": raised,
    }


def _row(
    ledger: Ledger,
    key: str,
    d: StrategyDefinition,
    validation_dir: Path,
    allowlist: Sequence[str] | None,
    gate: ParityGate | None,
    model_rule: ModelRule | None,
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
    cells = model = None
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
        cells = _attempt(notes, "regime cells", lambda: _cells(ledger, key, spec))
        model = _attempt(notes, "model", lambda: _model(ledger, spec, model_rule, notes))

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
        cells=cells,
        model=model,
        notes=notes,
    )


def library_view(
    ledger: Ledger,
    keys: Sequence[str],
    validation_dir: Path,
    *,
    allowlist: Sequence[str] | None,
    parity_gate: ParityGate | None,
    model_rule: ModelRule | None,
) -> list[LibraryRow]:
    """One row per key with a ledger row (or that cannot be read). ``allowlist`` (the full
    pair allowlist) and ``parity_gate`` are None when unusable: parity is then not judged.
    ``model_rule`` (the ``models`` section of governance.yaml) is None when missing or
    unusable: a model's ``raised_folds`` is then None."""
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
                ledger,
                key,
                d,
                validation_dir,
                allowlist,
                parity_gate,
                model_rule,
                outcomes,
                trials,
                notes,
            )
        except Exception as exc:  # fail soft
            notes.append(_note(f"strategy unreadable: {_failure(exc)}"))
            row = LibraryRow(key=key, notes=notes)
        out.append(row)
    return out
