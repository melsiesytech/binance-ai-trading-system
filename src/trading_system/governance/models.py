"""The model lifecycle under the signed rule set (spec 6.6): RESEARCH -> CANDIDATE ->
VALIDATED -> ACTIVE -> RETIRED.

A model's status is its newest ``ModelTransition`` (``models.registry``). Every change is one
ledger transaction of the transition and a ``SystemEvent``, under a newest-row check per
strategy, and is stamped strictly after the strategy's newest model transition, so the
newest one is always defined.

``run_models`` is the governance job's model step. Retirement comes first and always runs,
signed or not, because it only reduces risk. A model that is not ACTIVE is superseded only
by a newer ladder that counts for its own window or has a later data end, so an extra ladder
removes nothing. The forward steps run only while promotion is
open (no freeze reasons) and the rules have a ``models`` section, one step per model and run:

- RESEARCH -> CANDIDATE (``model.adopt``): the adoption test, recomputed here from the raw
  per-fold trades, adopts this rung; the ladder is among the first ``max_ladders_per_window``
  of its window, and the window is the current one (its data ends at the in-sample end in
  force: the holdout is never read and a moved end cannot be mined);
- CANDIDATE -> VALIDATED (``model.verify``): the artefact loads, verifies and reproduces its
  sample, and reads only known model inputs;
- VALIDATED -> ACTIVE (``model.activate``): the artefact still verifies, the strategy is live
  under the same identity and no other filter is ACTIVE for it. Replacing an ACTIVE model is
  the owner's call (``owner.retire_model``).

Nothing here creates, sizes or approves a trade, and nothing imports the research package."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from trading_system.domain.enums import ModelStatus, StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.intelligence import LIVE_STATUSES, StrategyDefinition
from trading_system.domain.models import (
    MODEL_TRANSITIONS,
    RUNGS,
    ModelAdoption,
    ModelArtefact,
    ModelTransition,
)
from trading_system.domain.versions import ModelVersion
from trading_system.evidence.holdout import current_window, recorded_anchor
from trading_system.governance.adoption import ladder_decision
from trading_system.governance.decisions import Check
from trading_system.governance.rules import ModelRule
from trading_system.governance.states import RuleStamp, TransitionRefused, identity
from trading_system.models.artefact import ArtefactError, load_artefact
from trading_system.models.inputs import MODEL_FEATURES
from trading_system.models.registry import active_filter, model_status, newest_model_transition
from trading_system.persistence.ledger import Ledger, StaleState

_S = ModelStatus
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_US = timedelta(microseconds=1)
_REASON_MAX = 500  # ModelTransition.reason
_NOTE_MAX = 300
MODEL_EVENTS: dict[ModelStatus, str] = {
    _S.CANDIDATE: "model.candidate",
    _S.VALIDATED: "model.validated",
    _S.ACTIVE: "model.activated",
    _S.RETIRED: "model.retired",
}
_CANDIDATE_STATUSES = frozenset(
    {StrategyStatus.CONFIRMED, StrategyStatus.PAPER, StrategyStatus.VALIDATED}
)


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:_NOTE_MAX]


def _label(art: ModelArtefact) -> str:
    return f"{art.name} {art.version}"


# -- writing -------------------------------------------------------------------------------


def apply_model_transition(
    ledger: Ledger,
    mv: ModelVersion,
    art: ModelArtefact,
    to: ModelStatus,
    *,
    trigger: Literal["rules", "owner"],
    rule: str,
    reason: str,
    evidence: Mapping[str, Any],
    stamp: RuleStamp,
    now: datetime,
) -> ModelTransition:
    """Move ``mv`` (whose artefact record is ``art``) from its current status to ``to``.
    Refused when the order is not in ``MODEL_TRANSITIONS`` or when a model of the same
    strategy changed after this call read the newest transition. The record is stamped at
    ``now`` or 1 microsecond after the strategy's newest model transition, whichever is
    later."""
    if art.model_version_id != mv.id:
        raise ValueError(f"artefact record {art.id} belongs to another model than {mv.id}")
    newest = newest_model_transition(ledger, art.strategy_key)  # before the status: see below
    current = model_status(ledger, mv.id)
    if (current, to) not in MODEL_TRANSITIONS:
        raise TransitionRefused([f"{_label(art)}: {current.value} -> {to.value} is not allowed"])
    at = now if newest is None else max(now, newest.recorded_at + _US)
    record = ModelTransition(
        recorded_at=at,
        model_version_id=mv.id,
        strategy_key=art.strategy_key,
        spec_hash=art.spec_hash,
        name=mv.name,
        version=mv.version,
        from_status=current,
        to_status=to,
        trigger=trigger,
        rule=rule,
        reason=reason[:_REASON_MAX],
        rules_sha256=stamp.rules_sha256,
        rules_signed=stamp.rules_signed,
        evidence=dict(evidence),
    )
    event = SystemEvent(
        recorded_at=at,
        kind=MODEL_EVENTS[to],
        payload={
            "model": mv.name,
            "version": mv.version,
            "model_version_id": str(mv.id),
            "strategy": art.strategy_key,
            "spec_hash": art.spec_hash,
            "from": current.value,
            "to": to.value,
            "transition_id": str(record.id),
            "trigger": trigger,
            "rule": rule,
            "reason": record.reason,
        },
    )
    # The newest transition was read before the status: a change by anyone in between
    # makes the check below fail, so the status read cannot be stale.
    expected = None if newest is None else newest.id
    try:
        ledger.record_all(
            [record, event],
            newest_check=(ModelTransition, {"strategy_key": art.strategy_key}, expected),
        )
    except StaleState as exc:
        raise TransitionRefused(["model status changed meanwhile"]) from exc
    return record


# -- reads -----------------------------------------------------------------------------------


def adoption_for(ledger: Ledger, art: ModelArtefact) -> ModelAdoption | None:
    """The ladder that recorded ``art``'s model: the adoption naming it for its rung."""
    rows = ledger.recorded_since(
        ModelAdoption, _EPOCH, strategy_key=art.strategy_key, spec_hash=art.spec_hash, use=art.use
    )
    model_id = str(art.model_version_id)
    return next((a for a in rows if a.model_version_ids.get(art.rung) == model_id), None)


def _in_sample_end(ledger: Ledger, now: datetime) -> datetime | None:
    """The start of the holdout window in force at ``now`` (the in-sample end), or None
    without a recorded anchor. Reads only."""
    anchor = recorded_anchor(ledger)
    return None if anchor is None else current_window(anchor, now).start


def _identity_of(ledger: Ledger, strategy: StrategyDefinition | None) -> str | None:
    return None if strategy is None else identity(ledger, strategy)


def _order(adoption: ModelAdoption) -> tuple[datetime, str]:
    """The order in which ladders count: by ``recorded_at``, then id."""
    return adoption.recorded_at, str(adoption.id)


def _window_rank(ledger: Ledger, adoption: ModelAdoption) -> tuple[int, int]:
    """The place (from 1) of ``adoption`` among the ladders of its ``(spec_hash, use,
    data_to)`` window, and how many there are."""
    window = ledger.recorded_since(
        ModelAdoption,
        _EPOCH,
        spec_hash=adoption.spec_hash,
        use=adoption.use,
        data_to=adoption.data_to,
    )
    return 1 + sum(_order(a) < _order(adoption) for a in window), len(window)


def _superseding(
    ledger: Ledger, art: ModelArtefact, rule: ModelRule | None
) -> ModelAdoption | None:
    """The oldest ladder that replaces ``art``'s model: one of the same spec and use, newer
    than the model's own, that either counts for its window (rank within
    ``max_ladders_per_window``; unknown without ``rule``) or has a later data end. An extra
    ladder that may not adopt never removes a model of its own window."""
    own = adoption_for(ledger, art)
    since = (art.recorded_at, "") if own is None else _order(own)
    data_to = art.data_to if own is None else own.data_to
    rows = ledger.recorded_since(ModelAdoption, _EPOCH, spec_hash=art.spec_hash, use=art.use)
    for other in sorted(rows, key=_order):
        if _order(other) <= since or (own is not None and other.id == own.id):
            continue
        if other.data_to > data_to or (
            rule is not None and _window_rank(ledger, other)[0] <= rule.max_ladders_per_window
        ):
            return other
    return None


def _rung_result(adoption: ModelAdoption, rung: str, rule: ModelRule) -> tuple[str, int, str]:
    """The adopted rung, how many folds ``rung`` raised, and why."""
    decision = ladder_decision(adoption.folds, rule)
    raised = sum(f.raised for f in decision.folds.get(rung, []))
    return decision.adopted, raised, "; ".join(decision.reasons)


# -- checks ----------------------------------------------------------------------------------


def candidate_check(
    ledger: Ledger,
    art: ModelArtefact,
    rule: ModelRule,
    strategy: StrategyDefinition | None,
    now: datetime,
) -> Check:
    """RESEARCH -> CANDIDATE (``model.adopt``); see the module doc."""
    name = "model.adopt"
    adoption = adoption_for(ledger, art)
    if adoption is None:
        return Check(False, name, "no adoption record names this model")
    metrics: dict[str, Any] = {
        "adoption_id": str(adoption.id),
        "ladder_id": str(adoption.ladder_id),
    }
    version = ledger.get(ModelVersion, art.model_version_id)
    if version is None or version.metrics.get("trained") is not True:
        return Check(False, name, "the rung was not trained in any fold", metrics)
    if (adoption.data_from, adoption.data_to) != (art.data_from, art.data_to):
        return Check(False, name, "the artefact's data range is not its ladder's", metrics)
    if len(adoption.folds) != rule.folds:
        why = f"the ladder has {len(adoption.folds)} folds, the rules require {rule.folds}"
        return Check(False, name, why, metrics)
    embargo = min(adoption.embargo_hours, art.embargo_hours)
    if embargo < rule.embargo_hours:
        why = f"embargo {embargo} h is below the rules' {rule.embargo_hours} h"
        return Check(False, name, why, metrics)
    limit = _in_sample_end(ledger, now)
    if limit is None:
        why = "no holdout anchor recorded: the in-sample end is unknown"
        return Check(False, name, why, metrics)
    if adoption.data_to != limit:
        why = (
            f"the ladder's data end {adoption.data_to.isoformat()} is not the in-sample end "
            f"in force ({limit.isoformat()})"
        )
        return Check(False, name, why, metrics)
    rank, ladders = _window_rank(ledger, adoption)
    if rank > rule.max_ladders_per_window:
        why = (
            f"only the first {rule.max_ladders_per_window} ladder(s) of a window count; this "
            f"is one of {ladders}"
        )
        return Check(False, name, why, metrics)
    if strategy is None or strategy.status not in _CANDIDATE_STATUSES:
        shown = "missing" if strategy is None else strategy.status.value
        why = f"the strategy is {shown}; CONFIRMED, PAPER or VALIDATED needed"
        return Check(False, name, why, metrics)
    if _identity_of(ledger, strategy) != art.spec_hash:
        return Check(False, name, "the strategy's identity is not the model's spec", metrics)
    adopted, raised, reasons = _rung_result(adoption, art.rung, rule)
    metrics |= {"adopted": adopted, "raised_folds": raised}
    if adopted != art.rung:
        return Check(False, name, f"the adopted rung is {adopted}: {reasons}", metrics)
    return Check(True, name, f"{art.rung} adopted: {reasons}", metrics)


def verify_check(models_dir: Path, art: ModelArtefact) -> Check:
    """The artefact loads, matches its record and reproduces its sample (``model.verify``),
    and reads only ``MODEL_FEATURES``."""
    name = "model.verify"
    unknown = sorted(set(art.features) - set(MODEL_FEATURES))
    if unknown:
        return Check(False, name, f"features not model inputs: {unknown}")
    try:
        load_artefact(models_dir, art)
    except ArtefactError as exc:
        return Check(False, name, str(exc)[:_REASON_MAX])
    return Check(True, name, f"{art.artefact_name} verified", {"sha256": art.artefact_sha256})


def activate_check(
    ledger: Ledger, art: ModelArtefact, strategy: StrategyDefinition | None
) -> Check:
    """VALIDATED -> ACTIVE (``model.activate``): the strategy is PAPER or VALIDATED under the
    model's spec, and no filter is ACTIVE for that spec."""
    name = "model.activate"
    if strategy is None or strategy.status not in LIVE_STATUSES:
        shown = "missing" if strategy is None else strategy.status.value
        return Check(False, name, f"the strategy is {shown}; PAPER or VALIDATED needed")
    if _identity_of(ledger, strategy) != art.spec_hash:
        return Check(False, name, "the strategy's identity is not the model's spec")
    try:
        active = active_filter(ledger, art.spec_hash)
    except ArtefactError as exc:
        return Check(False, name, f"the active filter is unclear: {exc}")
    if active is not None:
        other = active[0]
        return Check(False, name, f"{other.name} {other.version} is already ACTIVE for this spec")
    return Check(True, name, f"{strategy.strategy_key} is {strategy.status.value}")


def retire_check(
    ledger: Ledger,
    art: ModelArtefact,
    status: ModelStatus,
    strategy: StrategyDefinition | None,
    models_dir: Path,
    *,
    rule: ModelRule | None,
) -> Check | None:
    """The first retirement rule that fires, or None."""
    if strategy is None or strategy.status is StrategyStatus.RETIRED:
        shown = "missing" if strategy is None else "RETIRED"
        return Check(True, "model.retire.strategy", f"the strategy is {shown}")
    if identity(ledger, strategy) != art.spec_hash:
        return Check(
            True,
            "model.retire.strategy",
            f"{strategy.strategy_key} {strategy.version} is no longer the model's spec",
        )
    if status is _S.ACTIVE:
        if strategy.status not in LIVE_STATUSES:
            why = f"{strategy.strategy_key} is {strategy.status.value}, no longer live"
            return Check(True, "model.retire.suspended", why)
        verified = verify_check(models_dir, art)
        if not verified.fire:
            return Check(True, "model.retire.artefact", f"artefact unusable: {verified.reason}")
        return None
    newer = _superseding(ledger, art, rule)
    if newer is not None:
        return Check(
            True,
            "model.retire.superseded",
            f"a newer ladder ({newer.recorded_at.isoformat()}) replaces it",
            {"adoption_id": str(newer.id)},
        )
    return None


# -- the job step ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelAlert:
    """What the owner is to be told; the ops job turns it into an alert."""

    level: Literal["info", "critical"]
    key: str
    message: str


def model_condition(strategy_key: str) -> str:
    """The persisting condition of a strategy's models: critical while a retirement of its
    ACTIVE model the job wanted to write was not written, ok otherwise."""
    return f"governance.model.{strategy_key}"


@dataclass(frozen=True)
class ModelRun:
    transitions: list[ModelTransition]
    alerts: list[ModelAlert]
    notes: list[str]
    failed: bool = False
    """A retirement of an ACTIVE model the run wanted to write was not written."""
    conditions: dict[str, str | None] = field(default_factory=dict)
    """Per ``model_condition`` key: why it is critical, or None for ok. The ops ``Alerter``
    de-duplicates these (``observe``), so a retirement that keeps failing is not a new
    critical alert every run."""


@dataclass
class _Models:
    ledger: Ledger
    models_dir: Path
    rule: ModelRule | None
    stamp: RuleStamp
    frozen: Sequence[str]
    now: datetime
    transitions: list[ModelTransition] = field(default_factory=list)
    alerts: list[ModelAlert] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    failed: bool = False
    held: int = 0
    """Models with no forward step because promotion is frozen."""
    conditions: dict[str, str | None] = field(default_factory=dict)

    def trouble(self, art: ModelArtefact, text: str) -> None:
        """A persisting critical condition for ``art``'s strategy (see ``ModelRun``)."""
        self.failed = True
        key = model_condition(art.strategy_key)
        before = self.conditions.get(key)
        self.conditions[key] = (text if before is None else f"{before}; {text}")[:1000]

    def change(
        self, mv: ModelVersion, art: ModelArtefact, to: ModelStatus, check: Check
    ) -> ModelTransition | None:
        try:
            done = apply_model_transition(
                self.ledger,
                mv,
                art,
                to,
                trigger="rules",
                rule=check.rule,
                reason=check.reason or check.rule,
                evidence=check.metrics,
                stamp=self.stamp,
                now=self.now,
            )
        except TransitionRefused as exc:
            self.notes.append(f"{_label(art)}: {to.value} refused: {exc}"[:_NOTE_MAX])
            return None
        self.transitions.append(done)
        return done

    def retire(
        self, mv: ModelVersion, art: ModelArtefact, status: ModelStatus, check: Check
    ) -> None:
        try:
            done = self.change(mv, art, _S.RETIRED, check)
        except Exception as exc:  # the ledger refused the write: tell the owner, try next run
            done = None
            self.notes.append(f"{_label(art)}: RETIRED not written: {_error(exc)}")
        if status is not _S.ACTIVE:
            return
        if done is None:  # persisting: alerted again only after the repeat window
            self.trouble(
                art,
                f"ACTIVE model {_label(art)} should be RETIRED ({check.rule}) but the change "
                "was not written; the job retries every run and no entry passes a failing "
                "ACTIVE model meanwhile (D-95).",
            )
            return
        text = (
            f"model {_label(art)} of {art.strategy_key} RETIRED ({check.rule}): "
            f"{check.reason}. The strategy trades on its rules alone."
        )
        self.alerts.append(ModelAlert("critical", model_condition(art.strategy_key), text))

    def forward(
        self,
        mv: ModelVersion,
        art: ModelArtefact,
        status: ModelStatus,
        strategy: StrategyDefinition | None,
        rule: ModelRule,
    ) -> None:
        if status is _S.RESEARCH:
            check, to = candidate_check(self.ledger, art, rule, strategy, self.now), _S.CANDIDATE
        elif status is _S.CANDIDATE:
            check, to = verify_check(self.models_dir, art), _S.VALIDATED
        elif status is _S.VALIDATED:
            check, to = verify_check(self.models_dir, art), _S.ACTIVE
            if check.fire:
                check = activate_check(self.ledger, art, strategy)
        else:
            return
        if not check.fire:
            self.notes.append(f"{_label(art)}: stays {status.value} ({check.reason})"[:_NOTE_MAX])
            return
        if self.change(mv, art, to, check) is not None and to is _S.ACTIVE:
            self.alerts.append(
                ModelAlert(
                    "info",
                    f"governance.model.{art.strategy_key}",
                    f"model {_label(art)} ACTIVE as the trade filter of {art.strategy_key} "
                    "(model.activate): it can only remove candidates.",
                )
            )

    def model(self, art: ModelArtefact, records: int) -> None:
        self.conditions.setdefault(model_condition(art.strategy_key), None)  # ok unless trouble
        status: ModelStatus | None = None
        mv: ModelVersion | None = None
        try:
            mv = self.ledger.get(ModelVersion, art.model_version_id)  # first: retiring needs it
            status = model_status(self.ledger, art.model_version_id)
            if status is _S.RETIRED:
                return
            if mv is None or records != 1:
                raise ValueError(f"model {art.model_version_id}: {records} artefact records")
            strategy = self.ledger.latest(StrategyDefinition, strategy_key=art.strategy_key)
            check = retire_check(
                self.ledger, art, status, strategy, self.models_dir, rule=self.rule
            )
            if check is not None:
                self.retire(mv, art, status, check)
                return
            if self.frozen or self.rule is None:
                self.held += 1
                return
            self.forward(mv, art, status, strategy, self.rule)
        except Exception as exc:  # fail closed: an ACTIVE model that cannot be judged retires
            self.notes.append(f"{_label(art)}: evaluation failed: {_error(exc)}")
            if status is None:
                try:
                    status = model_status(self.ledger, art.model_version_id)
                except Exception:  # unknown: it may be the ACTIVE one
                    status = _S.ACTIVE
            if status is not _S.ACTIVE:
                return
            if mv is None:
                self.trouble(
                    art,
                    f"ACTIVE model {_label(art)} cannot be judged and has no model record to "
                    f"retire: {_error(exc)}",
                )
                return
            self.retire(mv, art, status, Check(True, "model.retire.error", _error(exc)))


def run_models(
    ledger: Ledger,
    models_dir: Path,
    rule: ModelRule | None,
    stamp: RuleStamp,
    frozen: Sequence[str],
    now: datetime,
) -> ModelRun:
    """One pass over every model that is not RETIRED, oldest first; see the module doc. An
    unreadable ledger raises."""
    run = _Models(ledger, models_dir, rule, stamp, list(frozen), now)
    records = ledger.recorded_since(ModelArtefact, _EPOCH)
    counts: dict[Any, int] = {}
    for art in records:
        counts[art.model_version_id] = counts.get(art.model_version_id, 0) + 1
    seen: set[Any] = set()
    for art in sorted(records, key=lambda a: (a.recorded_at, RUNGS.index(a.rung), a.name)):
        if art.model_version_id in seen:
            continue
        seen.add(art.model_version_id)
        run.model(art, counts[art.model_version_id])
    if run.held:
        why = "; ".join(run.frozen) or "the rules have no models section"
        run.notes.append(f"models: {run.held} held while frozen: {why}")
    return ModelRun(run.transitions, run.alerts, run.notes, run.failed, run.conditions)


def model_rows(ledger: Ledger, rule: ModelRule | None) -> list[dict[str, Any]]:
    """Every model, oldest first, for ``governance models``: its status and, with ``rule``,
    whether the adoption test adopts its rung and how many folds it raised. Read only."""
    rows = []
    records = ledger.recorded_since(ModelArtefact, _EPOCH)
    seen: set[Any] = set()
    for art in sorted(records, key=lambda a: (a.recorded_at, RUNGS.index(a.rung), a.name)):
        if art.model_version_id in seen:
            continue
        seen.add(art.model_version_id)
        adopted: bool | None = None
        raised: int | None = None
        adoption = adoption_for(ledger, art)
        if adoption is not None and rule is not None:
            winner, raised, _ = _rung_result(adoption, art.rung, rule)
            adopted = winner == art.rung
        rows.append(
            {
                "name": art.name,
                "version": art.version,
                "rung": art.rung,
                "strategy": art.strategy_key,
                "spec8": art.spec_hash[:8],
                "status": model_status(ledger, art.model_version_id).value,
                "adopted": adopted,
                "raised_folds": raised,
            }
        )
    return rows
