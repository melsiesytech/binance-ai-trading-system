"""The model lifecycle under the signed rule set (spec 6.6): RESEARCH -> CANDIDATE ->
VALIDATED -> ACTIVE only by the rules and only while promotion is open; RETIRED always, signed
or not, and by the owner."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from models.modelkit import (
    KEY,
    LIMIT,
    NOW,
    RULE,
    SPEC,
    US,
    Ladder,
    anchor,
    ladder,
    strategy,
)

from trading_system.domain.enums import ModelStatus, StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.intelligence import StrategyDefinition, revise, transition
from trading_system.domain.models import ModelTransition
from trading_system.governance import models as gm
from trading_system.governance import owner
from trading_system.governance.states import RuleStamp, TransitionRefused
from trading_system.models.registry import model_status
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger

S = ModelStatus
SIGNED = RuleStamp(rules_sha256="b" * 64, rules_signed=True, gate_thresholds_sha256="c" * 64)
UNSIGNED = RuleStamp(rules_sha256="b" * 64, rules_signed=False, gate_thresholds_sha256=None)
H = timedelta(hours=1)
FROZEN = ["governance rules not signed (approved_sha256 does not match the current rules)"]


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    book = Ledger(engine)
    anchor(book)
    yield book
    engine.dispose()


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    return tmp_path / "models"


def move(ledger: Ledger, built: Ladder, rung: str, *path: ModelStatus) -> ModelTransition:
    """Rule transitions along ``path`` (the first status is the current one)."""
    last: Any = None
    for to in path[1:]:
        last = gm.apply_model_transition(
            ledger,
            built.versions[rung],
            built.artefacts[rung],
            to,
            trigger="rules",
            rule="model.test",
            reason="test",
            evidence={},
            stamp=SIGNED,
            now=NOW,
        )
    return last


def status(ledger: Ledger, built: Ladder, rung: str) -> ModelStatus:
    return model_status(ledger, built.versions[rung].id)


def run(ledger: Ledger, models_dir: Path, frozen: list[str], at: Any = NOW) -> gm.ModelRun:
    stamp = UNSIGNED if frozen else SIGNED
    return gm.run_models(ledger, models_dir, RULE, stamp, frozen, at)


def current(ledger: Ledger) -> StrategyDefinition:
    row = ledger.latest(StrategyDefinition, strategy_key=KEY)
    assert row is not None
    return row


# --- the candidate check ----------------------------------------------------------------


def test_adopted_rung_is_a_candidate(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir, "linear")
    row = strategy(ledger, StrategyStatus.CONFIRMED)
    check = gm.candidate_check(ledger, built.artefacts["linear"], RULE, row, NOW)
    assert check.fire and check.rule == "model.adopt"
    assert check.metrics["adoption_id"] == str(built.adoption.id)
    assert check.metrics["raised_folds"] == 4
    other = gm.candidate_check(ledger, built.artefacts["gbt"], RULE, row, NOW)
    assert not other.fire and "adopted rung is linear" in other.reason
    assert gm.adoption_for(ledger, built.artefacts["gbt"]) == built.adoption


def test_rung_not_adopted_stays_research(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir, "rules")
    row = strategy(ledger, StrategyStatus.CONFIRMED)
    for rung in ("linear", "gbt"):
        check = gm.candidate_check(ledger, built.artefacts[rung], RULE, row, NOW)
        assert not check.fire and "adopted rung is rules" in check.reason
    out = run(ledger, models_dir, [])
    assert out.transitions == [] and out.alerts == []
    assert status(ledger, built, "linear") is S.RESEARCH
    assert status(ledger, built, "gbt") is S.RESEARCH


@pytest.mark.parametrize(
    ("status_", "fires"),
    [
        (StrategyStatus.DRAFT, False),
        (StrategyStatus.SCREENED, False),
        (StrategyStatus.CONFIRMED, True),
        (StrategyStatus.PAPER, True),
    ],
)
def test_candidate_needs_a_confirmed_or_live_strategy(
    ledger: Ledger, models_dir: Path, status_: StrategyStatus, fires: bool
) -> None:
    built = ladder(ledger, models_dir)
    row = strategy(ledger, status_)
    assert gm.candidate_check(ledger, built.artefacts["linear"], RULE, row, NOW).fire is fires
    missing = gm.candidate_check(ledger, built.artefacts["linear"], RULE, None, NOW)
    assert not missing.fire


def test_candidate_of_another_spec_refused(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir, spec="e" * 64)
    row = strategy(ledger)
    check = gm.candidate_check(ledger, built.artefacts["linear"], RULE, row, NOW)
    assert not check.fire and "identity" in check.reason


def test_second_ladder_in_window_ignored(ledger: Ledger, models_dir: Path) -> None:
    first = ladder(ledger, models_dir, at=NOW - 2 * H)
    second = ladder(ledger, models_dir, at=NOW - H)  # written around the ladder refusal
    row = strategy(ledger)
    assert gm.candidate_check(ledger, first.artefacts["linear"], RULE, row, NOW).fire
    check = gm.candidate_check(ledger, second.artefacts["linear"], RULE, row, NOW)
    assert not check.fire and "first 1 ladder" in check.reason
    out = run(ledger, models_dir, [])
    # the extra ladder deletes nothing: the first still advances, the second never does
    assert [(t.model_version_id, t.to_status) for t in out.transitions] == [
        (first.versions["linear"].id, S.CANDIDATE)
    ]
    for hours in (1, 2, 3):
        run(ledger, models_dir, [], NOW + hours * H)
    assert status(ledger, first, "linear") is S.VALIDATED  # CONFIRMED is not live
    assert status(ledger, second, "linear") is S.RESEARCH
    assert status(ledger, second, "gbt") is S.RESEARCH


@pytest.mark.parametrize("shift", [timedelta(days=1), -timedelta(days=91)])
def test_adoption_into_holdout_refused(ledger: Ledger, models_dir: Path, shift: timedelta) -> None:
    """Only a ladder ending exactly at the in-sample end in force counts: one ending inside
    the holdout reads holdout data; one of an earlier window is not the current window."""
    built = ladder(ledger, models_dir, data_to=LIMIT + shift)
    row = strategy(ledger)
    check = gm.candidate_check(ledger, built.artefacts["linear"], RULE, row, NOW)
    assert not check.fire and "in-sample end" in check.reason
    assert run(ledger, models_dir, []).transitions == []


def test_candidate_needs_the_rules_folds_and_embargo(ledger: Ledger, models_dir: Path) -> None:
    row = strategy(ledger)
    few = ladder(ledger, models_dir, fold_count=3, at=NOW - 3 * H, spec="1" * 64)
    check = gm.candidate_check(ledger, few.artefacts["linear"], RULE, row, NOW)
    assert not check.fire and "folds" in check.reason
    short = ladder(ledger, models_dir, embargo_hours=24, at=NOW - 2 * H, spec="2" * 64)
    check = gm.candidate_check(ledger, short.artefacts["linear"], RULE, row, NOW)
    assert not check.fire and "embargo" in check.reason


def test_candidate_needs_a_model_trained_in_the_folds(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir, trained=False)
    check = gm.candidate_check(ledger, built.artefacts["linear"], RULE, strategy(ledger), NOW)
    assert not check.fire and "trained" in check.reason


def test_candidate_without_anchor_refused(tmp_path: Path, models_dir: Path) -> None:
    url = f"sqlite:///{tmp_path / 'other.db'}"
    run_migrations(url)
    engine = make_engine(url)
    book = Ledger(engine)
    built = ladder(book, models_dir)
    check = gm.candidate_check(book, built.artefacts["linear"], RULE, strategy(book), NOW)
    engine.dispose()
    assert not check.fire and "anchor" in check.reason
    assert check.metrics == {
        "adoption_id": str(built.adoption.id),
        "ladder_id": str(built.adoption.ladder_id),
    }


# --- verify and activate -----------------------------------------------------------------


def test_verify_check(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    art = built.artefacts["linear"]
    assert gm.verify_check(models_dir, art).fire
    (models_dir / art.artefact_name).write_bytes(b"{}")
    check = gm.verify_check(models_dir, art)
    assert not check.fire and check.rule == "model.verify" and "sha256" in check.reason
    odd = ladder(ledger, models_dir, features=["rsi14", "close"], spec="3" * 64)
    check = gm.verify_check(models_dir, odd.artefacts["linear"])
    assert not check.fire and "close" in check.reason


def test_activate_check(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    art = built.artefacts["linear"]
    assert not gm.activate_check(ledger, art, strategy(ledger, StrategyStatus.CONFIRMED)).fire
    row = ledger.record(transition(current(ledger), StrategyStatus.PAPER, NOW - H))
    assert gm.activate_check(ledger, art, row).fire
    assert not gm.activate_check(ledger, art, None).fire
    # another ACTIVE filter of the spec blocks activation: replacing it is the owner's call
    move(ledger, built, "gbt", S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)
    check = gm.activate_check(ledger, art, row)
    assert not check.fire and "already" in check.reason


# --- transitions ---------------------------------------------------------------------------


def test_transition_writes_record_and_event(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    done = move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE)
    assert (done.from_status, done.to_status, done.rules_signed) == (S.RESEARCH, S.CANDIDATE, True)
    assert done.spec_hash == SPEC and done.strategy_key == KEY
    event = ledger.latest_event([gm.MODEL_EVENTS[S.CANDIDATE]])
    assert event is not None and event.kind == "model.candidate"
    assert event.payload["transition_id"] == str(done.id)
    assert event.payload["model"] == built.versions["linear"].name
    assert gm.MODEL_EVENTS == {
        S.CANDIDATE: "model.candidate",
        S.VALIDATED: "model.validated",
        S.ACTIVE: "model.activated",
        S.RETIRED: "model.retired",
    }


def test_disallowed_transition_refused(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    with pytest.raises(TransitionRefused, match="RESEARCH -> ACTIVE"):
        move(ledger, built, "linear", S.RESEARCH, S.ACTIVE)
    move(ledger, built, "linear", S.RESEARCH, S.RETIRED)
    with pytest.raises(TransitionRefused):
        move(ledger, built, "linear", S.RETIRED, S.RETIRED)


def test_artefact_of_another_model_refused(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    with pytest.raises(ValueError, match="artefact"):
        gm.apply_model_transition(
            ledger,
            built.versions["linear"],
            built.artefacts["gbt"],
            S.CANDIDATE,
            trigger="rules",
            rule="model.test",
            reason="test",
            evidence={},
            stamp=SIGNED,
            now=NOW,
        )


def test_transition_times_strictly_increase(ledger: Ledger, models_dir: Path) -> None:
    """Every change of one strategy's models is stamped after the newest one, also within
    the same instant, so "the newest transition" is always defined."""
    built = ladder(ledger, models_dir)
    a = move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE)
    b = move(ledger, built, "linear", S.CANDIDATE, S.VALIDATED)
    c = move(ledger, built, "gbt", S.RESEARCH, S.RETIRED)
    assert a.recorded_at == NOW and b.recorded_at == NOW + US and c.recorded_at == NOW + 2 * US
    assert status(ledger, built, "linear") is S.VALIDATED


def test_concurrent_model_transition_refused(
    ledger: Ledger, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = ladder(ledger, models_dir)
    move(ledger, built, "gbt", S.RESEARCH, S.RETIRED)  # another writer, after our read
    monkeypatch.setattr(gm, "newest_model_transition", lambda _ledger, _key: None)
    with pytest.raises(TransitionRefused, match="model status changed meanwhile"):
        move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE)
    assert status(ledger, built, "linear") is S.RESEARCH
    assert ledger.latest_event(["model.candidate"]) is None


# --- retirement -----------------------------------------------------------------------------


def test_model_of_revised_strategy_retired(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    row = strategy(ledger)
    move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE)
    ledger.record(revise(row, NOW, version="9.9.9"))  # a new identity
    out = run(ledger, models_dir, FROZEN, NOW + H)  # unsigned: retirement still runs
    rules = {(t.name, t.rule) for t in out.transitions}
    assert rules == {
        (built.versions["linear"].name, "model.retire.strategy"),
        (built.versions["gbt"].name, "model.retire.strategy"),
    }
    assert all(t.rules_signed is False for t in out.transitions)
    assert status(ledger, built, "linear") is S.RETIRED
    assert out.alerts == []  # no ACTIVE model retired


def test_model_of_missing_or_retired_strategy_retired(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    art = built.artefacts["linear"]
    check = gm.retire_check(ledger, art, S.RESEARCH, None, models_dir, rule=RULE)
    assert check is not None and check.rule == "model.retire.strategy"
    row = strategy(ledger, StrategyStatus.PAPER)
    assert gm.retire_check(ledger, art, S.RESEARCH, row, models_dir, rule=RULE) is None
    gone = ledger.record(transition(row, StrategyStatus.RETIRED, NOW))
    check = gm.retire_check(ledger, art, S.RESEARCH, gone, models_dir, rule=RULE)
    assert check is not None and check.rule == "model.retire.strategy"


def test_superseded_research_model_retired(ledger: Ledger, models_dir: Path) -> None:
    strategy(ledger)
    old = ladder(ledger, models_dir, at=NOW - 2 * H, data_to=LIMIT - timedelta(days=91))
    move(ledger, old, "linear", S.RESEARCH, S.CANDIDATE)
    new = ladder(ledger, models_dir, at=NOW - H)
    check = gm.retire_check(
        ledger, old.artefacts["gbt"], S.RESEARCH, current(ledger), models_dir, rule=RULE
    )
    assert check is not None and check.rule == "model.retire.superseded"
    assert (
        gm.retire_check(
            ledger, new.artefacts["gbt"], S.RESEARCH, current(ledger), models_dir, rule=RULE
        )
        is None
    )
    out = run(ledger, models_dir, FROZEN)
    assert {(t.model_version_id, t.rule) for t in out.transitions} == {
        (old.versions["linear"].id, "model.retire.superseded"),
        (old.versions["gbt"].id, "model.retire.superseded"),
    }
    assert status(ledger, new, "linear") is S.RESEARCH


def test_later_window_adoption_supersedes(ledger: Ledger, models_dir: Path) -> None:
    """A later data end supersedes, also when that ladder is beyond its window's limit."""
    row = strategy(ledger)
    old = ladder(ledger, models_dir, at=NOW - 3 * H, data_to=LIMIT - timedelta(days=91))
    art = old.artefacts["linear"]
    ladder(ledger, models_dir, at=NOW - 4 * H)  # recorded before the old one: not newer
    assert gm.retire_check(ledger, art, S.RESEARCH, row, models_dir, rule=RULE) is None
    later = ladder(ledger, models_dir, at=NOW - H)  # second of the later window: ineligible
    for rule in (RULE, None):
        check = gm.retire_check(ledger, art, S.RESEARCH, row, models_dir, rule=rule)
        assert check is not None and check.rule == "model.retire.superseded"
        assert check.metrics == {"adoption_id": str(later.adoption.id)}


def test_eligible_ladder_of_the_same_window_supersedes(ledger: Ledger, models_dir: Path) -> None:
    row = strategy(ledger)
    first = ladder(ledger, models_dir, at=NOW - 2 * H)
    ladder(ledger, models_dir, at=NOW - H)
    two = RULE.model_copy(update={"max_ladders_per_window": 2})
    art = first.artefacts["linear"]
    assert gm.retire_check(ledger, art, S.RESEARCH, row, models_dir, rule=two) is not None
    assert gm.retire_check(ledger, art, S.RESEARCH, row, models_dir, rule=RULE) is None
    assert gm.retire_check(ledger, art, S.RESEARCH, row, models_dir, rule=None) is None


def test_active_model_is_never_superseded(ledger: Ledger, models_dir: Path) -> None:
    """Replacing an ACTIVE model is the owner's call (governance model-retire)."""
    ledger.record(transition(strategy(ledger), StrategyStatus.PAPER, NOW - H))
    old = ladder(ledger, models_dir, at=NOW - 2 * H)
    move(ledger, old, "linear", S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)
    ladder(ledger, models_dir, at=NOW - H)
    art = old.artefacts["linear"]
    assert gm.retire_check(ledger, art, S.ACTIVE, current(ledger), models_dir, rule=RULE) is None


def test_active_model_retired_when_strategy_not_live(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    row = ledger.record(transition(strategy(ledger), StrategyStatus.PAPER, NOW - H))
    move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)
    ledger.record(transition(row, StrategyStatus.SUSPENDED, NOW))
    out = run(ledger, models_dir, FROZEN, NOW + H)
    retired = [t for t in out.transitions if t.model_version_id == built.versions["linear"].id]
    assert [t.rule for t in retired] == ["model.retire.suspended"]
    assert [a.level for a in out.alerts] == ["critical"]
    assert "linear-filter" in out.alerts[0].message
    assert out.alerts[0].key == f"governance.model.{KEY}"


def test_active_model_with_unreadable_artefact_retired(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    ledger.record(transition(strategy(ledger), StrategyStatus.PAPER, NOW - H))
    move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)
    (models_dir / built.artefacts["linear"].artefact_name).unlink()
    out = run(ledger, models_dir, FROZEN, NOW + H)
    assert [t.rule for t in out.transitions] == ["model.retire.artefact"]
    assert [a.level for a in out.alerts] == ["critical"]


def test_error_on_an_active_model_retires_it(
    ledger: Ledger, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = ladder(ledger, models_dir)
    ledger.record(transition(strategy(ledger), StrategyStatus.PAPER, NOW - H))
    move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)

    def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(gm, "retire_check", boom)
    out = run(ledger, models_dir, FROZEN, NOW + H)
    assert [t.rule for t in out.transitions] == ["model.retire.error"]
    assert "boom" in out.transitions[0].reason
    assert [a.level for a in out.alerts] == ["critical"]
    assert any("gbt-filter" in note and "boom" in note for note in out.notes)
    assert status(ledger, built, "gbt") is S.RESEARCH


@pytest.mark.parametrize("persistent", [False, True])
def test_status_read_failure_is_handled_per_model(
    ledger: Ledger, models_dir: Path, monkeypatch: pytest.MonkeyPatch, persistent: bool
) -> None:
    built = ladder(ledger, models_dir)
    ledger.record(transition(strategy(ledger), StrategyStatus.PAPER, NOW - H))
    move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)
    active = built.versions["linear"].id
    real = gm.model_status
    failures: list[int] = []

    def flaky(book: Ledger, model_id: Any) -> ModelStatus:
        if model_id == active and (persistent or not failures):
            failures.append(1)
            raise RuntimeError("status unreadable")
        return real(book, model_id)

    monkeypatch.setattr(gm, "model_status", flaky)
    out = run(ledger, models_dir, [], NOW + H)
    condition = out.conditions[gm.model_condition(KEY)]
    if persistent:  # the retirement was not written: a persisting condition, not an alert
        assert out.alerts == []
        assert condition is not None and "should be RETIRED" in condition
    else:
        assert [a.level for a in out.alerts] == ["critical"] and condition is None
    assert any("status unreadable" in n for n in out.notes)
    # the other model was still taken care of
    assert any(t.model_version_id != active for t in out.transitions) or any(
        "gbt-filter" in n for n in out.notes
    )
    monkeypatch.setattr(gm, "model_status", real)
    if persistent:
        assert out.failed and status(ledger, built, "linear") is S.ACTIVE
    else:
        assert not out.failed and status(ledger, built, "linear") is S.RETIRED


def test_status_read_failure_keeps_a_research_model(
    ledger: Ledger, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = ladder(ledger, models_dir)
    strategy(ledger)
    real = gm.model_status
    failures: list[int] = []

    def once(book: Ledger, model_id: Any) -> ModelStatus:
        if not failures:
            failures.append(1)
            raise RuntimeError("status unreadable")
        return real(book, model_id)

    monkeypatch.setattr(gm, "model_status", once)
    out = run(ledger, models_dir, FROZEN)
    assert out.transitions == [] and out.alerts == [] and not out.failed
    assert any("status unreadable" in n for n in out.notes)
    assert status(ledger, built, "linear") is S.RESEARCH


def test_failed_active_retirement_is_a_persisting_condition(
    ledger: Ledger, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retirement of an ACTIVE model that cannot be written is a condition (de-duplicated
    by the ops Alerter), not a new critical alert every run; it is ok once written."""
    built = ladder(ledger, models_dir)
    row = ledger.record(transition(strategy(ledger), StrategyStatus.PAPER, NOW - H))
    move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)
    ledger.record(transition(row, StrategyStatus.SUSPENDED, NOW))
    real = gm.apply_model_transition

    def refused(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("ledger refused the write")

    monkeypatch.setattr(gm, "apply_model_transition", refused)
    for hour in (1, 2):
        out = run(ledger, models_dir, FROZEN, NOW + hour * H)
        assert out.failed and out.alerts == []
        detail = out.conditions[gm.model_condition(KEY)]
        assert detail is not None and "should be RETIRED (model.retire.suspended)" in detail
        assert status(ledger, built, "linear") is S.ACTIVE
    monkeypatch.setattr(gm, "apply_model_transition", real)
    out = run(ledger, models_dir, FROZEN, NOW + 3 * H)
    assert not out.failed and out.conditions == {gm.model_condition(KEY): None}
    assert [a.level for a in out.alerts] == ["critical"]  # the retirement itself, once
    assert status(ledger, built, "linear") is S.RETIRED


# --- forward steps ----------------------------------------------------------------------------


def test_forward_steps_frozen(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    strategy(ledger)
    out = run(ledger, models_dir, FROZEN)
    assert out.transitions == []
    assert out.notes == [f"models: 2 held while frozen: {FROZEN[0]}"]  # one note per run
    out = gm.run_models(ledger, models_dir, None, SIGNED, [], NOW)  # no models section
    assert out.transitions == []
    assert out.notes == ["models: 2 held while frozen: the rules have no models section"]
    assert status(ledger, built, "linear") is S.RESEARCH


def test_open_rules_one_step_per_run(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    row = strategy(ledger)
    steps = [run(ledger, models_dir, [], NOW + k * H).transitions for k in range(2)]
    assert [[(t.from_status, t.to_status) for t in s] for s in steps] == [
        [(S.RESEARCH, S.CANDIDATE)],
        [(S.CANDIDATE, S.VALIDATED)],
    ]
    assert [s[0].rule for s in steps] == ["model.adopt", "model.verify"]
    out = run(ledger, models_dir, [], NOW + 2 * H)  # CONFIRMED is not live: no activation
    assert out.transitions == [] and any("PAPER" in n for n in out.notes)
    ledger.record(transition(row, StrategyStatus.PAPER, NOW + 2 * H))
    out = run(ledger, models_dir, [], NOW + 3 * H)
    assert [(t.to_status, t.rule) for t in out.transitions] == [(S.ACTIVE, "model.activate")]
    assert [a.level for a in out.alerts] == ["info"]
    assert status(ledger, built, "linear") is S.ACTIVE
    assert run(ledger, models_dir, [], NOW + 4 * H).transitions == []


def test_validated_with_bad_artefact_not_activated(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    ledger.record(transition(strategy(ledger), StrategyStatus.PAPER, NOW - H))
    move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE, S.VALIDATED)
    (models_dir / built.artefacts["linear"].artefact_name).write_bytes(b"{}")
    out = run(ledger, models_dir, [], NOW + H)
    assert out.transitions == [] and status(ledger, built, "linear") is S.VALIDATED


# --- the owner --------------------------------------------------------------------------------


def test_owner_retire_model(ledger: Ledger, models_dir: Path) -> None:
    built = ladder(ledger, models_dir)
    ledger.record(transition(strategy(ledger), StrategyStatus.PAPER, NOW - H))
    move(ledger, built, "linear", S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)
    model = built.versions["linear"]
    with pytest.raises(TransitionRefused, match="reason"):
        owner.retire_model(ledger, model.name, model.version, "  ", NOW)
    with pytest.raises(TransitionRefused, match="unknown model"):
        owner.retire_model(ledger, model.name, "7.0.0", "why", NOW)
    done = owner.retire_model(ledger, model.name, model.version, "replace it", NOW)
    assert (done.trigger, done.rule, done.reason) == ("owner", "owner.retired", "replace it")
    assert (done.from_status, done.to_status) == (S.ACTIVE, S.RETIRED)
    assert done.recorded_at > NOW  # after the activation at the same instant
    assert status(ledger, built, "linear") is S.RETIRED
    event = ledger.latest_event(["model.retired"])
    assert isinstance(event, SystemEvent) and event.payload["trigger"] == "owner"
    with pytest.raises(TransitionRefused):
        owner.retire_model(ledger, model.name, model.version, "again", NOW)
