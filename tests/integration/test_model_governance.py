"""Model lifecycle inside the governance job (spec 6.6): forward model steps only under the
signed rule set and one per run; an ACTIVE model is retired, signed or not, when its strategy
is no longer live or its artefact no longer verifies."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from models.modelkit import NOW, RULE, Ladder, anchor, ladder
from test_governance_job import feed, open_all, paper
from unsigned import strip_signatures

from trading_system.domain.enums import ModelStatus, StrategyStatus
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.governance import models as gm
from trading_system.governance.states import RuleStamp
from trading_system.models.registry import model_status
from trading_system.ops import governance as gov
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger

ROOT = Path(__file__).resolve().parents[2]
KEY = "trend-pullback"
S = ModelStatus
H = timedelta(hours=1)
UNSIGNED = RuleStamp(rules_sha256=None, rules_signed=False, gate_thresholds_sha256=None)


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    book = Ledger(engine)
    anchor(book)
    yield book
    engine.dispose()


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    cfg = tmp_path / "config"
    shutil.copytree(ROOT / "config", cfg)
    strip_signatures(cfg)
    return cfg


@pytest.fixture
def paths(config_dir: Path, tmp_path: Path) -> gov.GovernancePaths:
    return gov.GovernancePaths(config_dir, tmp_path / "reports", tmp_path / "models")


def run(ledger: Ledger, paths: gov.GovernancePaths, at: datetime) -> gov.GovernanceRun:
    return gov.run_once(ledger, [KEY], paths, at)


def activate(ledger: Ledger, built: Ladder, rung: str = "linear") -> None:
    for to in (S.CANDIDATE, S.VALIDATED, S.ACTIVE):
        gm.apply_model_transition(
            ledger,
            built.versions[rung],
            built.artefacts[rung],
            to,
            trigger="rules",
            rule="model.test",
            reason="test setup",
            evidence={},
            stamp=UNSIGNED,
            now=NOW - H,
        )


def strategy_status(ledger: Ledger) -> StrategyStatus:
    row = ledger.latest(StrategyDefinition, strategy_key=KEY)
    assert row is not None
    return row.status


def test_model_forward_frozen_today(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)
    feed(monkeypatch, [])
    built = ladder(ledger, paths.models_dir)
    row = ledger.latest(StrategyDefinition, strategy_key=KEY)
    assert gm.candidate_check(ledger, built.artefacts["linear"], RULE, row, NOW).fire  # it passes
    for hours in (0, 1, 2):
        out = run(ledger, paths, NOW + hours * H)
        assert out.frozen and out.model_transitions == []
    assert model_status(ledger, built.versions["linear"].id) is S.RESEARCH
    notes = [n for n in out.notes if n.startswith("models: ")]
    assert len(notes) == 1 and notes[0].startswith("models: 2 held while frozen: ")
    assert "governance rules not signed" in notes[0]


def test_signed_open_model_reaches_active_in_three_runs(
    ledger: Ledger,
    paths: gov.GovernancePaths,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_all(config_dir, ledger)
    paper(ledger)
    feed(monkeypatch, [])
    built = ladder(ledger, paths.models_dir)
    steps = []
    for hours in (0, 1, 2):
        out = run(ledger, paths, NOW + hours * H)
        assert out.frozen == [] and out.transitions == []
        assert len(out.model_transitions) == 1
        steps.append(out.model_transitions[0])
    assert [(t.from_status, t.to_status) for t in steps] == [
        (S.RESEARCH, S.CANDIDATE),
        (S.CANDIDATE, S.VALIDATED),
        (S.VALIDATED, S.ACTIVE),
    ]
    assert [t.rule for t in steps] == ["model.adopt", "model.verify", "model.activate"]
    assert all(t.rules_signed and t.trigger == "rules" for t in steps)
    assert all(t.model_version_id == built.versions["linear"].id for t in steps)
    assert [a.level for a in out.alerts] == ["info"]
    assert model_status(ledger, built.versions["linear"].id) is S.ACTIVE
    assert model_status(ledger, built.versions["gbt"].id) is S.RESEARCH
    assert run(ledger, paths, NOW + 3 * H).model_transitions == []


def test_active_model_retired_when_strategy_suspended(
    ledger: Ledger, paths: gov.GovernancePaths
) -> None:
    paper(ledger, with_reference=False)  # suspended by the job: no one-slot reference
    built = ladder(ledger, paths.models_dir)
    activate(ledger, built)
    out = run(ledger, paths, NOW)  # unsigned rules
    assert out.frozen
    assert [t.rule for t in out.transitions] == ["suspend.no_reference"]
    assert [(t.to_status, t.rule) for t in out.model_transitions] == [
        (S.RETIRED, "model.retire.suspended")
    ]
    assert out.model_transitions[0].rules_signed is False
    assert strategy_status(ledger) is StrategyStatus.SUSPENDED
    assert model_status(ledger, built.versions["linear"].id) is S.RETIRED
    critical = [a for a in out.alerts if a.level == "critical"]
    assert len(critical) == 2 and any("linear-filter" in a.text for a in critical)


def test_active_model_with_bad_artefact_retired(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)
    feed(monkeypatch, [])
    built = ladder(ledger, paths.models_dir)
    activate(ledger, built)
    (paths.models_dir / built.artefacts["linear"].artefact_name).write_bytes(b'{"x": 1}')
    job = gov.governance_job(ledger, lambda: [KEY], paths)
    result = job(NOW)
    assert model_status(ledger, built.versions["linear"].id) is S.RETIRED
    assert strategy_status(ledger) is StrategyStatus.PAPER  # the rules take over again
    assert "model.retire.artefact" in result.summary
    assert [a.level for a in result.alerts] == ["critical"]
    assert "linear-filter" in result.alerts[0].text
    retired = ledger.latest_event(["model.retired"])
    assert retired is not None and retired.payload["rule"] == "model.retire.artefact"


def test_model_step_errors_do_not_stop_the_strategy_steps(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger, with_reference=False)

    def boom(*_a: Any, **_k: Any) -> gm.ModelRun:
        raise RuntimeError("ledger gone")

    monkeypatch.setattr(gov, "run_models", boom)
    out = run(ledger, paths, NOW)
    assert [t.rule for t in out.transitions] == ["suspend.no_reference"]
    assert out.failed and any("ledger gone" in n for n in out.notes)
