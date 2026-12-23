"""The generated rulebook: every value is explained, the evidence is recomputed, not trusted."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from unsigned import unsigned_intelligence

from trading_system.config.risk import load_risk_config
from trading_system.evidence.gate import GateConfig, load_gate
from trading_system.governance import adoption as ad
from trading_system.governance import rulebook as rb
from trading_system.governance.replay import AveragedReplay, averaged_replay
from trading_system.governance.rules import GovernanceRules, load_rules

ROOT = Path(__file__).resolve().parents[3]
GOVERNANCE = ROOT / "config/intelligence/governance.yaml"
GATE = unsigned_intelligence() / "gate.yaml"
RISK = load_risk_config(ROOT / "config/risk/provisional.yaml")
HASHES = {"approved_sha256", "calibration_sha256"}


@pytest.fixture(scope="module")
def rules() -> GovernanceRules:
    return load_rules(GOVERNANCE)


@pytest.fixture(scope="module")
def gate() -> GateConfig:
    return load_gate(GATE)


@pytest.fixture(scope="module")
def result(rules: GovernanceRules) -> AveragedReplay:
    return averaged_replay(rules)


@pytest.fixture(scope="module")
def adopted(rules: GovernanceRules) -> ad.AdoptionCalibration:
    return ad.calibrate_adoption(rules)


def _adoption(rules: GovernanceRules, **changes: Any) -> rb.EvidenceItem:
    """A calibration that meets every target, then ``changes``."""
    result = ad.AdoptionCalibration(rules.rules_sha256(), 100, 0, 5, 80, True, [])
    return rb.adoption_evidence(replace(result, **changes), rules)


def _passing(result: AveragedReplay) -> AveragedReplay:
    return replace(result, passed=True, failed=[])


def _leaves(node: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, f"{prefix}{key}.")
    else:
        yield prefix.removesuffix("."), node


def _shipped() -> dict[tuple[str, str], Any]:
    return {
        (source, path): value
        for source, file in (("governance", GOVERNANCE), ("gate", GATE))
        for path, value in _leaves(yaml.safe_load(file.read_text()))
        if path not in HASHES
    }


def _render(
    rules: GovernanceRules, gate: GateConfig, evidence: list[rb.EvidenceItem], name: str | None
) -> str:
    return rb.render(rules, gate, RISK.max_drawdown, RISK.risk_per_trade, evidence, name)


def _calibration(path: Path | None, gate: GateConfig) -> rb.EvidenceItem:
    return rb.calibration_evidence(path, gate, RISK.max_drawdown, RISK.risk_per_trade)


def _calibration_file(tmp_path: Path, gate: GateConfig, **changes: Any) -> tuple[Path, GateConfig]:
    """A result that meets every target, and the gate that records its key."""
    key = gate.calibration_key(RISK.max_drawdown, RISK.risk_per_trade)
    raw: dict[str, Any] = {
        "null_single_pass": 0,
        "null_best_of_50_pass": 0,
        "null_clustered_pass": 0,
        "power_pass": 900,
        "runs": 1000,
        "thresholds_sha256": gate.thresholds_sha256(),
        "risk_max_drawdown": str(RISK.max_drawdown),
        "risk_per_trade": str(RISK.risk_per_trade),
        "calibration_sha256": key,
        "passed": True,
    } | changes
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(raw))
    return path, gate.model_copy(update={"calibration_sha256": key})


def test_every_rule_value_has_text() -> None:
    documented = [(rule.source, rule.path) for rule in rb.RULES]
    assert len(documented) == len(set(documented))
    assert set(documented) == set(_shipped())
    assert all("{value}" in rule.words and rule.rationale for rule in rb.RULES)


def test_render_is_deterministic(
    rules: GovernanceRules, gate: GateConfig, result: AveragedReplay
) -> None:
    evidence = [_calibration(None, gate), rb.replay_evidence(result, rules)]
    text = _render(rules, gate, evidence, None)
    again = [_calibration(None, gate), rb.replay_evidence(averaged_replay(rules), rules)]
    assert _render(rules, gate, again, None) == text
    assert str(ROOT) not in text


def test_rulebook_shows_every_value(rules: GovernanceRules, gate: GateConfig) -> None:
    text = _render(rules, gate, [], None)
    lines = text.splitlines()
    for rule in rb.RULES:
        value = _shipped()[(rule.source, rule.path)]
        label = f"(`{rule.source}.{rule.path}`)"
        (line,) = [each for each in lines if each.endswith(label)]
        assert line.startswith(f"- {value} — ")
    assert f"rules_sha256: {rules.rules_sha256()}" in lines
    assert f"gate_thresholds_sha256: {gate.thresholds_sha256()}" in lines
    assert "evidence_complete: false" in lines  # no evidence is not complete evidence


def test_sections_follow_the_state_machine(rules: GovernanceRules, gate: GateConfig) -> None:
    headings = [x for x in _render(rules, gate, [], None).splitlines() if x.startswith("## ")]
    assert headings == [
        "## DRAFT to SCREENED",
        "## SCREENED to CONFIRMED",
        "## CONFIRMED to PAPER",
        "## PAPER to SUSPENDED",
        "## SUSPENDED to PAPER",
        "## To RETIRED",
        "## Test targets for suspension and retirement",
        "## Regime cells (6.6)",
        "## Models (6.6)",
        "## What always works unsigned",
        "## Evidence",
        "## What signing authorises",
    ]


def test_signing_scope_covers_rules_and_gate_thresholds(
    rules: GovernanceRules, gate: GateConfig
) -> None:
    signing = _render(rules, gate, [], None).split("## What signing authorises")[1]
    assert "governance values (`rules_sha256`)" in signing
    assert "gate thresholds as they stand at signing (`gate_thresholds_sha256`" in signing
    assert (
        "A change of a governance value, of the governance code version, or of the gate "
        "thresholds freezes promotion until the owner signs again." in signing
    )
    assert "Never LIVE" in signing and "Nothing about risk limits" in signing
    assert "Model status changes under these rules; a model can only veto a candidate" in signing


def test_unsigned_protection_is_limited_to_governance_values(
    rules: GovernanceRules, gate: GateConfig
) -> None:
    text = _render(rules, gate, [], None)
    unsigned = text.split("## What always works unsigned")[1].split("## Evidence")[0]
    assert (
        "an unsigned edit cannot weaken the suspension and retirement values of "
        "governance.yaml." in unsigned
    )
    assert "`suspend.parity` uses the current gate.yaml parity values" in unsigned
    assert "suspension keeps using the edited values" in unsigned


def test_values_outside_the_spec_are_labelled() -> None:
    rationale = {f"{r.source}.{r.path}": r.rationale for r in rb.RULES}
    for label in ("governance.screen.min_trades", "governance.screen.min_expectancy_r"):
        assert rationale[label].startswith("recommendation (D-74), not in the spec: ")
    assert rationale["gate.parity.min_trades"].startswith(
        "D-62, the plan's choice, not in the spec: "
    )


def test_missing_calibration_is_incomplete(
    rules: GovernanceRules, gate: GateConfig, result: AveragedReplay, tmp_path: Path
) -> None:
    for path in (None, tmp_path / "absent.json"):
        item = _calibration(path, gate)
        assert (item.status, item.sha256) == ("missing", None)
        assert str(tmp_path) not in " ".join(item.lines)
    evidence = [item, rb.replay_evidence(_passing(result), rules), _adoption(rules)]
    assert "evidence_complete: false" in _render(rules, gate, evidence, None)


def test_passing_evidence_is_complete(
    rules: GovernanceRules, gate: GateConfig, result: AveragedReplay, tmp_path: Path
) -> None:
    path, calibrated = _calibration_file(tmp_path, gate)
    items = [
        _calibration(path, calibrated),
        rb.replay_evidence(_passing(result), rules),
        _adoption(rules),
    ]
    assert [item.status for item in items] == ["passing", "passing", "passing"]
    assert items[0].sha256 is not None and len(items[0].sha256) == 64
    text = _render(rules, calibrated, items, path.name)
    assert "evidence_complete: true" in text
    assert "calibration_file: calibration.json" in text
    assert f"calibration_sha256_of_file: {items[0].sha256}" in text


def test_calibration_for_other_thresholds_fails(gate: GateConfig, tmp_path: Path) -> None:
    path, calibrated = _calibration_file(tmp_path, gate, thresholds_sha256="0" * 64)
    item = _calibration(path, calibrated)
    assert item.status == "failing"
    assert item.lines == ["the calibration result was made for other thresholds"]


def test_calibration_for_other_risk_values_fails(gate: GateConfig, tmp_path: Path) -> None:
    path, _ = _calibration_file(tmp_path, gate)
    item = rb.calibration_evidence(path, gate, Decimal("0.10"), RISK.risk_per_trade)
    assert item.status == "failing"
    assert any("risk values" in line for line in item.lines)
    assert any("gate.yaml calibration_sha256" in line for line in item.lines)


def test_calibration_not_recorded_in_gate_fails(gate: GateConfig, tmp_path: Path) -> None:
    path, _ = _calibration_file(tmp_path, gate)
    item = _calibration(path, gate)  # this gate has calibration_sha256: null
    assert item.status == "failing"
    assert [line.startswith("gate.yaml calibration_sha256") for line in item.lines] == [True]


def test_calibration_targets_recomputed(gate: GateConfig, tmp_path: Path) -> None:
    path, calibrated = _calibration_file(tmp_path, gate, power_pass=230)
    item = _calibration(path, calibrated)
    assert item.status == "failing"
    assert item.lines == ["power: 230 of 1000 passed, at least 800/1000"]


@pytest.mark.parametrize("content", ["not json", "[]", '{"passed": true}'])
def test_unusable_calibration_fails(gate: GateConfig, tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(content)
    item = _calibration(path, gate)
    assert item.status == "failing" and item.lines
    assert str(tmp_path) not in " ".join(item.lines)


def test_shipped_rules_replay_evidence_passes(
    rules: GovernanceRules, result: AveragedReplay
) -> None:
    """The CUSUM rule (D-82) meets both targets on the mean over 100 replays (owner
    decision D-82, 2026-12-22)."""
    item = rb.replay_evidence(result, rules)
    assert item.status == "passing"
    assert "replays: 100 (seeds 0 to 99) of 100 runs each" in item.lines
    assert "mean decaying runs suspended in time: 81.46 of 100" in item.lines
    assert "mean stable runs suspended: 9.42 of 100" in item.lines
    assert "mean decaying runs suspended before the decay: 0.39" in item.lines
    assert "replays passing on their own: 43 of 100" in item.lines


@pytest.mark.parametrize(
    ("changes", "line"),
    [
        ({"replays": 99}, "the replay was averaged over 99 replays, not 100"),
        ({"first_seed": 1}, "the replays started at seed 1, the rules say 0"),
        ({"passed": False}, "the replay did not pass"),
    ],
)
def test_replay_evidence_refuses_another_judgement(
    rules: GovernanceRules, result: AveragedReplay, changes: dict[str, Any], line: str
) -> None:
    item = rb.replay_evidence(replace(_passing(result), **changes), rules)
    assert item.status == "failing" and line in item.lines


def test_replay_section_names_the_averaging(rules: GovernanceRules, gate: GateConfig) -> None:
    text = _render(rules, gate, [], None)
    assert "judged on the mean over 100 independent replays" in text
    assert "the 100 replays use seed 0 and the 99 seeds after it" in text


def test_suspension_rule_text(rules: GovernanceRules, gate: GateConfig) -> None:
    lines = _render(rules, gate, [], None).splitlines()
    (method,) = [x for x in lines if x.endswith("(`governance.suspension.method`)")]
    assert method.startswith("- cusum — the expectancy rule is a cusum shortfall tally")
    assert "D-82" in method
    (threshold,) = [x for x in lines if x.endswith("(`governance.suspension.threshold_sd`)")]
    assert threshold.startswith("- 15.5 — suspend when the tally is above 15.5 x")
    assert not [x for x in lines if "quantile" in x]


def test_replay_for_other_rules_fails(rules: GovernanceRules, result: AveragedReplay) -> None:
    other = replace(_passing(result), rules_sha256="0" * 64)
    item = rb.replay_evidence(other, rules)
    assert item.status == "failing"
    assert "the replay was run for other rules" in item.lines


def test_reduced_replay_runs_fail(rules: GovernanceRules, result: AveragedReplay) -> None:
    item = rb.replay_evidence(replace(_passing(result), runs=5), rules)
    assert item.status == "failing"
    assert "the replay ran 5 runs, the rules require 100" in item.lines


def test_rulebook_every_leaf_has_text() -> None:
    documented = {path for source, path in _shipped() if source == "governance"}
    texts = {rule.path for rule in rb.RULES if rule.source == "governance"}
    new = {p for p in documented if p.startswith(("regime_cells.", "models."))}
    assert len(new) == 2 + 9 + 11 and new <= texts
    assert all("6.6" in r.rationale for r in rb.RULES if r.path in new)


def test_rulebook_needs_three_items(
    rules: GovernanceRules, gate: GateConfig, result: AveragedReplay, tmp_path: Path
) -> None:
    path, calibrated = _calibration_file(tmp_path, gate)
    items = [
        _calibration(path, calibrated),
        rb.replay_evidence(_passing(result), rules),
        _adoption(rules),
    ]
    for missing in range(3):
        two = items[:missing] + items[missing + 1 :]
        assert "evidence_complete: false" in _render(rules, calibrated, two, path.name)


def test_adoption_evidence_for_other_rules_fails(rules: GovernanceRules) -> None:
    item = _adoption(rules, rules_sha256="0" * 64)
    assert (item.name, item.status) == ("model_adoption_calibration", "failing")
    assert "the adoption calibration was run for other rules" in item.lines


@pytest.mark.parametrize(
    ("changes", "line"),
    [
        ({"runs": 5}, "the adoption calibration ran 5 runs, the rules require 100"),
        ({"null_adoptions": 6}, "null adoptions 6 > 5"),  # recomputed, not trusted
        ({"power_adoptions": 79}, "power adoptions 79 < 80"),
        ({"passed": False}, "the adoption calibration did not pass"),
    ],
)
def test_adoption_evidence_fails(
    rules: GovernanceRules, changes: dict[str, Any], line: str
) -> None:
    item = _adoption(rules, **changes)
    assert item.status == "failing" and line in item.lines


def test_shipped_rules_adoption_evidence_passes(
    rules: GovernanceRules, adopted: ad.AdoptionCalibration
) -> None:
    item = rb.adoption_evidence(adopted, rules)
    assert item.status == "passing"


def test_rulebook_without_model_sections(rules: GovernanceRules, gate: GateConfig) -> None:
    old = rules.model_copy(update={"regime_cells": None, "models": None})
    text = _render(old, gate, [], None)
    assert "## Models (6.6)" in text and "(`governance.models.folds`)" not in text


def test_rules_edit_makes_rulebook_stale(
    rules: GovernanceRules, gate: GateConfig, result: AveragedReplay
) -> None:
    edited = rules.model_copy(update={"screen": rules.screen.model_copy(update={"min_trades": 31})})
    before = _render(rules, gate, [rb.replay_evidence(result, rules)], None)
    after = _render(edited, gate, [rb.replay_evidence(result, edited)], None)
    assert after != before
    assert "the replay was run for other rules" in after


def test_generate_reads_config_and_replays(
    result: AveragedReplay, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rb, "averaged_replay", lambda rules: result)
    text, complete = rb.generate(ROOT / "config", None)
    assert complete is False
    assert "calibration_file: none" in text
    assert "mean decaying runs suspended in time: 81.46 of 100" in text
