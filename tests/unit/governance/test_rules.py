"""The governance rule set: its hash, the two-part signature and the freeze reasons."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from unsigned import unsigned_intelligence

from trading_system.config.risk import load_risk_config
from trading_system.domain.events import SystemEvent
from trading_system.evidence.gate import GateConfig, load_gate
from trading_system.evidence.regime_cells import CellParams
from trading_system.governance import rules as gr
from trading_system.governance.decisions import risk_rule_sets
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.strategies import promotion

ROOT = Path(__file__).resolve().parents[3]
RULES_YAML = unsigned_intelligence() / "governance.yaml"
GATE_YAML = unsigned_intelligence() / "gate.yaml"
RISK = load_risk_config(ROOT / "config/risk/provisional.yaml")
T0 = datetime(2026, 12, 1, 12, tzinfo=UTC)

NOT_SIGNED = "governance rules not signed (approved_sha256 does not match the current rules)"
NO_EVENT = "no governance.signed ledger event for the current rules"
KILL = "kill switch is on"
GATE_CHANGED = "gate thresholds changed since governance signing"
NO_SECTIONS = "governance rules lack the regime_cells or models section"
GATE_SHA = load_gate(GATE_YAML).thresholds_sha256()


def _shipped() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(RULES_YAML.read_text())
    return data


def _leaves(data: dict[str, Any], prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    for key, value in data.items():
        if isinstance(value, dict):
            yield from _leaves(value, (*prefix, key))
        elif (*prefix, key) != ("approved_sha256",):
            yield (*prefix, key)


def _changed(value: Any) -> Any:
    """Another value that stays inside the field's bounds."""
    if type(value) is int:
        return value + 1
    moved = Decimal(value) + Decimal("0.01")
    return str(moved if moved != 1 else Decimal(value) - Decimal("0.01"))


def _file(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "governance.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    yield Ledger(engine)
    engine.dispose()


def _sign_event(
    ledger: Ledger,
    rules: gr.GovernanceRules,
    at: datetime = T0,
    *,
    digest: str | None = None,
    gate_sha: str | None = GATE_SHA,
) -> None:
    payload = gr.signed_payload(rules)
    if gate_sha is not None:
        payload["gate_thresholds_sha256"] = gate_sha
    if digest is not None:
        payload["rules_sha256"] = digest
    ledger.record(SystemEvent(recorded_at=at, kind=gr.SIGNED, payload=payload))


def _unapproved(rules: gr.GovernanceRules) -> gr.GovernanceRules:
    """As a snapshot holds them: without approved_sha256."""
    return rules.model_copy(update={"approved_sha256": None})


def _approved(tmp_path: Path) -> tuple[Path, gr.GovernanceRules]:
    """A test-only copy whose approved_sha256 matches its values."""
    data = _shipped()
    data["approved_sha256"] = gr.GovernanceRules.model_validate(data).rules_sha256()
    path = _file(tmp_path, data)
    return path, gr.load_rules(path)


def test_shipped_signature_is_absent_or_current() -> None:
    """A changed rule never ships under the old signature."""
    rules = gr.load_rules(ROOT / "config/intelligence/governance.yaml")
    assert rules.approved_sha256 in (None, rules.rules_sha256())


def test_shipped_rules_load() -> None:
    rules = gr.load_rules(ROOT / "config/intelligence/governance.yaml")
    assert rules.screen.min_trades == 30
    assert rules.suspension.min_dry_run_trades == 20
    assert rules.suspension.method == "cusum"
    assert rules.suspension.bar_r == Decimal("0")
    assert rules.suspension.threshold_sd == Decimal("15.5")
    assert rules.suspension.min_reference_trades == 30
    assert rules.reinstatement.lower_bound_confidence == Decimal("0.80")
    assert rules.retirement.max_suspended_days == 90
    assert rules.replay.max_false_suspensions == 10
    assert len(rules.rules_sha256()) == 64


# suspension.method has a single allowed value; its own test below covers it
@pytest.mark.parametrize(
    "leaf", [x for x in _leaves(_shipped()) if x != ("suspension", "method")], ids=".".join
)
def test_every_value_is_in_the_hash(leaf: tuple[str, ...]) -> None:
    data = _shipped()
    before = gr.GovernanceRules.model_validate(data).rules_sha256()
    changed = copy.deepcopy(data)
    block = changed
    for key in leaf[:-1]:
        block = block[key]
    block[leaf[-1]] = _changed(block[leaf[-1]])
    assert gr.GovernanceRules.model_validate(changed).rules_sha256() != before


def test_approved_line_is_not_in_the_hash() -> None:
    data = _shipped()
    before = gr.GovernanceRules.model_validate(data).rules_sha256()
    data["approved_sha256"] = "a" * 64
    assert gr.GovernanceRules.model_validate(data).rules_sha256() == before


def test_comment_only_edit_keeps_hash(tmp_path: Path) -> None:
    path = tmp_path / "governance.yaml"
    path.write_text("# another comment\n" + RULES_YAML.read_text() + "# and one at the end\n")
    assert gr.load_rules(path).rules_sha256() == gr.load_rules(RULES_YAML).rules_sha256()


def test_suspension_method_is_in_the_hash() -> None:
    data = _shipped()
    before = gr.snapshot_sha256(data, gr.GOVERNANCE_CODE_VERSION)
    data["suspension"]["method"] = "percentile"
    assert gr.snapshot_sha256(data, gr.GOVERNANCE_CODE_VERSION) != before
    with pytest.raises(ValidationError):
        gr.GovernanceRules.model_validate(data)


def test_code_version_13_0() -> None:
    assert gr.GOVERNANCE_CODE_VERSION == "13.0"


def _percentile_suspension() -> dict[str, Any]:
    """The suspension block as signed under 12.0 (D-82 replaced it)."""
    return {"min_dry_run_trades": 20, "percentile": "0.05", "bootstrap_samples": 10000, "seed": 0}


def test_12_0_snapshot_fails_closed(ledger: Ledger) -> None:
    """A rule set signed with the percentile suspension rule cannot be evaluated any more: no
    rule set at all, so the job suspends every PAPER strategy (suspend.rules_unusable)."""
    old = _shipped()
    del old["approved_sha256"]
    old["suspension"] = _percentile_suspension()
    payload = {
        "rules": old,
        "governance_code_version": "12.0",
        "rules_sha256": gr.snapshot_sha256(old, "12.0"),
        "gate_thresholds_sha256": GATE_SHA,
    }
    ledger.record(SystemEvent(recorded_at=T0, kind=gr.SIGNED, payload=payload))
    state = gr.rule_state(RULES_YAML, ledger)
    assert state.current is not None  # the file itself is fine
    assert state.snapshot_unusable and state.signed_snapshot is None and not state.signed
    assert risk_rule_sets(state) == []


def test_shipped_rules_have_cells_and_models() -> None:
    rules = gr.load_rules(RULES_YAML)
    cells, models = rules.regime_cells, rules.models
    assert cells is not None and models is not None
    assert cells.params() == CellParams(Decimal("0.95"), 30)
    assert (models.folds, models.min_folds_improved, models.embargo_hours) == (4, 3, 168)
    assert (models.min_fold_trades, models.lower_bound_confidence) == (30, Decimal("0.80"))
    assert (models.bootstrap_samples, models.seed, models.max_ladders_per_window) == (2000, 0, 1)
    assert models.pooled_confidence == Decimal("0.99")  # owner decision D-92
    target = models.calibration
    assert (target.runs, target.seed, target.trades_per_fold) == (100, 0, 150)
    assert (target.weeks_per_fold, target.win_r, target.loss_r) == (13, Decimal(2), Decimal(-1))
    assert target.planted_edge_r == Decimal("0.3")
    assert target.planted_accuracy == Decimal("0.8")
    assert target.keep_share == Decimal("0.5")
    assert (target.max_null_adoptions, target.min_power_adoptions) == (5, 80)


def test_new_values_in_hash() -> None:
    leaves = {leaf[0] for leaf in _leaves(_shipped())}
    assert {"regime_cells", "models"} <= leaves  # test_every_value_is_in_the_hash covers each


def _without_new_sections() -> dict[str, Any]:
    data = _shipped()
    del data["regime_cells"], data["models"]
    return data


def test_snapshot_without_new_sections_still_validates(tmp_path: Path, ledger: Ledger) -> None:
    """A rule set signed under 11.0 keeps suspending and retiring."""
    old = _without_new_sections()
    del old["approved_sha256"]
    payload = {
        "rules": old,
        "governance_code_version": "11.0",
        "rules_sha256": gr.snapshot_sha256(old, "11.0"),
        "gate_thresholds_sha256": GATE_SHA,
    }
    ledger.record(SystemEvent(recorded_at=T0, kind=gr.SIGNED, payload=payload))
    state = gr.rule_state(RULES_YAML, ledger)
    assert not state.snapshot_unusable and not state.signed
    snapshot = state.signed_snapshot
    assert snapshot is not None and snapshot.regime_cells is None and snapshot.models is None
    assert snapshot in risk_rule_sets(state)


@pytest.mark.parametrize("section", ["regime_cells", "models"])
def test_missing_section_freezes(tmp_path: Path, ledger: Ledger, section: str) -> None:
    data = _shipped()
    del data[section]
    data["approved_sha256"] = gr.GovernanceRules.model_validate(data).rules_sha256()
    path = _file(tmp_path, data)
    _sign_event(ledger, gr.load_rules(path))
    state = gr.rule_state(path, ledger)
    args = (state, _signed_gate(), RISK.max_drawdown, RISK.risk_per_trade, False)
    assert gr.freeze_reasons(*args) == [NO_SECTIONS]


@pytest.mark.parametrize(
    ("block", "key", "value"),
    [
        (("regime_cells",), "confidence", "1"),
        (("regime_cells",), "confidence", "0.49"),
        (("regime_cells",), "min_cell_trades", 1),
        (("models",), "min_folds_improved", 0),
        (("models",), "min_folds_improved", 5),
        (("models",), "extra", 1),
        (("models",), "pooled_confidence", "0.49"),
        (("models",), "pooled_confidence", "1"),
        (("models", "calibration"), "win_r", "0"),
        (("models", "calibration"), "loss_r", "0"),
        (("models", "calibration"), "keep_share", "0"),
        (("models", "calibration"), "keep_share", "1"),
        (("models", "calibration"), "planted_accuracy", "0.5"),
        (("models", "calibration"), "planted_accuracy", "1.01"),
        (("models", "calibration"), "planted_edge_r", "1"),
    ],
)
def test_new_bounds_refused(block: tuple[str, ...], key: str, value: Any) -> None:
    data = _shipped()
    node = data
    for name in block:
        node = node[name]
    node[key] = value
    with pytest.raises(ValidationError):
        gr.GovernanceRules.model_validate(data)


def test_code_version_in_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    rules = gr.load_rules(RULES_YAML)
    before = rules.rules_sha256()
    monkeypatch.setattr(gr, "GOVERNANCE_CODE_VERSION", "12.2")
    assert rules.rules_sha256() != before


@pytest.mark.parametrize(
    ("block", "key", "value"),
    [
        ("suspension", "threshold_sd", "0"),
        ("suspension", "threshold_sd", "-1"),
        ("suspension", "threshold_sd", "NaN"),
        ("suspension", "bar_r", "Infinity"),
        ("suspension", "threshold_sd", "100.0001"),
        ("suspension", "threshold_sd", "1000"),
        ("suspension", "bar_r", "-1.0001"),
        ("suspension", "bar_r", "1.0001"),
        ("suspension", "method", "percentile"),
        ("suspension", "min_reference_trades", 1),
        ("suspension", "min_reference_trades", True),
        ("suspension", "percentile", "0.05"),
        ("suspension", "min_dry_run_trades", 0),
        ("suspension", "min_dry_run_trades", True),
        ("reinstatement", "lower_bound_confidence", "0.49"),
        ("reinstatement", "lower_bound_confidence", "1"),
        ("screen", "min_trades", 0),
        ("replay", "loss_r", "0"),
        ("replay", "win_r", "0"),
        ("replay", "reference_edge_r", "2"),
        ("replay", "reference_edge_r", "-1"),
        ("replay", "extra", 1),
    ],
)
def test_bounds_refused(block: str, key: str, value: Any) -> None:
    data = _shipped()
    data[block][key] = value
    with pytest.raises(ValidationError):
        gr.GovernanceRules.model_validate(data)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("threshold_sd", "100"),
        ("threshold_sd", "0.0001"),
        ("bar_r", "-1"),
        ("bar_r", "1"),
    ],
)
def test_suspension_bounds_inclusive(key: str, value: str) -> None:
    """threshold_sd in (0, 100] and bar_r in [-1, 1]: the edges themselves are accepted."""
    data = _shipped()
    data["suspension"][key] = value
    assert getattr(gr.GovernanceRules.model_validate(data).suspension, key) == Decimal(value)


def test_signed_needs_matching_file_and_ledger_event(tmp_path: Path, ledger: Ledger) -> None:
    path, rules = _approved(tmp_path)
    state = gr.rule_state(path, ledger)  # file hash only
    assert not state.signed and state.signed_snapshot is None and state.error is None

    _sign_event(ledger, rules)
    both = gr.rule_state(path, ledger)
    assert both.signed and both.current == rules and both.signed_snapshot == _unapproved(rules)

    _file(tmp_path, _shipped())  # event only
    assert not gr.rule_state(path, ledger).signed

    data = _shipped()
    data["screen"]["min_trades"] = 31
    other = gr.GovernanceRules.model_validate(data)
    _approved(tmp_path)
    _sign_event(ledger, other, T0 + timedelta(seconds=1))  # newest event: another hash
    state = gr.rule_state(path, ledger)
    assert not state.signed and state.signed_snapshot == other


def test_signed_payload_format() -> None:
    rules = gr.load_rules(RULES_YAML)
    payload = gr.signed_payload(rules)
    assert set(payload) == {"rules_sha256", "governance_code_version", "rules"}
    assert payload["governance_code_version"] == gr.GOVERNANCE_CODE_VERSION
    assert "approved_sha256" not in payload["rules"]
    assert payload["rules_sha256"] == rules.rules_sha256()
    assert gr.snapshot_sha256(payload["rules"], "13.0") == rules.rules_sha256()


def test_snapshot_survives_code_upgrade(
    tmp_path: Path, ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, rules = _approved(tmp_path)
    _sign_event(ledger, rules)
    monkeypatch.setattr(gr, "GOVERNANCE_CODE_VERSION", "12.2")

    # unchanged values, but the signature is for the old code
    state = gr.rule_state(path, ledger)
    assert not state.signed and not state.snapshot_unusable
    assert _reasons(state)[:-1] == [NOT_SIGNED, NO_EVENT]
    # writing the new hash into the file does not replace the signed event
    _approved(tmp_path)
    state = gr.rule_state(path, ledger)
    assert not state.signed and _reasons(state)[:-1] == [NO_EVENT]

    loosened = _shipped()
    loosened["suspension"]["min_dry_run_trades"] = 500
    _file(tmp_path, loosened)
    state = gr.rule_state(path, ledger)
    assert not state.signed and not state.snapshot_unusable
    assert state.signed_snapshot == _unapproved(rules)
    assert state.signed_snapshot.suspension.min_dry_run_trades == 20


@pytest.mark.parametrize(
    "damage", ["tampered", "no_version", "not_a_dict", "missing_field", "no_hash"]
)
def test_unusable_snapshot(tmp_path: Path, ledger: Ledger, damage: str) -> None:
    path, rules = _approved(tmp_path)
    payload = gr.signed_payload(rules) | {"gate_thresholds_sha256": GATE_SHA}
    if damage == "tampered":
        payload["rules"]["suspension"]["min_dry_run_trades"] = 500
    elif damage == "no_version":
        del payload["governance_code_version"]
    elif damage == "not_a_dict":
        payload["rules"] = None
    elif damage == "missing_field":  # intact, but the current models require more
        del payload["rules"]["suspension"]["threshold_sd"]
        payload["rules_sha256"] = gr.snapshot_sha256(payload["rules"], "13.0")
    else:
        del payload["rules_sha256"]
    ledger.record(SystemEvent(recorded_at=T0, kind=gr.SIGNED, payload=payload))
    state = gr.rule_state(path, ledger)
    assert state.signed_snapshot is None and state.snapshot_unusable and not state.signed
    assert _reasons(state)[-2] == gr.UNUSABLE_SNAPSHOT  # after the signature reasons, before gate


def test_damaged_snapshot_is_not_signed(tmp_path: Path, ledger: Ledger) -> None:
    """File and event both carry the current hash; only the stored rules are damaged."""
    path, rules = _approved(tmp_path)
    payload = gr.signed_payload(rules) | {"gate_thresholds_sha256": GATE_SHA}
    payload["rules"]["screen"]["min_trades"] = 1
    ledger.record(SystemEvent(recorded_at=T0, kind=gr.SIGNED, payload=payload))
    state = gr.rule_state(path, ledger)
    assert not state.signed
    assert _reasons(state) == ["last signed rules unusable: re-sign required", promotion.UNSIGNED]


def _reasons(state: gr.RuleState, *, kill: bool = False) -> list[str]:
    gate = load_gate(GATE_YAML)
    return gr.freeze_reasons(state, gate, RISK.max_drawdown, RISK.risk_per_trade, kill)


def test_freeze_reasons_today(ledger: Ledger) -> None:
    state = gr.rule_state(RULES_YAML, ledger)
    assert not state.snapshot_unusable  # nothing was ever signed
    assert _reasons(state) == [NOT_SIGNED, NO_EVENT, promotion.UNSIGNED]
    assert not gr.promotion_open(
        state, load_gate(GATE_YAML), RISK.max_drawdown, RISK.risk_per_trade, False
    )


def test_kill_switch_freezes(tmp_path: Path, ledger: Ledger) -> None:
    path, rules = _approved(tmp_path)
    _sign_event(ledger, rules)
    state = gr.rule_state(path, ledger)
    gate = load_gate(GATE_YAML)
    signed_gate = gate.model_copy(
        update={
            "approved_sha256": gate.thresholds_sha256(),
            "calibration_sha256": gate.calibration_key(RISK.max_drawdown, RISK.risk_per_trade),
        }
    )
    args = (state, signed_gate, RISK.max_drawdown, RISK.risk_per_trade)
    assert gr.freeze_reasons(*args, False) == [] and gr.promotion_open(*args, False)
    assert gr.freeze_reasons(*args, True) == [KILL] and not gr.promotion_open(*args, True)


def test_unsigned_states_name_the_missing_half(tmp_path: Path, ledger: Ledger) -> None:
    path, rules = _approved(tmp_path)
    assert _reasons(gr.rule_state(path, ledger))[:-1] == [NO_EVENT]
    _sign_event(ledger, rules)
    _file(tmp_path, _shipped())
    assert _reasons(gr.rule_state(path, ledger))[:-1] == [NOT_SIGNED]


@pytest.mark.parametrize("content", [None, "", "screen: [", "screen: {min_trades: 30}\n"])
def test_unreadable_rules_reason(tmp_path: Path, ledger: Ledger, content: str | None) -> None:
    path, rules = _approved(tmp_path)
    _sign_event(ledger, rules)
    if content is None:
        path.unlink()
    else:
        path.write_text(content)
    state = gr.rule_state(path, ledger)
    assert state.current is None and state.error and not state.signed
    assert state.signed_snapshot == _unapproved(rules)  # still there for suspension
    assert _reasons(state)[0] == f"governance rules unusable: {state.error}"
    assert _reasons(state)[1:] == [promotion.UNSIGNED]
    assert gr.stamp(state, None).rules_sha256 is None


def test_stamp(ledger: Ledger) -> None:
    state = gr.rule_state(RULES_YAML, ledger)
    gate = load_gate(GATE_YAML)
    stamp = gr.stamp(state, gate)
    assert stamp.rules_sha256 == gr.load_rules(RULES_YAML).rules_sha256()
    assert stamp.rules_signed is False
    assert stamp.gate_thresholds_sha256 == gate.thresholds_sha256()
    assert gr.stamp(state, None).gate_thresholds_sha256 is None


def test_no_gate_freezes(tmp_path: Path, ledger: Ledger) -> None:
    path, rules = _approved(tmp_path)
    _sign_event(ledger, rules)
    state = gr.rule_state(path, ledger)
    reasons = gr.freeze_reasons(state, None, Decimal("0.05"), Decimal("0.0025"), False)
    assert reasons == [promotion.UNSIGNED]


def _signed_gate() -> GateConfig:
    gate = load_gate(GATE_YAML)
    return gate.model_copy(
        update={
            "approved_sha256": gate.thresholds_sha256(),
            "calibration_sha256": gate.calibration_key(RISK.max_drawdown, RISK.risk_per_trade),
        }
    )


@pytest.mark.parametrize("gate_sha", ["0" * 64, None], ids=["changed", "not_recorded"])
def test_gate_thresholds_change_freezes_promotion_only(
    tmp_path: Path, ledger: Ledger, gate_sha: str | None
) -> None:
    path, rules = _approved(tmp_path)
    _sign_event(ledger, rules, gate_sha=gate_sha)
    state = gr.rule_state(path, ledger)
    args = (state, _signed_gate(), RISK.max_drawdown, RISK.risk_per_trade, False)
    assert gr.freeze_reasons(*args) == [GATE_CHANGED]
    assert not gr.promotion_open(*args)
    # suspension and retirement are untouched: the signature and its snapshot stay usable
    assert state.signed and not state.snapshot_unusable
    assert risk_rule_sets(state) == [rules]


def test_unchanged_gate_thresholds_do_not_freeze(tmp_path: Path, ledger: Ledger) -> None:
    path, rules = _approved(tmp_path)
    _sign_event(ledger, rules)
    state = gr.rule_state(path, ledger)
    args = (state, _signed_gate(), RISK.max_drawdown, RISK.risk_per_trade, False)
    assert gr.freeze_reasons(*args) == []
