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

from trading_system.config.risk import load_risk_config
from trading_system.domain.events import SystemEvent
from trading_system.evidence.gate import load_gate
from trading_system.governance import rules as gr
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.strategies import promotion

ROOT = Path(__file__).resolve().parents[3]
RULES_YAML = ROOT / "config/intelligence/governance.yaml"
GATE_YAML = ROOT / "config/intelligence/gate.yaml"
RISK = load_risk_config(ROOT / "config/risk/provisional.yaml")
T0 = datetime(2026, 12, 1, 12, tzinfo=UTC)

NOT_SIGNED = "governance rules not signed (approved_sha256 does not match the current rules)"
NO_EVENT = "no governance.signed ledger event for the current rules"
KILL = "kill switch is on"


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
    return str(Decimal(value) + Decimal("0.01"))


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
) -> None:
    payload = {
        "rules_sha256": digest or rules.rules_sha256(),
        "rules": rules.model_dump(mode="json"),
    }
    ledger.record(SystemEvent(recorded_at=at, kind=gr.SIGNED, payload=payload))


def _approved(tmp_path: Path) -> tuple[Path, gr.GovernanceRules]:
    """A test-only copy whose approved_sha256 matches its values."""
    data = _shipped()
    data["approved_sha256"] = gr.GovernanceRules.model_validate(data).rules_sha256()
    path = _file(tmp_path, data)
    return path, gr.load_rules(path)


def test_shipped_rules_load_and_are_unsigned() -> None:
    rules = gr.load_rules(RULES_YAML)
    assert rules.approved_sha256 is None
    assert rules.screen.min_trades == 30
    assert rules.suspension.min_dry_run_trades == 20
    assert rules.suspension.percentile == Decimal("0.05")
    assert rules.reinstatement.lower_bound_confidence == Decimal("0.80")
    assert rules.retirement.max_suspended_days == 90
    assert rules.replay.max_false_suspensions == 10
    assert len(rules.rules_sha256()) == 64


@pytest.mark.parametrize("leaf", list(_leaves(_shipped())), ids=".".join)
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


def test_code_version_in_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    rules = gr.load_rules(RULES_YAML)
    assert gr.GOVERNANCE_CODE_VERSION == "11.0"
    before = rules.rules_sha256()
    monkeypatch.setattr(gr, "GOVERNANCE_CODE_VERSION", "11.1")
    assert rules.rules_sha256() != before


@pytest.mark.parametrize(
    ("block", "key", "value"),
    [
        ("suspension", "percentile", "0"),
        ("suspension", "percentile", "0.6"),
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


def test_signed_needs_matching_file_and_ledger_event(tmp_path: Path, ledger: Ledger) -> None:
    path, rules = _approved(tmp_path)
    state = gr.rule_state(path, ledger)  # file hash only
    assert not state.signed and state.signed_snapshot is None and state.error is None

    _sign_event(ledger, rules)
    both = gr.rule_state(path, ledger)
    assert both.signed and both.current == rules and both.signed_snapshot == rules

    _file(tmp_path, _shipped())  # event only
    assert not gr.rule_state(path, ledger).signed

    data = _shipped()
    data["screen"]["min_trades"] = 31
    other = gr.GovernanceRules.model_validate(data)
    _approved(tmp_path)
    _sign_event(ledger, other, T0 + timedelta(seconds=1))  # newest event: another hash
    state = gr.rule_state(path, ledger)
    assert not state.signed and state.signed_snapshot == other


@pytest.mark.parametrize("tamper", ["value", "shape"])
def test_tampered_snapshot_ignored(tmp_path: Path, ledger: Ledger, tamper: str) -> None:
    path, rules = _approved(tmp_path)
    stored = rules.model_dump(mode="json")
    if tamper == "value":
        stored["suspension"]["min_dry_run_trades"] = 500
    else:
        del stored["suspension"]
    ledger.record(
        SystemEvent(
            recorded_at=T0,
            kind=gr.SIGNED,
            payload={"rules_sha256": rules.rules_sha256(), "rules": stored},
        )
    )
    assert gr.rule_state(path, ledger).signed_snapshot is None


def _reasons(state: gr.RuleState, *, kill: bool = False) -> list[str]:
    gate = load_gate(GATE_YAML)
    return gr.freeze_reasons(state, gate, RISK.max_drawdown, RISK.risk_per_trade, kill)


def test_freeze_reasons_today(ledger: Ledger) -> None:
    state = gr.rule_state(RULES_YAML, ledger)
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
    assert state.signed_snapshot == rules  # still there for suspension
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
