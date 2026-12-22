"""Owner commands: the kill switch, forced demotion and release. They reduce risk (or hand a
strategy back to the rules), work signed or not, and never change a limit."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from trading_system.config.risk import load_risk_config
from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.governance import (
    REFERENCE_ENGINE,
    GovernanceEvidence,
    StrategyTransition,
    trades_digest,
)
from trading_system.domain.intelligence import StrategyDefinition, revise
from trading_system.evidence.calibration import set_hash_line
from trading_system.evidence.gate import load_gate
from trading_system.evidence.trials import spec_hash
from trading_system.governance import owner
from trading_system.governance import rules as gr
from trading_system.governance.states import RuleStamp, TransitionRefused, apply_transition
from trading_system.integrations.freqtrade.guard import load_allowlist
from trading_system.ops import governance as gov
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.risk import controls
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
KEY = "trend-pullback"
ITEM = load_registry(ROOT / "config/strategies")[KEY]
SPEC = spec_hash(
    KEY, ITEM.definition.version, ITEM.config_version.config_hash, ITEM.definition.code_hash
)
T0 = datetime(2026, 12, 11, 12, tzinfo=UTC)
H = timedelta(hours=1)
ALLOW = load_allowlist(ROOT / "config/freqtrade/pairs.json")
STRESS = {"stress_fee_multiplier": 2.0, "stress_slippage_multiplier": 3.0}  # gate.yaml
STAMP = RuleStamp(rules_sha256=None, rules_signed=False, gate_thresholds_sha256=None)
_PATH = {
    StrategyStatus.DRAFT: (),
    StrategyStatus.SCREENED: (StrategyStatus.SCREENED,),
    StrategyStatus.CONFIRMED: (StrategyStatus.SCREENED, StrategyStatus.CONFIRMED),
    StrategyStatus.PAPER: (
        StrategyStatus.SCREENED,
        StrategyStatus.CONFIRMED,
        StrategyStatus.PAPER,
    ),
}


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    yield Ledger(engine)
    engine.dispose()


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    cfg = tmp_path / "config"
    shutil.copytree(ROOT / "config", cfg)
    return cfg


def current(ledger: Ledger) -> StrategyDefinition:
    row = ledger.latest(StrategyDefinition, strategy_key=KEY)
    assert row is not None
    return row


def move(
    ledger: Ledger, to: StrategyStatus, at: datetime, trigger: str = "rules"
) -> StrategyDefinition:
    row, _ = apply_transition(
        ledger,
        current(ledger),
        to,
        trigger=trigger,  # type: ignore[arg-type]
        rule="test.move",
        reason="test",
        evidence={},
        stamp=STAMP,
        event_kind="strategy.advanced",
        now=at,
    )
    return row


def seed(ledger: Ledger, status: StrategyStatus = StrategyStatus.PAPER) -> StrategyDefinition:
    cv = ledger.record(ITEM.config_version.model_copy(update={"recorded_at": T0}))
    ledger.record(
        ITEM.definition.model_copy(update={"recorded_at": T0, "config_version_id": cv.id})
    )
    for step, to in enumerate(_PATH[status], start=1):
        move(ledger, to, T0 + timedelta(seconds=step))
    return current(ledger)


def demote(ledger: Ledger, to: str, at: datetime, reason: str = "owner says stop") -> Any:
    return owner.demote(ledger, KEY, to, reason, at, STAMP)  # type: ignore[arg-type]


def open_promotion(config_dir: Path, ledger: Ledger) -> None:
    """Sign the tmp gate and rules, as only the owner can on the real files."""
    risk = load_risk_config(config_dir / "risk/provisional.yaml")
    gate_path = config_dir / "intelligence/gate.yaml"
    gate = load_gate(gate_path)
    key = gate.calibration_key(risk.max_drawdown, risk.risk_per_trade)
    set_hash_line(gate_path, "calibration_sha256", key)
    set_hash_line(gate_path, "approved_sha256", gate.thresholds_sha256())
    path = config_dir / "intelligence/governance.yaml"
    rules = gr.load_rules(path)
    set_hash_line(path, "approved_sha256", rules.rules_sha256(), fields=("approved_sha256",))
    payload = gr.signed_payload(rules) | {"gate_thresholds_sha256": gate.thresholds_sha256()}
    ledger.record(SystemEvent(recorded_at=T0 - H, kind=gr.SIGNED, payload=payload))


def evidence(ledger: Ledger, kind: str, start: datetime, n: int) -> None:
    """+2, +2, -1 R repeating: a passing forward test."""
    trades = [
        {
            "pair": "BTC/USDT",
            "closed": (start + (i + 1) * timedelta(days=28) / n).isoformat(),
            "r": -1.0 if i % 3 == 2 else 2.0,
        }
        for i in range(n)
    ]
    ledger.record(
        GovernanceEvidence(
            recorded_at=start + timedelta(days=30),
            kind=kind,  # type: ignore[arg-type]
            spec_hash=SPEC,
            strategy_key=KEY,
            version=ITEM.definition.version,
            data_from=start,
            data_to=start + timedelta(days=29),
            # as research records them: gate.yaml's stress multipliers on the forward test,
            # the current engine over the full allowlist (final review F3)
            costs=STRESS if kind == "forward_test" else {},
            pairs=ALLOW,
            trades=trades,
            trades_sha256=trades_digest(trades),
            engine_version=REFERENCE_ENGINE,
        )
    )


def run_job(ledger: Ledger, config_dir: Path, at: datetime) -> gov.GovernanceRun:
    paths = gov.GovernancePaths(config_dir, config_dir.parent / "reports")
    return gov.run_once(ledger, [KEY], paths, at)


def passing_forward_test(ledger: Ledger, config_dir: Path, since: datetime) -> None:
    """Promotion open, a usable reference and a passing forward test since ``since``."""
    open_promotion(config_dir, ledger)
    evidence(ledger, "one_slot_reference", T0 - timedelta(days=200), 90)
    evidence(ledger, "forward_test", since, 60)


# --- kill switch ---------------------------------------------------------------------------


def test_kill_switch_is_the_emergency_stop(ledger: Ledger, config_dir: Path) -> None:
    event = owner.kill_switch(ledger, True, "halt", T0)
    assert event.kind == controls.STOP_SET and controls.emergency_stop_active(ledger)
    assert "kill switch is on" in run_job(ledger, config_dir, T0 + H).frozen
    assert owner.kill_switch(ledger, False, "resume", T0 + H).kind == controls.STOP_CLEARED
    assert not controls.emergency_stop_active(ledger)
    with pytest.raises(controls.ControlError):
        owner.kill_switch(ledger, True, "  ", T0 + 2 * H)


def test_kill_switch_changes_no_limit(ledger: Ledger) -> None:
    path = ROOT / "config/risk/provisional.yaml"
    before, limits = path.read_bytes(), load_risk_config(path)
    owner.kill_switch(ledger, True, "halt", T0)
    assert path.read_bytes() == before and load_risk_config(path) == limits


# --- forced demotion -----------------------------------------------------------------------


def test_demote_works_unsigned_and_with_kill_switch(ledger: Ledger) -> None:
    seed(ledger)
    owner.kill_switch(ledger, True, "halt", T0 + H)
    change = demote(ledger, "SUSPENDED", T0 + 2 * H)
    assert (change.trigger, change.rule) == ("owner", "owner.suspended")
    assert (change.from_status, change.to_status, change.rules_signed) == (
        StrategyStatus.PAPER,
        StrategyStatus.SUSPENDED,
        False,
    )
    assert current(ledger).status is StrategyStatus.SUSPENDED
    assert ledger.latest_event(["strategy.suspended"]) is not None
    change = demote(ledger, "RETIRED", T0 + 3 * H)
    assert (change.rule, current(ledger).status) == ("owner.retired", StrategyStatus.RETIRED)


@pytest.mark.parametrize(
    "status", [StrategyStatus.DRAFT, StrategyStatus.SCREENED, StrategyStatus.CONFIRMED]
)
def test_demote_suspended_only_from_live(ledger: Ledger, status: StrategyStatus) -> None:
    seed(ledger, status)
    with pytest.raises(TransitionRefused, match="only PAPER or VALIDATED"):
        demote(ledger, "SUSPENDED", T0 + H)
    assert current(ledger).status is status
    assert ledger.latest_event([owner.FORCED]) is None


@pytest.mark.parametrize("to", ["SUSPENDED", "RETIRED"])
def test_demote_refuses_blank_reason_and_unknown_strategy(ledger: Ledger, to: str) -> None:
    with pytest.raises(TransitionRefused, match="unknown strategy"):
        demote(ledger, to, T0)
    seed(ledger)
    for reason, match in (("   ", "reason is required"), ("x" * 501, "500 characters")):
        with pytest.raises(TransitionRefused, match=match):
            demote(ledger, to, T0 + H, reason)
    assert current(ledger).status is StrategyStatus.PAPER


@pytest.mark.parametrize("status", list(_PATH))
def test_retire_any_and_permanent(ledger: Ledger, config_dir: Path, status: StrategyStatus) -> None:
    seed(ledger, status)
    demote(ledger, "RETIRED", T0 + H)
    with pytest.raises(TransitionRefused):
        demote(ledger, "RETIRED", T0 + 2 * H)
    open_promotion(config_dir, ledger)
    assert run_job(ledger, config_dir, T0 + 3 * H).transitions == []
    # the same spec recorded as DRAFT again (code reverted) can never advance
    row = current(ledger)
    ledger.record(revise(row, T0 + 4 * H, enabled=not row.enabled))
    with pytest.raises(TransitionRefused, match="was retired"):
        move(ledger, StrategyStatus.SCREENED, T0 + 5 * H)


# --- owner-forced suspension and release ---------------------------------------------------


def test_owner_forced_suspension_not_auto_reinstated(ledger: Ledger, config_dir: Path) -> None:
    seed(ledger)
    assert not owner.owner_forced(ledger, current(ledger))
    demote(ledger, "SUSPENDED", T0 + H)
    assert owner.owner_forced(ledger, current(ledger))
    passing_forward_test(ledger, config_dir, current(ledger).recorded_at)
    out = run_job(ledger, config_dir, T0 + timedelta(days=31))
    assert out.frozen == [] and out.transitions == []
    assert any("suspended by the owner" in n for n in out.notes)


def test_release_hands_back_to_rules(ledger: Ledger, config_dir: Path) -> None:
    seed(ledger)
    demote(ledger, "SUSPENDED", T0 + H)
    passing_forward_test(ledger, config_dir, current(ledger).recorded_at)
    row = current(ledger)
    event = owner.release(ledger, KEY, "rules may decide", T0 + 2 * H)
    assert event.kind == owner.RELEASED == "governance.released"
    assert event.payload == {"definition_id": str(row.id), "reason": "rules may decide"}
    assert current(ledger) == row and not owner.owner_forced(ledger, row)
    out = run_job(ledger, config_dir, T0 + timedelta(days=31))
    assert [t.rule for t in out.transitions] == ["reinstate.forward"]


def test_release_refused_unless_forced(ledger: Ledger) -> None:
    with pytest.raises(TransitionRefused, match="unknown strategy"):
        owner.release(ledger, KEY, "x", T0)
    seed(ledger)
    with pytest.raises(TransitionRefused, match="owner-forced"):
        owner.release(ledger, KEY, "x", T0 + H)  # PAPER
    move(ledger, StrategyStatus.SUSPENDED, T0 + H)  # by the rules
    with pytest.raises(TransitionRefused, match="owner-forced"):
        owner.release(ledger, KEY, "x", T0 + 2 * H)
    demote(ledger, "SUSPENDED", T0 + 3 * H)
    with pytest.raises(TransitionRefused, match="reason is required"):
        owner.release(ledger, KEY, " ", T0 + 4 * H)
    owner.release(ledger, KEY, "x", T0 + 4 * H)
    with pytest.raises(TransitionRefused, match="owner-forced"):
        owner.release(ledger, KEY, "x", T0 + 5 * H)  # already released
    assert ledger.latest_event([owner.RELEASED]) is not None


def test_force_a_rule_suspension_then_release(ledger: Ledger, config_dir: Path) -> None:
    seed(ledger)
    row = move(ledger, StrategyStatus.SUSPENDED, T0 + H)  # by the rules
    assert not owner.owner_forced(ledger, row)
    passing_forward_test(ledger, config_dir, row.recorded_at)
    before = len(ledger.recorded_since(StrategyTransition, T0))
    event = demote(ledger, "SUSPENDED", T0 + 2 * H, "keep it off")
    assert isinstance(event, SystemEvent) and event.kind == owner.FORCED == "governance.forced"
    assert event.payload == {"definition_id": str(row.id), "reason": "keep it off"}
    assert current(ledger) == row
    assert len(ledger.recorded_since(StrategyTransition, T0)) == before
    assert owner.owner_forced(ledger, row)
    out = run_job(ledger, config_dir, T0 + timedelta(days=31))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.SUSPENDED
    owner.release(ledger, KEY, "ok now", T0 + 3 * H)
    assert not owner.owner_forced(ledger, row)
    out = run_job(ledger, config_dir, T0 + timedelta(days=32))
    assert [t.rule for t in out.transitions] == ["reinstate.forward"]


def test_commands_stay_ordered_when_the_clock_does_not_advance(ledger: Ledger) -> None:
    """Newest wins even if force and release share (or go back in) a clock reading."""
    seed(ledger)
    move(ledger, StrategyStatus.SUSPENDED, T0 + H)
    for _ in range(2):
        demote(ledger, "SUSPENDED", T0)
        assert owner.owner_forced(ledger, current(ledger))
        owner.release(ledger, KEY, "x", T0)
        assert not owner.owner_forced(ledger, current(ledger))


def test_force_refused_when_status_changed_meanwhile(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job reinstates between the owner's read and write: the owner is told, not misled."""
    seed(ledger)
    stale = move(ledger, StrategyStatus.SUSPENDED, T0 + H)
    move(ledger, StrategyStatus.PAPER, T0 + 2 * H)
    real = ledger.latest

    def latest(model: Any, **filters: Any) -> Any:
        return stale if model is StrategyDefinition else real(model, **filters)

    monkeypatch.setattr(ledger, "latest", latest)
    with pytest.raises(TransitionRefused):
        demote(ledger, "SUSPENDED", T0 + 3 * H)
    assert ledger.latest_event([owner.FORCED]) is None


def test_force_during_the_forward_test_blocks_reinstatement(
    ledger: Ledger, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed(ledger)
    row = move(ledger, StrategyStatus.SUSPENDED, T0 + H)
    passing_forward_test(ledger, config_dir, row.recorded_at)
    real = gov.reinstatement_check

    def owner_meanwhile(*args: Any) -> Any:
        demote(ledger, "SUSPENDED", T0 + 2 * H)
        return real(*args)

    monkeypatch.setattr(gov, "reinstatement_check", owner_meanwhile)
    out = run_job(ledger, config_dir, T0 + timedelta(days=31))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.SUSPENDED
