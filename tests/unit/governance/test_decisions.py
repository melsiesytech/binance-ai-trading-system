"""The pure decision rules: screen, confirm, suspend, reinstate, retire."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trading_system.domain.research import ParityCheck, ResearchTrial
from trading_system.evidence.gate import load_gate
from trading_system.evidence.stats import TradeR
from trading_system.governance import decisions as gd
from trading_system.governance import rules as gr

ROOT = Path(__file__).resolve().parents[3]
RULES = gr.load_rules(ROOT / "config/intelligence/governance.yaml")
PARITY = load_gate(ROOT / "config/intelligence/gate.yaml").parity
T0 = datetime(2026, 12, 1, 12, tzinfo=UTC)
SHA = "a" * 64
REFERENCE = [1.0] * 50 + [-1.0] * 50


def _suspension(**update: Any) -> gr.SuspensionRule:
    return RULES.suspension.model_copy(update=update)


def _reinstatement(**update: Any) -> gr.ReinstatementRule:
    return RULES.reinstatement.model_copy(update=update)


def _forward(rs: list[float]) -> list[TradeR]:
    return [TradeR("BTC/USDT", T0 + timedelta(days=3 * i), r) for i, r in enumerate(rs)]


def _parity(**metrics: Any) -> ParityCheck:
    base: dict[str, Any] = {
        "screener_trades": 100,
        "freqtrade_trades": 100,
        "matched": 100,
        "match_share": 1.0,
        "expectancy_screener_r": 0.2,
        "expectancy_freqtrade_r": 0.2,
        "expectancy_diff_r": 0.0,
    }
    return _check(base | metrics)


def _check(metrics: dict[str, Any], passed: bool = True) -> ParityCheck:
    return ParityCheck(
        recorded_at=T0,
        spec_hash=SHA,
        strategy_key="trend",
        version="1.0.0",
        data_from=T0 - timedelta(days=30),
        data_to=T0,
        passed=passed,
        metrics=metrics,
        report_path="parity.json",
        report_sha256=SHA,
    )


def _trial(engine: str, metrics: dict[str, Any]) -> ResearchTrial:
    return ResearchTrial(
        recorded_at=T0,
        spec_hash=SHA,
        strategy_key="trend",
        version="1.0.0",
        config_hash=SHA,
        family="trend",
        data_from=T0 - timedelta(days=30),
        data_to=T0,
        engine=engine,
        selecting=True,
        metrics=metrics,
    )


def _suspend(
    dry: list[float],
    reference: list[float] | None = REFERENCE,
    parity: ParityCheck | None = None,
    rules: list[gr.SuspensionRule] | None = None,
) -> list[gd.Check]:
    rule_sets = [RULES.suspension] if rules is None else rules
    return gd.suspension_checks(dry, reference, parity, rule_sets, PARITY)


def test_reference_percentile_known_values() -> None:
    p5 = gd.reference_percentile(REFERENCE, 100, Decimal("0.05"), 20_000, 0)
    assert p5 == pytest.approx(-0.165, abs=0.02)
    assert p5 == gd.reference_percentile(REFERENCE, 100, Decimal("0.05"), 20_000, 0)
    for n in (100, 101):  # each n has its own stream
        draws = np.random.default_rng([0, n]).integers(0, 100, size=(500, n))
        expected = float(np.quantile(np.array(REFERENCE)[draws].mean(axis=1), 0.05))
        assert gd.reference_percentile(REFERENCE, n, Decimal("0.05"), 500, 0) == expected


@settings(max_examples=30, deadline=None)
@given(
    reference=st.lists(st.floats(-5, 5), min_size=1, max_size=30),
    n=st.integers(1, 40),
    a=st.integers(1, 50),
    b=st.integers(1, 50),
)
def test_percentile_monotone_in_percentile(reference: list[float], n: int, a: int, b: int) -> None:
    low, high = (
        gd.reference_percentile(reference, n, Decimal(p) / 100, 200, 0) for p in sorted((a, b))
    )
    assert low <= high


def test_no_suspension_below_min_trades() -> None:
    assert _suspend([-1.0] * 19) == []


def test_suspends_at_20_trades_below_p5() -> None:
    (check,) = _suspend([-1.0] * 20)
    assert check.fire
    assert check.rule == "suspend.expectancy"
    assert check.metrics["trades"] == 20
    assert _suspend([1.0, -1.0] * 10) == []


@pytest.mark.parametrize("reference", [None, [], [float("nan")]])
def test_no_reference_fires(reference: list[float] | None) -> None:
    (check,) = _suspend([], reference)
    assert check.fire
    assert check.rule == "suspend.no_reference"


def test_non_finite_dry_run_r_is_data_failure() -> None:
    (check,) = _suspend([float("nan")] * 20)
    assert check.rule == "suspend.data"


def test_parity_refused_is_data_failure() -> None:
    (check,) = _suspend([], parity=_check({"reason": "candles missing"}, passed=False))
    assert check.rule == "suspend.data"
    assert "candles missing" in check.reason


def test_parity_malformed_counts_is_data_failure() -> None:
    (check,) = _suspend([], parity=_parity(matched=101))
    assert check.rule == "suspend.data"
    assert "matched 101" in check.reason


def test_parity_failed_is_parity_failure() -> None:
    (check,) = _suspend([], parity=_parity(matched=50))  # stored passed is True
    assert check.rule == "suspend.parity"
    assert check.metrics["match_share"] == 0.5
    assert _suspend([], parity=_parity()) == []


def test_every_firing_rule_is_returned() -> None:
    checks = _suspend([-1.0] * 20, parity=_parity(matched=50))
    assert [c.rule for c in checks] == ["suspend.expectancy", "suspend.parity"]


def test_unsigned_loosening_cannot_weaken_suspension() -> None:
    loose = _suspension(min_dry_run_trades=500, percentile=Decimal("0.001"))
    assert _suspend([-1.0] * 20, rules=[loose]) == []
    (check,) = _suspend([-1.0] * 20, rules=[loose, _suspension()])
    assert check.rule == "suspend.expectancy"


def test_reinstatement_needs_30_and_bound() -> None:
    rule = _reinstatement()
    assert not gd.reinstatement_check(_forward([1.0] * 29), rule, None).fire
    assert not gd.reinstatement_check(_forward([0.0] * 30), rule, None).fire  # bound == 0
    assert not gd.reinstatement_check(_forward([1.0, -1.0] * 15), rule, None).fire
    check = gd.reinstatement_check(_forward([1.0] * 30), rule, None)
    assert check.fire
    assert check.rule == "reinstate.forward"


def test_reinstatement_insufficient_does_not_fire() -> None:
    one_week = [TradeR("BTC/USDT", T0, 1.0)] * 30
    check = gd.reinstatement_check(one_week, _reinstatement(), None)
    assert not check.fire
    assert "distinct weeks" in check.reason


def test_reinstatement_needs_every_rule_set() -> None:
    forward = _forward([1.0] * 30)
    strict = _reinstatement(min_forward_trades=31)
    assert not gd.reinstatement_check(forward, _reinstatement(), strict).fire
    assert not gd.reinstatement_check(forward, strict, _reinstatement()).fire
    assert gd.reinstatement_check(forward, _reinstatement(), _reinstatement()).fire


def test_retire_twice_and_90_days() -> None:
    rules = [RULES.retirement]
    early = gd.retirement_check(1, T0, T0 + timedelta(days=89, hours=23), rules)
    assert not early.fire
    late = gd.retirement_check(1, T0, T0 + timedelta(days=90), rules)
    assert (late.fire, late.rule) == (True, "retire.suspended_days")
    twice = gd.retirement_check(2, T0, T0, rules)
    assert (twice.fire, twice.rule) == (True, "retire.suspended_twice")


def test_retirement_fires_if_any_rule_set_fires() -> None:
    loose = RULES.retirement.model_copy(update={"max_suspensions": 9, "max_suspended_days": 900})
    assert not gd.retirement_check(2, T0, T0, [loose]).fire
    assert gd.retirement_check(2, T0, T0, [loose, RULES.retirement]).fire


def test_screen_check_both_engines_and_malformed() -> None:
    rule = RULES.screen
    good = {"trades": 30, "expectancy_r": 0.1}
    for trial in (_trial("freqtrade", good), _trial("screener", {"standalone": good})):
        check = gd.screen_check(trial, rule)
        assert (check.fire, check.rule) == (True, "screen.trial")
    assert not gd.screen_check(_trial("freqtrade", good | {"trades": 29}), rule).fire
    assert not gd.screen_check(_trial("freqtrade", good | {"expectancy_r": 0.0}), rule).fire
    assert not gd.screen_check(None, rule).fire
    assert not gd.screen_check(_trial("imported", good), rule).fire
    bad: list[tuple[str, dict[str, Any], str]] = [
        ("freqtrade", {"expectancy_r": 0.1}, "trades"),
        ("freqtrade", good | {"trades": True}, "trades"),
        ("freqtrade", good | {"expectancy_r": "0.5"}, "expectancy_r"),
        ("freqtrade", good | {"expectancy_r": float("inf")}, "expectancy_r"),
        ("screener", good, "standalone"),
    ]
    for engine, metrics, name in bad:
        check = gd.screen_check(_trial(engine, metrics), rule)
        assert not check.fire
        assert name in check.reason


def test_confirm_never_trusts_stored_passed() -> None:
    assert not gd.confirm_check(_parity(matched=50), PARITY).fire
    check = gd.confirm_check(_parity().model_copy(update={"passed": False}), PARITY)
    assert (check.fire, check.rule) == (True, "confirm.parity")
    assert not gd.confirm_check(None, PARITY).fire
    assert not gd.confirm_check(_check({"reason": "refused"}), PARITY).fire
    assert not gd.confirm_check(_parity(matched=101), PARITY).fire


def _state(
    current: gr.GovernanceRules | None,
    snapshot: gr.GovernanceRules | None,
    *,
    signed: bool = False,
    unusable: bool = False,
) -> gr.RuleState:
    return gr.RuleState(current, None, snapshot, signed, unusable, None)


def test_risk_rule_sets() -> None:
    other = RULES.model_copy(update={"suspension": _suspension(min_dry_run_trades=500)})
    assert gd.risk_rule_sets(_state(other, RULES)) == [other, RULES]
    assert gd.risk_rule_sets(_state(None, RULES)) == [RULES]
    assert gd.risk_rule_sets(_state(RULES, None)) == [RULES]
    assert gd.risk_rule_sets(_state(None, None)) == []
    approved = RULES.model_copy(update={"approved_sha256": RULES.rules_sha256()})
    assert gd.risk_rule_sets(_state(approved, RULES, signed=True)) == [approved]


def test_risk_rule_sets_empty_when_snapshot_unusable() -> None:
    assert gd.risk_rule_sets(_state(RULES, None, unusable=True)) == []


@pytest.mark.parametrize(
    ("fire", "owner_forced", "allowed"),
    [(True, False, True), (True, True, False), (False, False, False), (False, True, False)],
)
def test_may_reinstate(fire: bool, owner_forced: bool, allowed: bool) -> None:
    check = gd.Check(fire, "reinstate.forward", "forward test")
    assert gd.may_reinstate(check, owner_forced=owner_forced) is allowed
