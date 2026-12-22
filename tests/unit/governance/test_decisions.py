"""The pure decision rules: screen, confirm, suspend, reinstate, retire."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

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


@pytest.mark.parametrize(
    ("r", "bar", "expected"),
    [
        ([], 0.0, 0.0),
        ([-1.0], 0.0, 1.0),
        ([-1.0, -1.0, 2.0], 0.0, 0.0),  # never below zero
        ([2.0, -1.0, -1.0], 0.0, 2.0),  # old luck is not banked
        ([-1.0, 0.5, -1.0], 0.0, 1.5),
        ([0.0, 0.0], 0.25, 0.5),  # the bar is added every trade
        ([1.0, 1.0], 0.5, 0.0),
    ],
)
def test_cusum_shortfall_hand_cases(r: list[float], bar: float, expected: float) -> None:
    assert gd.cusum_shortfall(r, bar) == expected


@settings(max_examples=50, deadline=None)
@given(st.lists(st.floats(-5, 5), max_size=40), st.floats(-1, 1))
def test_cusum_shortfall_is_the_recursion(r: list[float], bar: float) -> None:
    s = 0.0
    for x in r:
        s = max(0.0, s + (bar - x))
        assert s >= 0.0
    assert gd.cusum_shortfall(r, bar) == s


@pytest.mark.parametrize(
    ("r", "from_n", "expected"),
    [
        ([], 1, 0.0),
        ([-1.0] * 3, 5, 0.0),  # fewer trades than from_n: nothing judged
        ([-1.0] * 5, 5, 5.0),
        ([-1.0] * 5 + [2.0, 2.0], 5, 5.0),  # crossed, then recovered: the peak counts
        ([-1.0] * 5 + [2.0, 2.0], 7, 1.0),  # the peak before from_n does not count
        ([-1.0, -1.0, 2.0, -1.0], 2, 2.0),
    ],
)
def test_max_shortfall_hand_cases(r: list[float], from_n: int, expected: float) -> None:
    assert gd.max_shortfall(r, 0.0, from_n) == expected


@settings(max_examples=50, deadline=None)
@given(st.lists(st.floats(-5, 5), max_size=40), st.floats(-1, 1), st.integers(1, 45))
def test_max_shortfall_is_the_highest_prefix_tally(r: list[float], bar: float, n: int) -> None:
    prefixes = [gd.cusum_shortfall(r[:i], bar) for i in range(n, len(r) + 1)]
    assert gd.max_shortfall(r, bar, n) == max(prefixes, default=0.0)


def test_cross_then_recover_still_suspends() -> None:
    """D-82 first crossing: a tally that crossed the threshold and came back below it before
    the job ran still suspends, as the replay judges it."""
    rule = _exact()  # threshold exactly 20 R
    crossed = [-1.0] * 21 + [2.0] * 5  # tally 21 after trade 21, then 11
    assert gd.cusum_shortfall(crossed, 0.0) == 11.0
    (check,) = _suspend(crossed, EXACT, rules=[rule])
    assert check.rule == "suspend.expectancy"
    assert (check.metrics["cusum_r"], check.metrics["trades"]) == (21.0, 26)
    assert "the highest since dry-run trade 20" in check.reason


def test_live_check_equals_the_replay_first_crossing() -> None:
    """Judged once at the end, the live check fires iff a per-trade loop (the replay's
    definition) would have fired at some trade count."""
    rule = _exact()
    rng = random.Random(4)  # noqa: S311 - a reproducible test sequence
    for _ in range(200):
        path = [rng.choice([2.0, -1.0, -1.0]) for _ in range(rng.randint(1, 60))]
        any_prefix = any(_suspend(path[:n], EXACT, rules=[rule]) for n in range(1, len(path) + 1))
        assert bool(_suspend(path, EXACT, rules=[rule])) is any_prefix


# A realistic one-slot reference: 2 R / -1 R trades with 40 % wins (edge 0.2 R, as the replay)
REALISTIC = [2.0] * 12 + [-1.0] * 18


def test_twenty_straight_losses_do_not_suspend_with_shipped_values() -> None:
    """D-82: on a pure losing streak the risk engine's drawdown breaker (max drawdown 5 % at
    0.25 % risk per trade: about 21 losses of 1 R) halts trading first; suspension is the
    slower guard. With the shipped threshold (15.5 x SD) and this reference the threshold is
    about 23.2 R, so 20 losses of -1 R (tally 20) do not suspend and 24 do."""
    assert RULES.suspension.threshold_sd == Decimal("15.5")
    threshold = 15.5 * gd.reference_sigma(REALISTIC)
    assert 23.0 < threshold < 23.3
    assert _suspend([-1.0] * 20, REALISTIC) == []
    assert _suspend([-1.0] * 23, REALISTIC) == []
    (check,) = _suspend([-1.0] * 24, REALISTIC)
    assert check.rule == "suspend.expectancy"


def test_reference_sigma_is_sample_sd() -> None:
    assert gd.reference_sigma([0.0, 1.0, 2.0]) == 1.0
    assert gd.reference_sigma(REFERENCE) == pytest.approx((100 / 99) ** 0.5)
    assert math.isnan(gd.reference_sigma([1.0]))
    assert math.isnan(gd.reference_sigma([]))


def test_no_suspension_below_min_trades() -> None:
    assert _suspend([-1.0] * 19) == []


def test_suspends_at_20_trades_above_threshold() -> None:
    (check,) = _suspend([-1.0] * 20)  # tally 20 > 15.5 x 1.005
    assert check.fire
    assert check.rule == "suspend.expectancy"
    sigma = gd.reference_sigma(REFERENCE)
    assert check.metrics == {
        "trades": 20,
        "expectancy_r": -1.0,
        "cusum_r": 20.0,
        "threshold_r": 15.5 * sigma,
        "sigma_ref": sigma,
        "bar_r": "0",
        "threshold_sd": "15.5",
    }
    assert "tally 20.0000 R" in check.reason and "15.5" in check.reason
    assert _suspend([1.0, -1.0] * 10) == []


EXACT = [0.0, 1.0, 2.0]  # sample SD exactly 1


def _exact(**update: Any) -> gr.SuspensionRule:
    """A threshold of exactly 20 R with the ``EXACT`` reference."""
    return _suspension(**({"min_reference_trades": 3, "threshold_sd": Decimal("20")} | update))


def test_tally_equal_to_threshold_does_not_fire() -> None:
    rule = _exact()
    assert _suspend([-1.0] * 20, EXACT, rules=[rule]) == []  # 20.0 == 20 x 1.0
    (check,) = _suspend([-1.0] * 21, EXACT, rules=[rule])
    assert (check.rule, check.metrics["cusum_r"], check.metrics["threshold_r"]) == (
        "suspend.expectancy",
        21.0,
        20.0,
    )


def test_tally_uses_the_bar() -> None:
    rule = _exact(bar_r=Decimal("0.5"))
    assert _suspend([-0.5] * 20, EXACT, rules=[rule]) == []  # 20 x 1.0 == 20
    (check,) = _suspend([-0.5] * 20 + [0.0], EXACT, rules=[rule])
    assert check.metrics["cusum_r"] == 20.5


def test_old_wins_are_not_banked() -> None:
    rule = _exact()
    assert _suspend([2.0] * 50 + [-1.0] * 20, EXACT, rules=[rule]) == []
    (check,) = _suspend([2.0] * 50 + [-1.0] * 21, EXACT, rules=[rule])
    assert check.metrics["expectancy_r"] > 0  # the mean is still positive


@pytest.mark.parametrize("reference", [None, [], [float("nan")], [1.0] * 29 + [float("inf")]])
def test_no_reference_fires(reference: list[float] | None) -> None:
    (check,) = _suspend([], reference)
    assert check.fire
    assert check.rule == "suspend.no_reference"
    assert check.reason.startswith("no usable one-slot reference")


@pytest.mark.parametrize(
    ("reference", "cause"),
    [
        ([1.0, -1.0] * 14 + [1.0], "29 trades, at least 30 needed"),
        ([0.5] * 30, "standard deviation 0.0000 R is not above 0"),
        ([1e308, -1e308] * 15, "R is not above 0"),  # overflows: not finite
    ],
)
def test_unusable_reference_fails_closed(reference: list[float], cause: str) -> None:
    for dry in ([], [-1.0] * 20, [1.0] * 40):
        (check,) = _suspend(dry, reference)
        assert check.rule == "suspend.no_reference"
        assert cause in check.reason
        assert check.metrics["reference_trades"] == len(reference)


def test_reference_length_of_any_rule_set() -> None:
    reference = [1.0, -1.0] * 20  # 40 trades
    strict = _suspension(min_reference_trades=41)
    assert _suspend([], reference) == []
    (check,) = _suspend([], reference, rules=[_suspension(), strict])
    assert "40 trades, at least 41 needed" in check.reason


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
    loose = _suspension(min_dry_run_trades=500, threshold_sd=Decimal("1000"))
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
