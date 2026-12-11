import uuid
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from trading_system.domain.decisions import RiskDecision
from trading_system.domain.enums import DataQualityStatus, RegimeLabel, RiskOutcome, StrategyStatus
from trading_system.domain.risk_inputs import ClosedResult, OpenTrade
from trading_system.risk import engine
from trading_system.risk.checks import CHECKS
from trading_system.risk.sizing import size_position

D = Decimal


def failed(decision: RiskDecision) -> dict[str, Any]:
    return {c.code: c for c in decision.checks if not c.passed}


def test_valid_input_is_approved(scenario: Any) -> None:
    d = scenario.run()
    assert d.outcome is RiskOutcome.APPROVED
    assert {c.code for c in d.checks} == set(CHECKS) - {"RISK_ENGINE_FAULT"}
    assert all(c.passed for c in d.checks)
    s = size_position(
        equity=D("100"),
        available_cash=D("100"),
        open_notional=D("0"),
        entry_price=D("100"),
        stop_price=D("98"),
        pair=scenario.market.pair,
        config=scenario.config,
    )
    assert d.approved_notional == s.amount * D("100")
    assert d.approved_notional == D("11.363")
    assert d.proposal_id == scenario.proposal.id
    assert d.engine_version == "1.1.0"
    assert d.recorded_at == scenario.now
    assert d.inputs["sizing_binding"] == "risk_budget"


def test_same_inputs_same_decision(scenario: Any) -> None:
    a, b = scenario.run(), scenario.run()
    assert a.id != b.id
    assert a.model_dump(exclude={"id"}) == b.model_dump(exclude={"id"})


def _eth(notional: str) -> list[OpenTrade]:
    return [OpenTrade(pair="ETH/USDT", notional=D(notional), strategy_key="trend-ema")]


def _btc(notional: str) -> list[OpenTrade]:
    return [OpenTrade(pair="BTC/USDT", notional=D(notional), strategy_key="trend-ema")]


def _losses(n: int, newest_ago: timedelta, now: Any) -> list[ClosedResult]:
    return [
        ClosedResult(closed_at=now - newest_ago - timedelta(hours=i), pnl=D("-0.2"))
        for i in range(n)
    ]


# (code, builder, measured, limit, outcome)
CASES: list[tuple[str, Any, Decimal | None, Decimal | None, RiskOutcome]] = [
    (
        "TRADING_MODE",
        lambda s: s.context_with(trading_mode="live"),
        None,
        None,
        RiskOutcome.REJECTED,
    ),
    (
        "EMERGENCY_STOP",
        lambda s: s.context_with(emergency_stop=True),
        None,
        None,
        RiskOutcome.REJECTED,
    ),
    (
        "DATA_STATUS",
        lambda s: s.market_with(quality=DataQualityStatus.STALE),
        None,
        None,
        RiskOutcome.DEFERRED,
    ),
    (
        "DATA_STATUS",
        lambda s: s.market_with(quality=DataQualityStatus.INACTIVE),
        None,
        None,
        RiskOutcome.DEFERRED,
    ),
    (
        "DATA_FRESH",
        lambda s: replace(s, now=s.now + timedelta(seconds=3691)),
        D("3721"),
        D("3720"),
        RiskOutcome.DEFERRED,
    ),
    (
        "ALLOWLIST",
        lambda s: s.context_with(allowlist=frozenset({"ETH/USDT"})),
        None,
        None,
        RiskOutcome.REJECTED,
    ),
    (
        "FUNDAMENTAL_BLOCK",
        lambda s: s.market_with(fundamental_flags={"delisting": "BLOCK"}),
        D("1"),
        D("0"),
        RiskOutcome.REJECTED,
    ),
    (
        "FUNDAMENTAL_BLOCK",
        lambda s: s.market_with(fundamental_flags={"unlock": "UNKNOWN"}),
        D("1"),
        D("0"),
        RiskOutcome.REJECTED,
    ),
    (
        "DUPLICATE_PROPOSAL",
        lambda s: s.context_with(existing_proposal_keys=frozenset({s.proposal.idempotency_key})),
        None,
        None,
        RiskOutcome.REJECTED,
    ),
    (
        "PAIR_ALREADY_OPEN",
        lambda s: s.context_with(open_trades=_btc("10")),
        None,
        None,
        RiskOutcome.REJECTED,
    ),
    (
        "MAX_POSITIONS",
        lambda s: s.context_with(open_trades=_eth("10")),
        D("1"),
        D("1"),
        RiskOutcome.REJECTED,
    ),
    (
        "PER_ASSET_CAP",
        lambda s: s.context_with(open_trades=_btc("20")),
        D("0.31363"),
        D("0.25"),
        RiskOutcome.REJECTED,
    ),
    (
        "TOTAL_EXPOSURE",
        lambda s: s.context_with(open_trades=_eth("60")),
        D("0.6"),
        D("0.50"),
        RiskOutcome.REJECTED,
    ),
    (
        "DAILY_LOSS",
        lambda s: s.portfolio_with(day_start_equity="102", peak_equity="102"),
        D("2") / D("102"),
        D("0.01"),
        RiskOutcome.REJECTED,
    ),
    (
        "WEEKLY_LOSS",
        lambda s: s.portfolio_with(week_start_equity="103", peak_equity="103"),
        D("3") / D("103"),
        D("0.025"),
        RiskOutcome.REJECTED,
    ),
    (
        "DRAWDOWN_BREAKER",
        lambda s: s.portfolio_with(peak_equity="106"),
        D("6") / D("106"),
        D("0.05"),
        RiskOutcome.REQUIRES_REVIEW,
    ),
    (
        "DRAWDOWN_BREAKER",
        lambda s: s.context_with(breaker_latched=True),
        D("0"),
        D("0.05"),
        RiskOutcome.REQUIRES_REVIEW,
    ),
    (
        "CONSECUTIVE_LOSS_COOLDOWN",
        lambda s: s.context_with(recent_results=_losses(3, timedelta(hours=1), s.now)),
        D("3"),
        D("3"),
        RiskOutcome.REJECTED,
    ),
    (
        "SPREAD",
        lambda s: s.market_with(bid="99.8", ask="100.2"),
        D("0.004"),
        D("0.0015"),
        RiskOutcome.REJECTED,
    ),
    (
        "SLIPPAGE",
        lambda s: s.market_with(est_slippage="0.002"),
        D("0.002"),
        D("0.001"),
        RiskOutcome.REJECTED,
    ),
    (
        "PRECISION",
        lambda s: s.proposal_with(entry_price=D("100.005")),
        None,
        None,
        RiskOutcome.REJECTED,
    ),
    (
        "MIN_NOTIONAL",
        lambda s: s.proposal_with(stop_price=D("95")),
        D("4.807"),
        D("5"),
        RiskOutcome.REJECTED,
    ),
    (
        "AVAILABLE_BALANCE",
        lambda s: s.portfolio_with(available_cash="0"),
        D("0"),
        D("0"),
        RiskOutcome.REJECTED,
    ),
    (
        "STATE_CONSISTENT",
        lambda s: s.portfolio_with(state_consistent=False),
        None,
        None,
        RiskOutcome.REJECTED,
    ),
]


@pytest.mark.parametrize(("code", "build", "measured", "limit", "outcome"), CASES)
def test_each_check_fails_alone(
    scenario: Any,
    code: str,
    build: Any,
    measured: Decimal | None,
    limit: Decimal | None,
    outcome: RiskOutcome,
) -> None:
    d = build(scenario).run()
    f = failed(d)
    assert code in f, f
    assert d.outcome is outcome
    assert d.approved_notional is None
    assert f[code].measured == measured
    assert f[code].limit == limit
    assert f[code].detail


def test_strategy_not_validated(scenario: Any) -> None:
    s = scenario.strategy.model_copy(update={"status": StrategyStatus.SUSPENDED})
    d = scenario.context_with(strategy=s).run()
    assert set(failed(d)) == {"STRATEGY_ELIGIBLE"}


def test_strategy_disabled(scenario: Any) -> None:
    s = scenario.strategy.model_copy(update={"enabled": False})
    assert set(failed(scenario.context_with(strategy=s).run())) == {"STRATEGY_ELIGIBLE"}


def test_strategy_wrong_timeframe(scenario: Any) -> None:
    s = scenario.strategy.model_copy(update={"timeframes": ["4h"]})
    assert set(failed(scenario.context_with(strategy=s).run())) == {"STRATEGY_ELIGIBLE"}


def test_inactive_pair_not_allowed(scenario: Any) -> None:
    pair = scenario.market.pair.model_copy(update={"active": False})
    assert set(failed(scenario.market_with(pair=pair).run())) == {"ALLOWLIST"}


def test_regime_abstained(scenario: Any) -> None:
    r = scenario.context.regime.model_copy(update={"label": RegimeLabel.UNCERTAIN})
    assert set(failed(scenario.context_with(regime=r).run())) == {"REGIME_CONFIDENT"}


def test_regime_expired(scenario: Any) -> None:
    r = scenario.context.regime.model_copy(update={"valid_until": scenario.now})
    assert set(failed(scenario.context_with(regime=r).run())) == {"REGIME_CONFIDENT"}


def test_data_fresh_needs_proposal_on_last_closed_candle(scenario: Any) -> None:
    s = replace(scenario, now=scenario.now + timedelta(hours=1))
    s = s.market_with(
        last_closed_candle_open=scenario.proposal.candle_open_time + timedelta(hours=1)
    )
    d = s.run()
    assert set(failed(d)) == {"DATA_FRESH"}
    assert d.outcome is RiskOutcome.DEFERRED


def test_cooldown_over_after_24h(scenario: Any) -> None:
    s = scenario.context_with(recent_results=_losses(3, timedelta(hours=24), scenario.now))
    assert s.run().outcome is RiskOutcome.APPROVED


def test_win_breaks_the_loss_streak(scenario: Any) -> None:
    res = _losses(2, timedelta(hours=1), scenario.now) + [
        ClosedResult(closed_at=scenario.now - timedelta(hours=5), pnl=D("0.3")),
        ClosedResult(closed_at=scenario.now - timedelta(hours=6), pnl=D("-0.3")),
    ]
    assert scenario.context_with(recent_results=res).run().outcome is RiskOutcome.APPROVED


def test_correlated_exposure(scenario: Any) -> None:
    s = scenario.context_with(open_trades=_eth("10"), correlations={"ETH/USDT": D("0.9")})
    f = failed(s.run())
    assert f["CORRELATED_EXPOSURE"].measured == D("0.9")
    assert f["CORRELATED_EXPOSURE"].limit == D("0.8")


def test_correlation_ignored_without_open_trade(scenario: Any) -> None:
    s = scenario.context_with(correlations={"ETH/USDT": D("0.95")})
    assert s.run().outcome is RiskOutcome.APPROVED


def test_worst_severity_wins_and_all_listed(scenario: Any) -> None:
    s = scenario.market_with(quality=DataQualityStatus.STALE, est_slippage="0.002")
    s = s.portfolio_with(peak_equity="110")
    d = s.run()
    assert {"DATA_STATUS", "SLIPPAGE", "DRAWDOWN_BREAKER"} <= set(failed(d))
    assert d.outcome is RiskOutcome.REQUIRES_REVIEW
    d2 = scenario.market_with(quality=DataQualityStatus.STALE, est_slippage="0.002").run()
    assert d2.outcome is RiskOutcome.REJECTED


def test_exception_is_engine_fault(scenario: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(engine, "size_position", boom)
    d = scenario.run()
    assert d.outcome is RiskOutcome.REJECTED
    assert [c.code for c in d.checks] == ["RISK_ENGINE_FAULT"]
    assert "RuntimeError" in d.checks[0].detail
    assert d.approved_notional is None


@pytest.mark.parametrize(
    "build",
    [
        lambda s: s.market_with(
            pair=s.market.pair.model_copy(update={"pair": "ETH/USDT", "base": "ETH"})
        ),
        lambda s: s.market_with(timeframe="4h"),
        lambda s: s.proposal_with(strategy_definition_id=uuid.uuid4()),
        lambda s: s.market_with(last_closed_candle_open=s.now),  # candle not closed yet
        lambda s: replace(s, now=s.proposal.candle_open_time),  # market candle from the future
        lambda s: s.proposal_with(
            candle_open_time=s.proposal.candle_open_time + timedelta(hours=1)
        ),
    ],
)
def test_inconsistent_inputs_are_engine_fault(scenario: Any, build: Any) -> None:
    d = build(scenario).run()
    assert [c.code for c in d.checks] == ["RISK_ENGINE_FAULT"]
    assert d.outcome is RiskOutcome.REJECTED


def test_context_requires_newest_first_results(scenario: Any) -> None:
    with pytest.raises(ValidationError):
        scenario.context_with(
            recent_results=list(reversed(_losses(2, timedelta(hours=1), scenario.now)))
        )


def test_market_requires_ask_not_below_bid(scenario: Any) -> None:
    with pytest.raises(ValidationError):
        scenario.market_with(bid="100.02", ask="100.01")


# --- research mode (Phase 5, owner decision: historical backtests only) ---------------


@pytest.mark.parametrize("status", [StrategyStatus.DRAFT, StrategyStatus.BACKTESTED])
def test_research_admits_untested_enabled_strategy(scenario: Any, status: StrategyStatus) -> None:
    s = scenario.strategy.model_copy(update={"status": status})
    plain = scenario.context_with(strategy=s).run()
    assert set(failed(plain)) == {"STRATEGY_ELIGIBLE"}
    assert plain.inputs["research"] == "false"
    research = scenario.context_with(strategy=s, research=True).run()
    assert research.outcome is RiskOutcome.APPROVED
    assert research.inputs["research"] == "true"


@pytest.mark.parametrize(
    "update",
    [
        {"status": StrategyStatus.SUSPENDED},
        {"status": StrategyStatus.RETIRED},
        {"status": StrategyStatus.DRAFT, "enabled": False},
    ],
)
def test_research_still_refuses_suspended_retired_or_disabled(
    scenario: Any, update: dict[str, Any]
) -> None:
    s = scenario.strategy.model_copy(update=update)
    d = scenario.context_with(strategy=s, research=True).run()
    assert "STRATEGY_ELIGIBLE" in failed(d)


def test_engine_version_bumped_for_research() -> None:
    assert engine.ENGINE_VERSION == "1.1.0"
