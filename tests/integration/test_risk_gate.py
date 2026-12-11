"""RiskGate: context from the ledger, audit before return, fail closed, retries."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import timedelta
from decimal import Decimal
from typing import Any

import pytest
from test_ledger import OPEN, ROOT, T0, Chain, build_chain

from trading_system.config.risk import RiskConfig, load_risk_config
from trading_system.domain.decisions import RiskDecision, TradeProposal
from trading_system.domain.enums import DataQualityStatus, PositionStatus, RiskOutcome
from trading_system.domain.execution import Position
from trading_system.domain.market import TradingPair
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.domain.risk_inputs import MarketSnapshot
from trading_system.domain.versions import ConfigVersion
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.portfolio.snapshot import build_snapshot
from trading_system.risk import controls
from trading_system.risk.service import RiskGate

ALLOW = frozenset({"BTC/USDT", "ETH/USDT", "SOL/USDT"})


@pytest.fixture
def config() -> RiskConfig:
    return load_risk_config(ROOT / "config/risk/provisional.yaml")


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


@pytest.fixture
def chain(ledger: Ledger) -> Chain:
    c = build_chain()
    for r in (
        c.config,
        c.model,
        c.observation,
        c.features,
        c.regime,
        c.strategy,
        c.evaluation,
        c.opportunity,
    ):
        ledger.record(r)
    return c


def _gate(ledger: Ledger, config: RiskConfig) -> RiskGate:
    return RiskGate(ledger, config, ALLOW, trading_mode="paper")


def _market(pair: str = "BTC/USDT") -> MarketSnapshot:
    base = pair.split("/")[0]
    return MarketSnapshot(
        pair=TradingPair(
            pair=pair,
            base=base,
            price_step=Decimal("0.01"),
            amount_step=Decimal("0.00001"),
            min_notional=Decimal("5"),
        ),
        timeframe="1h",
        quality=DataQualityStatus.OK,
        last_closed_candle_open=OPEN,
        bid=Decimal("59999.99"),
        ask=Decimal("60000.01"),
        est_slippage=Decimal("0.0002"),
        fundamental_flags={},
    )


def _portfolio(c: Chain, **kw: Any) -> PortfolioSnapshot:
    return c.snapshot.model_copy(update=kw)


def _eth_proposal(c: Chain, pair: str = "ETH/USDT") -> TradeProposal:
    return TradeProposal(
        recorded_at=T0,
        opportunity_id=c.opportunity.id,
        strategy_definition_id=c.strategy.id,
        pair=pair,
        timeframe="1h",
        candle_open_time=OPEN,
        entry_price=Decimal("60000"),
        stop_price=Decimal("58800"),
        proposed_notional=Decimal("11"),
        idempotency_key=TradeProposal.key_for("trend-ema", "1.0.0", pair, "1h", OPEN),
    )


def test_approved_round_trip(ledger: Ledger, chain: Chain, config: RiskConfig) -> None:
    d = _gate(ledger, config).assess(chain.proposal, chain.snapshot, _market(), T0)
    assert d.outcome is RiskOutcome.APPROVED, [c for c in d.checks if not c.passed]
    assert d.approved_notional == Decimal("10.8")  # 0.00018 BTC × 60000
    assert ledger.get(RiskDecision, d.id) == d
    lineage = ledger.lineage(d.id)
    assert lineage.config.id == chain.config.id  # existing risk config version reused
    assert lineage.regime.id == chain.regime.id


def test_config_version_recorded_once(ledger: Ledger, chain: Chain, config: RiskConfig) -> None:
    other = config.model_copy(update={"spread_limit": Decimal("0.001")})
    g = _gate(ledger, other)
    d1 = g.assess(chain.proposal, chain.snapshot, _market(), T0)
    d2 = g.assess(_eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0)
    assert d1.config_version_id == d2.config_version_id != chain.config.id
    assert ledger.get(ConfigVersion, d1.config_version_id) is not None


def test_retry_returns_stored_decision(ledger: Ledger, chain: Chain, config: RiskConfig) -> None:
    g = _gate(ledger, config)
    first = g.assess(chain.proposal, chain.snapshot, _market(), T0)
    again = g.assess(chain.proposal, chain.snapshot, _market(), T0 + timedelta(seconds=5))
    same_key = chain.proposal.model_copy(update={"id": uuid.uuid4()})
    third = _gate(ledger, config).assess(same_key, chain.snapshot, _market(), T0)
    assert first == again == third


def test_ledger_write_failure_is_rejected(
    ledger: Ledger, chain: Chain, config: RiskConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = ledger.record

    def failing(item: Any) -> Any:
        if isinstance(item, RiskDecision):
            raise RuntimeError("disk full")
        return real(item)

    monkeypatch.setattr(ledger, "record", failing)
    d = _gate(ledger, config).assess(chain.proposal, chain.snapshot, _market(), T0)
    assert d.outcome is RiskOutcome.REJECTED
    assert [c.code for c in d.checks] == ["RISK_ENGINE_FAULT"]
    assert d.approved_notional is None
    assert ledger.latest(RiskDecision, proposal_id=chain.proposal.id) is None


def test_missing_strategy_is_fault(ledger: Ledger, config: RiskConfig) -> None:
    c = build_chain()
    for r in (c.config, c.model, c.observation, c.features, c.regime):
        ledger.record(r)
    d = _gate(ledger, config).assess(c.proposal, c.snapshot, _market(), T0)
    assert [x.code for x in d.checks] == ["RISK_ENGINE_FAULT"]
    assert d.outcome is RiskOutcome.REJECTED


def test_suspended_strategy_rejected(ledger: Ledger, chain: Chain, config: RiskConfig) -> None:
    from trading_system.domain.enums import StrategyStatus
    from trading_system.domain.intelligence import transition

    ledger.record(transition(chain.strategy, StrategyStatus.SUSPENDED, T0 + timedelta(seconds=1)))
    d = _gate(ledger, config).assess(
        chain.proposal, chain.snapshot, _market(), T0 + timedelta(seconds=2)
    )
    assert d.outcome is RiskOutcome.REJECTED
    assert d.approved_notional is None


def test_breaker_trips_and_latches(ledger: Ledger, chain: Chain, config: RiskConfig) -> None:
    g = _gate(ledger, config)
    ledger.record(chain.snapshot)
    d = g.assess(chain.proposal, _portfolio(chain, peak_equity=Decimal("106")), _market(), T0)
    assert d.outcome is RiskOutcome.REQUIRES_REVIEW
    assert controls.breaker_latched(ledger) is True
    d2 = g.assess(_eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0)
    assert d2.outcome is RiskOutcome.REQUIRES_REVIEW
    controls.reset_breaker(ledger, "reviewed", T0 + timedelta(seconds=1))
    again = g.assess(_eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0)
    assert again == d2  # a retry after the reset gets the stored decision, not a new approval
    sol = g.assess(_eth_proposal(chain, "SOL/USDT"), chain.snapshot, _market("SOL/USDT"), T0)
    assert sol.outcome is RiskOutcome.APPROVED


def test_emergency_stop_rejects(ledger: Ledger, chain: Chain, config: RiskConfig) -> None:
    controls.set_emergency_stop(ledger, True, "test", T0 - timedelta(seconds=1))
    d = _gate(ledger, config).assess(chain.proposal, chain.snapshot, _market(), T0)
    assert d.outcome is RiskOutcome.REJECTED
    assert "EMERGENCY_STOP" in {c.code for c in d.checks if not c.passed}


def test_open_position_counts(ledger: Ledger, chain: Chain, config: RiskConfig) -> None:
    ledger.record(chain.proposal)
    ledger.record(chain.order)
    ledger.record(chain.position)
    d = _gate(ledger, config).assess(_eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0)
    assert "MAX_POSITIONS" in {c.code for c in d.checks if not c.passed}


def test_closed_position_is_not_open(ledger: Ledger, chain: Chain, config: RiskConfig) -> None:
    ledger.record(chain.proposal)
    ledger.record(chain.order)
    ledger.record(chain.position)
    ledger.record(
        chain.position.model_copy(
            update={
                "id": uuid.uuid4(),
                "recorded_at": T0 + timedelta(seconds=1),
                "status": PositionStatus.CLOSED,
                "exit_price": Decimal("61000"),
                "realised_pnl": Decimal("0.3"),
            }
        )
    )
    d = _gate(ledger, config).assess(
        _eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0 + timedelta(seconds=2)
    )
    assert d.outcome is RiskOutcome.APPROVED, [c for c in d.checks if not c.passed]


def test_loss_streak_cools_down(ledger: Ledger, chain: Chain, config: RiskConfig) -> None:
    ledger.record(chain.proposal)
    ledger.record(chain.order)
    for i in range(3):
        ledger.record(
            Position(
                recorded_at=T0 - timedelta(minutes=10 * (i + 1)),
                freqtrade_trade_id=10 + i,
                pair="BTC/USDT",
                status=PositionStatus.CLOSED,
                entry_order_id=chain.order.id,
                amount=Decimal("0.0002"),
                avg_entry_price=Decimal("60000"),
                stop_price=Decimal("58800"),
                exit_price=Decimal("58800"),
                realised_pnl=Decimal("-0.25"),
            )
        )
    d = _gate(ledger, config).assess(_eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0)
    assert "CONSECUTIVE_LOSS_COOLDOWN" in {c.code for c in d.checks if not c.passed}


def test_missing_lineage_record_is_fault(
    ledger: Ledger, chain: Chain, config: RiskConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Foreign keys make this unreachable today; the gate still refuses, never guesses."""
    from trading_system.domain.intelligence import StrategyEvaluation

    real = ledger.get

    def get(model: Any, record_id: Any) -> Any:
        return None if model is StrategyEvaluation else real(model, record_id)

    monkeypatch.setattr(ledger, "get", get)
    d = _gate(ledger, config).assess(chain.proposal, chain.snapshot, _market(), T0)
    assert [x.code for x in d.checks] == ["RISK_ENGINE_FAULT"]
    assert "StrategyEvaluation" in d.checks[0].detail


def test_position_with_sell_entry_order_is_fault(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    from trading_system.domain.enums import OrderSide

    sell = chain.order.model_copy(
        update={
            "id": uuid.uuid4(),
            "side": OrderSide.SELL,
            "proposal_id": None,
            "freqtrade_order_id": "dry_run_sell_9",
        }
    )
    ledger.record(sell)
    ledger.record(chain.position.model_copy(update={"id": uuid.uuid4(), "entry_order_id": sell.id}))
    d = _gate(ledger, config).assess(_eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0)
    assert [x.code for x in d.checks] == ["RISK_ENGINE_FAULT"]


# --- final review fixes ------------------------------------------------------------


def test_stored_approval_revoked_by_emergency_stop(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    g = _gate(ledger, config)
    assert g.assess(chain.proposal, chain.snapshot, _market(), T0).outcome is RiskOutcome.APPROVED
    controls.set_emergency_stop(ledger, True, "panic", T0 + timedelta(seconds=1))
    again = g.assess(chain.proposal, chain.snapshot, _market(), T0 + timedelta(seconds=2))
    assert again.outcome is RiskOutcome.REJECTED
    assert again.approved_notional is None
    assert {c.code for c in again.checks if not c.passed} == {"EMERGENCY_STOP"}
    # the revocation is stored: later retries keep getting it
    assert g.assess(chain.proposal, chain.snapshot, _market(), T0 + timedelta(seconds=3)) == again


def test_stored_approval_revoked_by_breaker(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    g = _gate(ledger, config)
    g.assess(chain.proposal, chain.snapshot, _market(), T0)
    controls.trip_breaker(ledger, "drawdown", T0 + timedelta(seconds=1), {})
    again = g.assess(chain.proposal, chain.snapshot, _market(), T0 + timedelta(seconds=2))
    assert again.outcome is RiskOutcome.REQUIRES_REVIEW


def test_unconsumed_approval_counts_as_pending_position(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    g = _gate(ledger, config)
    assert g.assess(chain.proposal, chain.snapshot, _market(), T0).outcome is RiskOutcome.APPROVED
    eth = g.assess(_eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0)
    assert "MAX_POSITIONS" in {c.code for c in eth.checks if not c.passed}


def test_consumed_or_expired_approval_is_not_pending(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    g = _gate(ledger, config)
    g.assess(chain.proposal, chain.snapshot, _market(), T0)
    ledger.record(chain.order)  # the approval became an entry order (position closed below)
    later = T0 + timedelta(hours=1, seconds=1)  # approval older than one candle
    sol = _eth_proposal(chain, "SOL/USDT").model_copy(
        update={
            "candle_open_time": OPEN + timedelta(hours=1),
            "idempotency_key": TradeProposal.key_for(
                "trend-ema", "1.0.0", "SOL/USDT", "1h", OPEN + timedelta(hours=1)
            ),
        }
    )
    market = _market("SOL/USDT").model_copy(
        update={"last_closed_candle_open": OPEN + timedelta(hours=1)}
    )
    d = g.assess(sol, chain.snapshot, market, later)
    assert "MAX_POSITIONS" not in {c.code for c in d.checks if not c.passed}


def test_decision_carries_entry_price_and_slippage(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    d = _gate(ledger, config).assess(chain.proposal, chain.snapshot, _market(), T0)
    assert d.inputs["entry_price"] == "60000"
    assert d.inputs["slippage_limit"] == str(config.slippage_limit)


def test_naive_now_still_returns_a_rejection(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    d = _gate(ledger, config).assess(
        chain.proposal, chain.snapshot, _market(), T0.replace(tzinfo=None)
    )
    assert d.outcome is RiskOutcome.REJECTED
    assert [c.code for c in d.checks] == ["RISK_ENGINE_FAULT"]


def test_revoked_approval_is_not_pending(ledger: Ledger, chain: Chain, config: RiskConfig) -> None:
    g = _gate(ledger, config)
    g.assess(chain.proposal, chain.snapshot, _market(), T0)
    controls.set_emergency_stop(ledger, True, "panic", T0 + timedelta(seconds=1))
    g.assess(chain.proposal, chain.snapshot, _market(), T0 + timedelta(seconds=2))  # revoked
    controls.set_emergency_stop(ledger, False, "ok", T0 + timedelta(seconds=3))
    eth = g.assess(
        _eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0 + timedelta(seconds=4)
    )
    assert eth.outcome is RiskOutcome.APPROVED, [c for c in eth.checks if not c.passed]


def test_entry_order_without_position_is_still_pending(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    g = _gate(ledger, config)
    g.assess(chain.proposal, chain.snapshot, _market(), T0)
    ledger.record(chain.order)  # order placed, not yet filled into a position
    eth = g.assess(_eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0)
    assert "MAX_POSITIONS" in {c.code for c in eth.checks if not c.passed}


def test_closed_position_ends_pending_approval(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    g = _gate(ledger, config)
    g.assess(chain.proposal, chain.snapshot, _market(), T0)
    ledger.record(chain.order)
    closed = chain.position.model_copy(
        update={
            "status": PositionStatus.CLOSED,
            "exit_price": Decimal("61000"),
            "realised_pnl": Decimal("0.2"),
        }
    )
    ledger.record(closed)
    eth = g.assess(
        _eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0 + timedelta(seconds=1)
    )
    assert eth.outcome is RiskOutcome.APPROVED, [c for c in eth.checks if not c.passed]


def test_gate_research_flag_reaches_the_engine(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    from trading_system.domain.enums import StrategyStatus

    # the chain's strategy is VALIDATED; a DRAFT one needs research
    draft = chain.strategy.model_copy(
        update={"id": uuid.uuid4(), "status": StrategyStatus.DRAFT, "strategy_key": "draft-one"}
    )
    ledger.record(draft)
    prop = chain.proposal.model_copy(
        update={
            "id": uuid.uuid4(),
            "strategy_definition_id": draft.id,
            "idempotency_key": TradeProposal.key_for("draft-one", "1.0.0", "BTC/USDT", "1h", OPEN),
        }
    )
    strict = _gate(ledger, config).assess(prop, chain.snapshot, _market(), T0)
    assert strict.outcome is RiskOutcome.REJECTED
    prop2 = prop.model_copy(
        update={
            "id": uuid.uuid4(),
            "pair": "ETH/USDT",
            "idempotency_key": TradeProposal.key_for("draft-one", "1.0.0", "ETH/USDT", "1h", OPEN),
        }
    )
    research = RiskGate(ledger, config, ALLOW, trading_mode="paper", research=True).assess(
        prop2, chain.snapshot, _market("ETH/USDT"), T0
    )
    assert research.outcome is RiskOutcome.APPROVED, [c for c in research.checks if not c.passed]
    assert research.inputs["research"] == "true"


def test_reset_sets_a_new_peak_and_the_next_proposal_passes(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    """D-27: after the owner resets a tripped breaker, peak = current equity."""
    g = _gate(ledger, config)
    tripped = _portfolio(chain, peak_equity=Decimal("106"))
    ledger.record(tripped)
    d = g.assess(chain.proposal, tripped, _market(), T0)
    assert d.outcome is RiskOutcome.REQUIRES_REVIEW
    controls.reset_breaker(ledger, "reviewed", T0 + timedelta(seconds=1))
    now = T0 + timedelta(seconds=2)
    stale_peak = build_snapshot(now, Decimal("100"), [], [], Decimal("0"), tripped, None, True)
    assert stale_peak.peak_equity == Decimal("106")  # without the reset the old peak stays
    baseline = controls.peak_baseline_after(ledger, tripped.recorded_at)
    fresh = build_snapshot(now, Decimal("100"), [], [], Decimal("0"), tripped, baseline, True)
    assert fresh.peak_equity == fresh.equity == Decimal("100")
    sol = g.assess(_eth_proposal(chain, "SOL/USDT"), fresh, _market("SOL/USDT"), now)
    assert sol.outcome is RiskOutcome.APPROVED, [c for c in sol.checks if not c.passed]


def _correlation_check(d: RiskDecision) -> Any:
    (check,) = [c for c in d.checks if c.code == "CORRELATED_EXPOSURE"]
    return check


def test_no_correlation_with_an_open_trade_fails_closed(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    ledger.record(chain.proposal)
    ledger.record(chain.order)
    ledger.record(chain.position)  # an open BTC/USDT trade
    d = _gate(ledger, config).assess(_eth_proposal(chain), chain.snapshot, _market("ETH/USDT"), T0)
    check = _correlation_check(d)
    assert not check.passed and check.measured == Decimal(1)


def test_known_low_correlation_passes_the_check(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    ledger.record(chain.proposal)
    ledger.record(chain.order)
    ledger.record(chain.position)
    d = _gate(ledger, config).assess(
        _eth_proposal(chain),
        chain.snapshot,
        _market("ETH/USDT"),
        T0,
        correlations={"BTC/USDT": Decimal("0.4")},
    )
    check = _correlation_check(d)
    assert check.passed and check.measured == Decimal("0.4")
    assert d.outcome is RiskOutcome.REJECTED  # one open trade at a time still binds


def test_without_open_trades_correlation_never_binds(
    ledger: Ledger, chain: Chain, config: RiskConfig
) -> None:
    d = _gate(ledger, config).assess(chain.proposal, chain.snapshot, _market(), T0)
    assert _correlation_check(d).passed
