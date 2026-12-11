"""Reading closed trades, rejections and snapshots for the evaluation reports."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import timedelta
from decimal import Decimal

import pytest
from test_ledger import T0, build_chain

from trading_system.domain.decisions import RiskCheckResult, RiskDecision
from trading_system.domain.enums import PositionStatus, RiskOutcome
from trading_system.intelligence.evaluation.ledger_view import (
    rejection_counts,
    snapshots,
    trade_outcomes,
)
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


def test_closed_trade_becomes_an_outcome_in_r(ledger: Ledger) -> None:
    chain = build_chain()
    for r in chain.records():
        ledger.record(r)
    assert trade_outcomes(ledger) == []  # still open
    risk = (chain.proposal.entry_price - chain.proposal.stop_price) * chain.position.amount
    closed = chain.position.model_copy(
        update={
            "id": chain.position.id.__class__(int=chain.position.id.int + 1),
            "recorded_at": T0 + timedelta(hours=5),
            "status": PositionStatus.CLOSED,
            "exit_price": Decimal("61200"),
            "realised_pnl": risk * 2,
        }
    )
    ledger.record(closed)
    (o,) = trade_outcomes(ledger)
    assert o.r_multiple == pytest.approx(2.0)
    assert o.score == float(chain.evaluation.score)
    assert o.strategy_key == chain.strategy.strategy_key
    assert o.regime == chain.regime.label.value
    assert len(snapshots(ledger)) == 1


def test_rejections_are_counted_by_failed_check(ledger: Ledger) -> None:
    chain = build_chain()
    for r in chain.records():
        ledger.record(r)
    ledger.record(
        RiskDecision(
            recorded_at=T0 + timedelta(minutes=1),
            proposal_id=chain.proposal.id,
            config_version_id=chain.config.id,
            engine_version="1.0.0",
            outcome=RiskOutcome.REJECTED,
            checks=[
                RiskCheckResult(code="PER_ASSET_CAP", passed=False, detail="x"),
                RiskCheckResult(code="SPREAD", passed=True, detail="ok"),
            ],
        )
    )
    assert rejection_counts(ledger) == {"PER_ASSET_CAP": 1}
