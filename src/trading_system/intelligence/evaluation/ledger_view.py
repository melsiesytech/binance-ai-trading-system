"""Read closed trades, rejections and snapshots out of a (research) ledger for reports."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime

from trading_system.domain.decisions import RiskDecision
from trading_system.domain.enums import PositionStatus, RiskOutcome
from trading_system.domain.execution import Order
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.intelligence.evaluation.trades import TradeOutcome
from trading_system.persistence.ledger import Ledger

EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


def trade_outcomes(ledger: Ledger) -> list[TradeOutcome]:
    """Every closed position with its ranking score, strategy, regime and result in R
    (realised P&L ÷ the risk taken: (entry − stop) × amount). Positions without a full
    decision lineage are skipped."""
    out = []
    for p in ledger.current_positions():
        if p.status is not PositionStatus.CLOSED or p.realised_pnl is None:
            continue
        order = ledger.get(Order, p.entry_order_id)
        if order is None or order.proposal_id is None:
            continue
        decision = ledger.latest(
            RiskDecision, proposal_id=order.proposal_id, outcome=RiskOutcome.APPROVED
        )
        if decision is None:
            continue
        lin = ledger.lineage(decision.id)
        risk = (lin.proposal.entry_price - lin.proposal.stop_price) * p.amount
        if risk <= 0:
            continue
        out.append(
            TradeOutcome(
                score=float(lin.evaluation.score),
                r_multiple=float(p.realised_pnl / risk),
                strategy_key=lin.strategy.strategy_key,
                regime=lin.regime.label.value,
            )
        )
    return out


def rejection_counts(ledger: Ledger) -> dict[str, int]:
    """How often each risk check failed, over all non-approved decisions."""
    counts: Counter[str] = Counter()
    for d in ledger.recorded_since(RiskDecision, EPOCH):
        if d.outcome is not RiskOutcome.APPROVED:
            counts.update(c.code for c in d.checks if not c.passed)
    return dict(counts)


def snapshots(ledger: Ledger) -> list[PortfolioSnapshot]:
    return list(reversed(ledger.recorded_since(PortfolioSnapshot, EPOCH)))
