"""RiskGate: the impure shell around the pure evaluator (RISK_MANAGEMENT_SPECIFICATION.md,
"Audit" and "Fail closed").

It builds the ``RiskContext`` from the ledger, evaluates, records a breaker trip and the
decision, and only then returns. Any failure returns an unrecorded
``REJECTED / RISK_ENGINE_FAULT`` decision, so nothing is approved unless it is stored.
A retried proposal (same idempotency key) gets its stored decision back.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import structlog

from trading_system.config.risk import RiskConfig, config_hash
from trading_system.data.quality import timeframe_delta
from trading_system.domain.decisions import (
    Opportunity,
    RiskCheckResult,
    RiskDecision,
    TradeProposal,
)
from trading_system.domain.enums import OrderSide, PositionStatus, RiskOutcome
from trading_system.domain.execution import Order, Position
from trading_system.domain.intelligence import (
    RegimeClassification,
    StrategyDefinition,
    StrategyEvaluation,
)
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.domain.risk_inputs import ClosedResult, MarketSnapshot, OpenTrade, RiskContext
from trading_system.domain.types import Record
from trading_system.domain.versions import ConfigVersion
from trading_system.persistence.ledger import Ledger
from trading_system.risk import controls
from trading_system.risk.checks import CHECKS, OUTCOME_FOR
from trading_system.risk.engine import ENGINE_VERSION, evaluate

_log = structlog.get_logger(__name__)
_NO_CONFIG = uuid.UUID(int=0)


def _safe_now(now: datetime) -> datetime:
    return now if now.tzinfo is not None and now.utcoffset() is not None else datetime.now(UTC)


def _need[R: Record](ledger: Ledger, model: type[R], record_id: uuid.UUID) -> R:
    found = ledger.get(model, record_id)
    if found is None:
        raise LookupError(f"{model.__name__} {record_id} not in the ledger")
    return found


class RiskGate:
    def __init__(
        self,
        ledger: Ledger,
        config: RiskConfig,
        allowlist: Iterable[str],
        *,
        trading_mode: str,
        research: bool = False,
    ) -> None:
        self._ledger = ledger
        self._config = config
        self._allowlist = frozenset(allowlist)
        self._trading_mode = trading_mode
        self._research = research
        self._config_version_id: uuid.UUID | None = None

    @property
    def research(self) -> bool:
        """True only for backtest research runs (``guard.research_allowed``)."""
        return self._research

    def assess(
        self,
        proposal: TradeProposal,
        portfolio: PortfolioSnapshot,
        market: MarketSnapshot,
        now: datetime,
        correlations: Mapping[str, Decimal] | None = None,
    ) -> RiskDecision:
        """``correlations``: each other pair's correlation with the proposal's pair. An
        open trade whose pair is missing counts as fully correlated (fail closed)."""
        try:
            return self._assess(proposal, portfolio, market, now, correlations or {})
        except Exception as exc:  # fail closed: never an approval, never silent
            _log.error(
                "risk_gate_fault",
                proposal_id=str(proposal.id),
                pair=proposal.pair,
                error=f"{type(exc).__name__}: {exc}"[:500],
            )
            fault = RiskCheckResult(
                code="RISK_ENGINE_FAULT",
                passed=False,
                detail=f"gate: {type(exc).__name__}: {exc}"[:500],
            )
            return RiskDecision(
                recorded_at=_safe_now(now),
                proposal_id=proposal.id,
                config_version_id=self._config_version_id or _NO_CONFIG,
                engine_version=ENGINE_VERSION,
                outcome=RiskOutcome.REJECTED,
                checks=[fault],
            )

    # -- internals ---------------------------------------------------------------------

    def _assess(
        self,
        proposal: TradeProposal,
        portfolio: PortfolioSnapshot,
        market: MarketSnapshot,
        now: datetime,
        correlations: Mapping[str, Decimal],
    ) -> RiskDecision:
        config_id = self._config_id(now)
        stored = self._ledger.record(proposal)  # idempotent: a retry returns the first row
        prior = self._ledger.latest(RiskDecision, proposal_id=stored.id)
        if prior is not None:
            return self._revoke_if_stopped(prior, config_id, now)
        context = self._context(stored, now, correlations)
        decision = evaluate(stored, portfolio, market, context, self._config, config_id, now)
        if self._trips_breaker(decision, context):
            drawdown = next(c for c in decision.checks if c.code == "DRAWDOWN_BREAKER")
            controls.trip_breaker(
                self._ledger,
                "drawdown breaker",
                now,
                {"drawdown": str(drawdown.measured), "limit": str(drawdown.limit)},
            )
        self._ledger.record(decision)
        # two racing callers may both store a decision: both return the newest one
        return self._ledger.latest(RiskDecision, proposal_id=stored.id) or decision

    def _revoke_if_stopped(
        self, prior: RiskDecision, config_id: uuid.UUID, now: datetime
    ) -> RiskDecision:
        """A stored approval is only good while the emergency stop and breaker are clear."""
        if prior.outcome is not RiskOutcome.APPROVED:
            return prior
        stop = controls.emergency_stop_active(self._ledger)
        breaker = controls.breaker_latched(self._ledger)
        if not stop and not breaker:
            return prior
        checks = [
            RiskCheckResult(code="EMERGENCY_STOP", passed=not stop, detail="re-checked on retry"),
            RiskCheckResult(
                code="DRAWDOWN_BREAKER", passed=not breaker, detail="re-checked on retry"
            ),
        ]
        worst = max(CHECKS[c.code] for c in checks if not c.passed)
        revoked = RiskDecision(
            recorded_at=max(now, prior.recorded_at + timedelta(microseconds=1)),
            proposal_id=prior.proposal_id,
            config_version_id=config_id,
            engine_version=ENGINE_VERSION,
            outcome=OUTCOME_FOR[worst],
            checks=checks,
            inputs={"revokes": str(prior.id), "now": now.isoformat()},
        )
        return self._ledger.record(revoked)

    @staticmethod
    def _trips_breaker(decision: RiskDecision, context: RiskContext) -> bool:
        return not context.breaker_latched and any(
            c.code == "DRAWDOWN_BREAKER" and not c.passed for c in decision.checks
        )

    def _config_id(self, now: datetime) -> uuid.UUID:
        if self._config_version_id is None:
            existing = self._ledger.latest(
                ConfigVersion, kind="risk", config_hash=config_hash(self._config)
            )
            version = existing or self._ledger.record(ConfigVersion.for_risk(self._config, now))
            self._config_version_id = version.id
        return self._config_version_id

    def _context(
        self, proposal: TradeProposal, now: datetime, correlations: Mapping[str, Decimal]
    ) -> RiskContext:
        ledger = self._ledger
        row = _need(ledger, StrategyDefinition, proposal.strategy_definition_id)
        strategy = ledger.latest(StrategyDefinition, strategy_key=row.strategy_key) or row
        opportunity = _need(ledger, Opportunity, proposal.opportunity_id)
        evaluation = _need(ledger, StrategyEvaluation, opportunity.evaluation_id)
        regime = _need(ledger, RegimeClassification, evaluation.regime_id)

        positions = ledger.current_positions()
        open_trades = [
            OpenTrade(
                pair=p.pair,
                notional=p.amount * p.avg_entry_price,
                strategy_key=self._strategy_key_of(p.entry_order_id),
            )
            for p in positions
            if p.status is PositionStatus.OPEN
        ] + self._pending_entries(proposal, now)
        closed = sorted(
            (p for p in positions if p.status is PositionStatus.CLOSED),
            key=lambda p: (p.recorded_at, p.id.int),
            reverse=True,
        )[: self._config.consecutive_loss_limit]
        recent = [
            ClosedResult(closed_at=p.recorded_at, pnl=p.realised_pnl)
            for p in closed
            if p.realised_pnl is not None
        ]
        return RiskContext(
            trading_mode=self._trading_mode,
            emergency_stop=controls.emergency_stop_active(ledger),
            breaker_latched=controls.breaker_latched(ledger),
            allowlist=self._allowlist,
            strategy=strategy,
            regime=regime,
            open_trades=open_trades,
            existing_proposal_keys=frozenset(),  # a stored key returns its decision above
            recent_results=recent,
            correlations={
                t.pair: correlations.get(t.pair, Decimal(1))
                for t in open_trades
                if t.pair != proposal.pair
            },
            research=self._research,
        )

    def _pending_entries(self, proposal: TradeProposal, now: datetime) -> list[OpenTrade]:
        """Approvals from the last candle that have no entry order yet count as positions
        (spec: open + pending-entry trades). Older approvals have expired."""
        candle = timeframe_delta(proposal.timeframe).to_pytimedelta()
        pending: list[OpenTrade] = []
        seen: set[uuid.UUID] = set()
        for d in self._ledger.recorded_since(RiskDecision, now - candle):
            if d.proposal_id == proposal.id or d.proposal_id in seen:
                continue
            seen.add(d.proposal_id)
            current = self._ledger.latest(RiskDecision, proposal_id=d.proposal_id)
            if current is None or current.outcome is not RiskOutcome.APPROVED:
                continue
            order = self._ledger.latest(Order, proposal_id=d.proposal_id)
            if order is not None and self._ledger.latest(Position, entry_order_id=order.id):
                continue  # consumed: its position (open or closed) is counted elsewhere
            other = _need(self._ledger, TradeProposal, d.proposal_id)
            strategy = _need(self._ledger, StrategyDefinition, other.strategy_definition_id)
            pending.append(
                OpenTrade(
                    pair=other.pair,
                    notional=current.approved_notional or Decimal(0),
                    strategy_key=strategy.strategy_key,
                )
            )
        return pending

    def _strategy_key_of(self, order_id: uuid.UUID) -> str:
        order = _need(self._ledger, Order, order_id)
        if order.side is not OrderSide.BUY or order.proposal_id is None:
            raise LookupError(f"entry order {order_id} is not a proposal's buy")
        proposal = _need(self._ledger, TradeProposal, order.proposal_id)
        return _need(self._ledger, StrategyDefinition, proposal.strategy_definition_id).strategy_key
