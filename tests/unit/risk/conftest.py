from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from trading_system.config.risk import RiskConfig, load_risk_config
from trading_system.domain.decisions import RiskDecision, TradeProposal
from trading_system.domain.enums import (
    DataQualityStatus,
    RegimeLabel,
    StrategyStatus,
)
from trading_system.domain.intelligence import (
    RegimeClassification,
    StrategyDefinition,
)
from trading_system.domain.market import TradingPair
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.domain.risk_inputs import MarketSnapshot, RiskContext

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="session")
def risk_config() -> RiskConfig:
    return load_risk_config(ROOT / "config" / "risk" / "provisional.yaml")


# --- a fully valid evaluation scenario ---

CANDLE = datetime(2026, 12, 1, 10, tzinfo=UTC)
NOW = CANDLE + timedelta(hours=1, seconds=30)
CONFIG_VERSION_ID = uuid.UUID(int=7)


def _strategy() -> StrategyDefinition:
    return StrategyDefinition(
        recorded_at=CANDLE - timedelta(days=30),
        strategy_key="trend-ema",
        name="Trend EMA",
        version="1.0.0",
        category="trend_following",
        description="baseline",
        supported_regimes=[RegimeLabel.TREND_UP],
        timeframes=["1h"],
        parameters={},
        code_hash="a" * 64,
        status=StrategyStatus.VALIDATED,
        enabled=True,
        config_version_id=CONFIG_VERSION_ID,
    )


def _proposal(strategy: StrategyDefinition) -> TradeProposal:
    return TradeProposal(
        recorded_at=NOW,
        opportunity_id=uuid.UUID(int=1),
        strategy_definition_id=strategy.id,
        pair="BTC/USDT",
        timeframe="1h",
        candle_open_time=CANDLE,
        entry_price=Decimal("100"),
        stop_price=Decimal("98"),
        proposed_notional=Decimal("11"),
        idempotency_key=TradeProposal.key_for("trend-ema", "1.0.0", "BTC/USDT", "1h", CANDLE),
    )


def _portfolio(**kw: Any) -> PortfolioSnapshot:
    base: dict[str, Any] = {
        "recorded_at": NOW,
        "as_of": NOW,
        "cash": "100",
        "positions_value": "0",
        "equity": "100",
        "available_cash": "100",
        "realised_pnl": "0",
        "unrealised_pnl": "0",
        "fees_paid": "0",
        "peak_equity": "100",
        "day_start_equity": "100",
        "week_start_equity": "100",
        "open_positions": 0,
        "state_consistent": True,
    }
    return PortfolioSnapshot(**(base | kw))


def _market(**kw: Any) -> MarketSnapshot:
    base: dict[str, Any] = {
        "pair": TradingPair(
            pair="BTC/USDT",
            base="BTC",
            price_step=Decimal("0.01"),
            amount_step=Decimal("0.00001"),
            min_notional=Decimal("5"),
        ),
        "timeframe": "1h",
        "quality": DataQualityStatus.OK,
        "last_closed_candle_open": CANDLE,
        "bid": "99.99",
        "ask": "100.01",
        "est_slippage": "0.0005",
        "fundamental_flags": {"delisting": "CLEAR"},
    }
    return MarketSnapshot(**(base | kw))


def _context(strategy: StrategyDefinition, **kw: Any) -> RiskContext:
    base: dict[str, Any] = {
        "trading_mode": "paper",
        "emergency_stop": False,
        "breaker_latched": False,
        "allowlist": frozenset({"BTC/USDT", "ETH/USDT"}),
        "strategy": strategy,
        "regime": RegimeClassification(
            recorded_at=CANDLE + timedelta(hours=1),
            feature_snapshot_id=uuid.UUID(int=2),
            model_version_id=uuid.UUID(int=3),
            label=RegimeLabel.TREND_UP,
            confidence=Decimal("0.8"),
            valid_until=NOW + timedelta(hours=3),
        ),
        "open_trades": [],
        "existing_proposal_keys": frozenset(),
        "recent_results": [],
        "correlations": {},
    }
    return RiskContext(**(base | kw))


@dataclass
class Scenario:
    config: RiskConfig
    strategy: StrategyDefinition = field(default_factory=_strategy)
    now: datetime = NOW
    proposal: TradeProposal = None  # type: ignore[assignment]
    portfolio: PortfolioSnapshot = field(default_factory=_portfolio)
    market: MarketSnapshot = field(default_factory=_market)
    context: RiskContext = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.proposal = self.proposal or _proposal(self.strategy)
        self.context = self.context or _context(self.strategy)

    def run(self) -> RiskDecision:
        from trading_system.risk.engine import evaluate

        return evaluate(
            self.proposal,
            self.portfolio,
            self.market,
            self.context,
            self.config,
            CONFIG_VERSION_ID,
            self.now,
        )

    def portfolio_with(self, **kw: Any) -> Scenario:
        return replace(self, portfolio=_portfolio(**kw))

    def market_with(self, **kw: Any) -> Scenario:
        return replace(self, market=_market(**kw))

    def context_with(self, **kw: Any) -> Scenario:
        return replace(self, context=_context(kw.pop("strategy", self.strategy), **kw))

    def proposal_with(self, **kw: Any) -> Scenario:
        return replace(self, proposal=self.proposal.model_copy(update=kw))


@pytest.fixture
def scenario(risk_config: RiskConfig) -> Scenario:
    return Scenario(config=risk_config)
