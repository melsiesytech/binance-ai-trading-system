"""The deterministic risk evaluator (RISK_MANAGEMENT_SPECIFICATION.md).

``evaluate`` is pure: no database, network, Freqtrade or ML. Every check runs and is
listed; the outcome is the most severe failed check. Any exception, including
inconsistent inputs, gives ``REJECTED / RISK_ENGINE_FAULT`` and never an approval.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from decimal import Decimal

from trading_system.config.risk import RiskConfig
from trading_system.data.quality import timeframe_delta
from trading_system.domain.decisions import RiskCheckResult, RiskDecision, TradeProposal
from trading_system.domain.enums import DataQualityStatus, RiskOutcome, StrategyStatus
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.domain.risk_inputs import MarketSnapshot, RiskContext
from trading_system.risk.checks import CHECKS, OUTCOME_FOR
from trading_system.risk.sizing import size_position

ENGINE_VERSION = "1.1.0"

CORRELATION_LIMIT = Decimal("0.8")
"""Provisional (plan for Phase 4): an open trade more correlated than this with the
proposal's pair rejects the entry. It cannot bind while max positions is 1."""

_ZERO = Decimal(0)


def _check(
    code: str,
    passed: bool,
    detail: str,
    measured: Decimal | None = None,
    limit: Decimal | None = None,
) -> RiskCheckResult:
    return RiskCheckResult(code=code, passed=passed, measured=measured, limit=limit, detail=detail)


def _consistent_inputs(
    proposal: TradeProposal,
    market: MarketSnapshot,
    context: RiskContext,
    now: datetime,
) -> timedelta:
    """Raise on inputs that do not describe the same decision; return the candle length."""
    if market.pair.pair != proposal.pair:
        raise ValueError(f"market is for {market.pair.pair}, proposal for {proposal.pair}")
    if market.timeframe != proposal.timeframe:
        raise ValueError("market and proposal timeframes differ")
    if context.strategy.id != proposal.strategy_definition_id:
        raise ValueError("the proposal's strategy row is not the current one")
    candle: timedelta = timeframe_delta(proposal.timeframe).to_pytimedelta()
    if market.last_closed_candle_open + candle > now:
        raise ValueError("market's last closed candle closes after now (look-ahead)")
    if proposal.candle_open_time + candle > now:
        raise ValueError("proposal's candle closes after now (look-ahead)")
    return candle


def _loss_streak(context: RiskContext) -> int:
    streak = 0
    for result in context.recent_results:
        if result.pnl >= 0:
            break
        streak += 1
    return streak


def _run_checks(
    proposal: TradeProposal,
    portfolio: PortfolioSnapshot,
    market: MarketSnapshot,
    context: RiskContext,
    config: RiskConfig,
    now: datetime,
) -> tuple[list[RiskCheckResult], Decimal, dict[str, str]]:
    candle = _consistent_inputs(proposal, market, context, now)
    equity = portfolio.equity
    open_notional = sum((t.notional for t in context.open_trades), _ZERO)
    sizing = size_position(
        equity=equity,
        available_cash=portfolio.available_cash,
        open_notional=open_notional,
        entry_price=proposal.entry_price,
        stop_price=proposal.stop_price,
        pair=market.pair,
        config=config,
    )
    order_value = sizing.amount * proposal.entry_price
    pair_notional = sum((t.notional for t in context.open_trades if t.pair == proposal.pair), _ZERO)
    open_count = max(len(context.open_trades), portfolio.open_positions)

    age = Decimal(int((now - (proposal.candle_open_time + candle)).total_seconds()))
    fresh_limit = Decimal(int(candle.total_seconds()) + config.data_grace_seconds)
    on_last_candle = market.last_closed_candle_open == proposal.candle_open_time

    flagged = sorted(k for k, v in market.fundamental_flags.items() if v != "CLEAR")
    daily = (portfolio.day_start_equity - equity) / portfolio.day_start_equity
    weekly = (portfolio.week_start_equity - equity) / portfolio.week_start_equity
    drawdown = (portfolio.peak_equity - equity) / portfolio.peak_equity
    streak = _loss_streak(context)
    cooling = streak >= config.consecutive_loss_limit and now < context.recent_results[
        0
    ].closed_at + timedelta(hours=config.consecutive_loss_cooldown_hours)
    spread = (market.ask - market.bid) / ((market.ask + market.bid) / 2)
    open_pairs = {t.pair for t in context.open_trades}
    correlation = max((context.correlations.get(p, _ZERO) for p in open_pairs), default=_ZERO)
    strategy = context.strategy
    regime = context.regime
    status_ok = strategy.eligible or (
        context.research
        and strategy.enabled
        and strategy.status in (StrategyStatus.DRAFT, StrategyStatus.BACKTESTED)
    )

    checks = [
        _check("TRADING_MODE", context.trading_mode == "paper", f"mode {context.trading_mode}"),
        _check(
            "EMERGENCY_STOP",
            not context.emergency_stop,
            f"emergency stop set: {context.emergency_stop}",
        ),
        _check(
            "DATA_STATUS", market.quality is DataQualityStatus.OK, f"data status {market.quality}"
        ),
        _check(
            "DATA_FRESH",
            age <= fresh_limit and on_last_candle,
            f"seconds since proposal candle closed; on last closed candle: {on_last_candle}",
            age,
            fresh_limit,
        ),
        _check(
            "ALLOWLIST",
            proposal.pair in context.allowlist and market.pair.active,
            f"{proposal.pair} allowlisted: {proposal.pair in context.allowlist}, "
            f"active: {market.pair.active}",
        ),
        _check(
            "STRATEGY_ELIGIBLE",
            status_ok and proposal.timeframe in strategy.timeframes,
            f"{strategy.strategy_key} {strategy.version} {strategy.status}, "
            f"enabled {strategy.enabled}, research {context.research}",
        ),
        _check(
            "FUNDAMENTAL_BLOCK",
            not flagged,
            f"blocking or unknown flags: {flagged}",
            Decimal(len(flagged)),
            _ZERO,
        ),
        _check(
            "REGIME_CONFIDENT",
            not regime.abstained and regime.valid_until > now,
            f"regime {regime.label} valid until {regime.valid_until.isoformat()}",
        ),
        _check(
            "DUPLICATE_PROPOSAL",
            proposal.idempotency_key not in context.existing_proposal_keys,
            "pair + strategy + candle already proposed",
        ),
        _check("PAIR_ALREADY_OPEN", proposal.pair not in open_pairs, f"{proposal.pair} open"),
        _check(
            "MAX_POSITIONS",
            open_count < config.max_concurrent_positions,
            "open + pending positions",
            Decimal(open_count),
            Decimal(config.max_concurrent_positions),
        ),
        _check(
            "PER_ASSET_CAP",
            (pair_notional + order_value) / equity <= config.max_allocation_per_asset,
            "pair notional ÷ equity",
            (pair_notional + order_value) / equity,
            config.max_allocation_per_asset,
        ),
        _check(
            "TOTAL_EXPOSURE",
            (open_notional + order_value) / equity <= config.max_total_exposure,
            "open notional ÷ equity",
            (open_notional + order_value) / equity,
            config.max_total_exposure,
        ),
        _check(
            "DAILY_LOSS",
            daily < config.daily_loss_limit,
            "loss since 00:00 UTC ÷ day-start equity",
            daily,
            config.daily_loss_limit,
        ),
        _check(
            "WEEKLY_LOSS",
            weekly < config.weekly_loss_limit,
            "loss since Monday 00:00 UTC ÷ week-start equity",
            weekly,
            config.weekly_loss_limit,
        ),
        _check(
            "DRAWDOWN_BREAKER",
            drawdown < config.max_drawdown and not context.breaker_latched,
            f"(peak − equity) ÷ peak; breaker latched: {context.breaker_latched}",
            drawdown,
            config.max_drawdown,
        ),
        _check(
            "CONSECUTIVE_LOSS_COOLDOWN",
            not cooling,
            f"consecutive losses; cooldown {config.consecutive_loss_cooldown_hours}h "
            "after the last",
            Decimal(streak),
            Decimal(config.consecutive_loss_limit),
        ),
        _check(
            "SPREAD",
            spread <= config.spread_limit,
            "(ask − bid) ÷ mid",
            spread,
            config.spread_limit,
        ),
        _check(
            "SLIPPAGE",
            market.est_slippage <= config.slippage_limit,
            "estimated slippage",
            market.est_slippage,
            config.slippage_limit,
        ),
        _check(
            "PRECISION",
            sizing.amount > 0 and proposal.entry_price % market.pair.price_step == 0,
            f"amount {sizing.amount} on step {market.pair.amount_step}; "
            f"price on step {market.pair.price_step}",
        ),
        _check(
            "MIN_NOTIONAL",
            not sizing.below_min_notional,
            "amount × entry price; never rounded up",
            order_value,
            market.pair.min_notional,
        ),
        _check(
            "AVAILABLE_BALANCE",
            portfolio.available_cash > 0 and order_value <= portfolio.available_cash,
            "order value vs available cash",
            order_value,
            portfolio.available_cash,
        ),
        _check(
            "CORRELATED_EXPOSURE",
            correlation <= CORRELATION_LIMIT,
            "highest correlation with an open trade",
            correlation,
            CORRELATION_LIMIT,
        ),
        _check("STATE_CONSISTENT", portfolio.state_consistent, "ledger and Freqtrade agree"),
    ]
    inputs = {
        "equity": str(equity),
        "available_cash": str(portfolio.available_cash),
        "open_notional": str(open_notional),
        "entry_price": str(proposal.entry_price),
        "stop_price": str(proposal.stop_price),
        "bid": str(market.bid),
        "ask": str(market.ask),
        "sizing_binding": sizing.binding,
        "sizing_notional": str(sizing.notional),
        "amount": str(sizing.amount),
        "slippage_limit": str(config.slippage_limit),
        "research": str(context.research).lower(),
        "now": now.isoformat(),
    }
    return checks, order_value, inputs


def evaluate(
    proposal: TradeProposal,
    portfolio: PortfolioSnapshot,
    market: MarketSnapshot,
    context: RiskContext,
    config: RiskConfig,
    config_version_id: uuid.UUID,
    now: datetime,
) -> RiskDecision:
    def decide(
        checks: list[RiskCheckResult], notional: Decimal | None, inputs: dict[str, str]
    ) -> RiskDecision:
        failed = [CHECKS[c.code] for c in checks if not c.passed]
        outcome = OUTCOME_FOR[max(failed)] if failed else RiskOutcome.APPROVED
        return RiskDecision(
            recorded_at=now,
            proposal_id=proposal.id,
            config_version_id=config_version_id,
            engine_version=ENGINE_VERSION,
            outcome=outcome,
            checks=checks,
            approved_notional=None if failed else notional,
            inputs=inputs,
        )

    try:
        checks, notional, inputs = _run_checks(proposal, portfolio, market, context, config, now)
        return decide(checks, notional, inputs)
    except Exception as exc:  # fail closed: any fault is a rejection, never an approval
        fault = _check("RISK_ENGINE_FAULT", False, f"{type(exc).__name__}: {exc}"[:500])
        return decide([fault], None, {"now": now.isoformat()})
