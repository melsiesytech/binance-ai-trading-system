"""Builds the ``PortfolioSnapshot`` the risk engine reads (PORTFOLIO_MANAGEMENT_SPECIFICATION.md).

Pure arithmetic on what the caller observed: cash, marked open positions and closed trades.
Boundaries are UTC: the day starts at 00:00 and the week on Monday 00:00.

Peak equity (owner decision D-27, "reset sets a new peak"): the highest equity seen since
the latest breaker reset. The caller passes ``reset_baseline`` only when a reset is newer
than ``previous``; the baseline then replaces the old peak.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.domain.types import fit_scale


@dataclass(frozen=True)
class MarkedPosition:
    pair: str
    amount: Decimal
    avg_entry_price: Decimal
    mark_price: Decimal  # last closed candle's close
    opened_at: datetime

    @property
    def value(self) -> Decimal:
        return self.amount * self.mark_price

    @property
    def unrealised(self) -> Decimal:
        return self.amount * (self.mark_price - self.avg_entry_price)


@dataclass(frozen=True)
class ClosedTrade:
    pair: str
    closed_at: datetime
    realised_pnl: Decimal  # net of fees


def day_start(at: datetime) -> datetime:
    return at.replace(hour=0, minute=0, second=0, microsecond=0)


def week_start(at: datetime) -> datetime:
    return day_start(at) - timedelta(days=at.weekday())


def _period_start_equity(
    boundary: datetime,
    now: datetime,
    equity: Decimal,
    previous: PortfolioSnapshot | None,
    carried: Decimal | None,
    positions: Sequence[MarkedPosition],
    closed: Sequence[ClosedTrade],
) -> Decimal:
    if previous is not None and carried is not None:
        # same period: carry; new period: the last equity observed before the boundary
        return carried if previous.as_of >= boundary else previous.equity
    realised = sum((t.realised_pnl for t in closed if boundary <= t.closed_at <= now), Decimal(0))
    unrealised = sum((p.unrealised for p in positions if p.opened_at >= boundary), Decimal(0))
    return fit_scale(equity - realised - unrealised)


def build_snapshot(
    now: datetime,
    cash: Decimal,
    open_positions: Sequence[MarkedPosition],
    closed: Sequence[ClosedTrade],
    fees_paid: Decimal,
    previous: PortfolioSnapshot | None,
    reset_baseline: Decimal | None,
    consistent: bool,
) -> PortfolioSnapshot:
    if previous is not None and now <= previous.as_of:
        raise ValueError("a snapshot must be later than the previous one")
    # Wallet floats and their products (amount × mark) can carry more than the ledger's
    # 18 decimal places; rounded here, a refused snapshot would stop every later entry.
    cash = fit_scale(cash)
    positions_value = fit_scale(sum((p.value for p in open_positions), Decimal(0)))
    equity = cash + positions_value
    if reset_baseline is not None:
        peak = max(equity, reset_baseline)
    elif previous is not None:
        peak = max(equity, previous.peak_equity)
    else:
        peak = equity
    return PortfolioSnapshot(
        recorded_at=now,
        as_of=now,
        cash=cash,
        positions_value=positions_value,
        equity=equity,
        available_cash=cash,
        realised_pnl=fit_scale(sum((t.realised_pnl for t in closed), Decimal(0))),
        unrealised_pnl=fit_scale(sum((p.unrealised for p in open_positions), Decimal(0))),
        fees_paid=fit_scale(fees_paid),
        peak_equity=peak,
        day_start_equity=_period_start_equity(
            day_start(now),
            now,
            equity,
            previous,
            previous.day_start_equity if previous else None,
            open_positions,
            closed,
        ),
        week_start_equity=_period_start_equity(
            week_start(now),
            now,
            equity,
            previous,
            previous.week_start_equity if previous else None,
            open_positions,
            closed,
        ),
        open_positions=len(open_positions),
        state_consistent=consistent,
    )
