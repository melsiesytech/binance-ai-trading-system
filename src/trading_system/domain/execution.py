"""Orders, fills and positions. Freqtrade's trade DB is the source of truth; these rows
mirror it (keeping Freqtrade's IDs) so decisions can be traced to their outcome."""

from __future__ import annotations

import uuid
from decimal import Decimal

from pydantic import Field, model_validator

from trading_system.domain.enums import OrderSide, OrderStatus, PositionStatus
from trading_system.domain.intelligence import InvalidTransition
from trading_system.domain.types import Amount, Money, Pair, Price, Record, UtcDatetime


class Order(Record):
    """One row per observed order state; the newest row for an order is current."""

    proposal_id: uuid.UUID | None  # required for entries (BUY); None for exits
    freqtrade_trade_id: int = Field(ge=0)
    freqtrade_order_id: str = Field(min_length=1, max_length=100)
    pair: Pair
    side: OrderSide
    status: OrderStatus
    price: Price
    amount: Price
    filled: Amount

    @model_validator(mode="after")
    def _consistent(self) -> Order:
        if self.side is OrderSide.BUY and self.proposal_id is None:
            raise ValueError("an entry (BUY) order must reference its trade proposal")
        if self.filled > self.amount:
            raise ValueError("filled cannot exceed amount")
        s, f = self.status, self.filled
        ok = {
            OrderStatus.OPEN: f == 0,
            OrderStatus.PARTIALLY_FILLED: 0 < f < self.amount,
            OrderStatus.FILLED: f == self.amount,
            OrderStatus.CANCELLED: f < self.amount,
            OrderStatus.REJECTED: f == 0,
        }[s]
        if not ok:
            raise ValueError(f"filled {f} is inconsistent with status {s}")
        return self


_O = OrderStatus
ORDER_TRANSITIONS: frozenset[tuple[OrderStatus, OrderStatus]] = frozenset(
    {
        (_O.OPEN, _O.PARTIALLY_FILLED),
        (_O.OPEN, _O.FILLED),
        (_O.OPEN, _O.CANCELLED),
        (_O.OPEN, _O.REJECTED),
        (_O.PARTIALLY_FILLED, _O.PARTIALLY_FILLED),
        (_O.PARTIALLY_FILLED, _O.FILLED),
        (_O.PARTIALLY_FILLED, _O.CANCELLED),
    }
)


def advance(current: Order, status: OrderStatus, filled: str | Decimal, at: UtcDatetime) -> Order:
    """Return the next state row of an order. Terminal states are final and the filled
    amount never decreases."""
    if (current.status, status) not in ORDER_TRANSITIONS:
        raise InvalidTransition(f"order {current.status} -> {status} is not allowed")
    if at <= current.recorded_at:
        raise InvalidTransition("a new order state must be later than the current one")
    new_filled = Decimal(filled) if isinstance(filled, str) else filled
    if new_filled < current.filled:
        raise InvalidTransition("filled amount cannot decrease")
    if current.status is status and new_filled == current.filled:
        raise InvalidTransition("no change")
    data = current.model_dump() | {
        "id": uuid.uuid4(),
        "recorded_at": at,
        "status": status,
        "filled": str(new_filled),
        "price": str(current.price),
        "amount": str(current.amount),
    }
    return Order.model_validate(data)


class Fill(Record):
    order_id: uuid.UUID
    price: Price
    amount: Price
    fee: Amount
    fee_currency: str = Field(pattern=r"^[A-Z0-9]{2,10}$")
    filled_at: UtcDatetime


class Position(Record):
    """One row per observed position state."""

    freqtrade_trade_id: int = Field(ge=0)
    pair: Pair
    status: PositionStatus
    entry_order_id: uuid.UUID
    amount: Price
    avg_entry_price: Price
    stop_price: Price
    exit_price: Price | None = None
    realised_pnl: Money | None = None

    @model_validator(mode="after")
    def _closed_fields(self) -> Position:
        closed = self.status is PositionStatus.CLOSED
        has_exit = self.exit_price is not None and self.realised_pnl is not None
        none_exit = self.exit_price is None and self.realised_pnl is None
        if closed and not has_exit:
            raise ValueError("a closed position needs exit_price and realised_pnl")
        if not closed and not none_exit:
            raise ValueError("an open position cannot have exit_price or realised_pnl")
        return self
