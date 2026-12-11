import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from trading_system.domain.enums import OrderSide, OrderStatus, PositionStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.execution import Fill, Order, Position, advance
from trading_system.domain.intelligence import InvalidTransition
from trading_system.domain.portfolio import PerformanceRecord, PortfolioSnapshot

T0 = datetime(2026, 1, 1, 12, tzinfo=UTC)
T1 = T0 + timedelta(minutes=1)
ID = uuid.uuid4


def _snap(**kw: Any) -> PortfolioSnapshot:
    base: dict[str, Any] = {
        "recorded_at": T0,
        "as_of": T0,
        "cash": "80",
        "positions_value": "20",
        "equity": "100",
        "available_cash": "80",
        "realised_pnl": "0",
        "unrealised_pnl": "0",
        "fees_paid": "0.02",
        "peak_equity": "100",
        "day_start_equity": "100",
        "week_start_equity": "100",
        "open_positions": 1,
        "state_consistent": True,
    }
    return PortfolioSnapshot(**(base | kw))


def test_snapshot_ok() -> None:
    assert _snap().equity == _snap().cash + _snap().positions_value


@pytest.mark.parametrize(
    "kw",
    [
        {"equity": "99"},
        {"peak_equity": "99.99"},
        {"available_cash": "80.01"},
        {"fees_paid": "-0.01"},
        {"open_positions": -1},
        {"cash": "-1", "equity": "19"},
    ],
)
def test_snapshot_invariants(kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _snap(**kw)


def _order(**kw: Any) -> Order:
    base: dict[str, Any] = {
        "recorded_at": T0,
        "proposal_id": ID(),
        "freqtrade_trade_id": 1,
        "freqtrade_order_id": "dry_run_buy_1",
        "pair": "BTC/USDT",
        "side": OrderSide.BUY,
        "status": OrderStatus.OPEN,
        "price": "100",
        "amount": "0.2",
        "filled": "0",
    }
    return Order(**(base | kw))


def test_order_filled_not_above_amount() -> None:
    with pytest.raises(ValidationError):
        _order(filled="0.3")


def test_entry_order_needs_proposal() -> None:
    with pytest.raises(ValidationError):
        _order(proposal_id=None)
    _order(side=OrderSide.SELL, proposal_id=None)


def test_status_must_match_filled() -> None:
    with pytest.raises(ValidationError):
        _order(status=OrderStatus.FILLED, filled="0.1")
    with pytest.raises(ValidationError):
        _order(status=OrderStatus.PARTIALLY_FILLED, filled="0")


def test_advance_happy_path() -> None:
    o = _order()
    p = advance(o, OrderStatus.PARTIALLY_FILLED, "0.1", T1)
    f = advance(p, OrderStatus.FILLED, "0.2", T1 + timedelta(minutes=1))
    assert (p.status, f.status) == (OrderStatus.PARTIALLY_FILLED, OrderStatus.FILLED)
    assert len({o.id, p.id, f.id}) == 3
    assert f.freqtrade_order_id == o.freqtrade_order_id


@pytest.mark.parametrize(
    "frm, filled, to, new_filled",
    [
        (OrderStatus.FILLED, "0.2", OrderStatus.OPEN, "0"),
        (OrderStatus.CANCELLED, "0", OrderStatus.OPEN, "0"),
        (OrderStatus.REJECTED, "0", OrderStatus.FILLED, "0.2"),
        (OrderStatus.PARTIALLY_FILLED, "0.1", OrderStatus.PARTIALLY_FILLED, "0.05"),
        (OrderStatus.PARTIALLY_FILLED, "0.1", OrderStatus.REJECTED, "0.1"),
    ],
)
def test_advance_forbidden(frm: OrderStatus, filled: str, to: OrderStatus, new_filled: str) -> None:
    with pytest.raises(InvalidTransition):
        advance(_order(status=frm, filled=filled), to, new_filled, T1)


def test_advance_time_not_backwards() -> None:
    with pytest.raises(InvalidTransition):
        advance(_order(), OrderStatus.CANCELLED, "0", T0 - timedelta(seconds=1))


def test_fill_bounds() -> None:
    Fill(
        recorded_at=T0,
        order_id=ID(),
        price="100",
        amount="0.1",
        fee="0.01",
        fee_currency="USDT",
        filled_at=T0,
    )
    with pytest.raises(ValidationError):
        Fill(
            recorded_at=T0,
            order_id=ID(),
            price="100",
            amount="0",
            fee="0",
            fee_currency="USDT",
            filled_at=T0,
        )
    with pytest.raises(ValidationError):
        Fill(
            recorded_at=T0,
            order_id=ID(),
            price="100",
            amount="0.1",
            fee="-1",
            fee_currency="USDT",
            filled_at=T0,
        )


def _position(**kw: Any) -> Position:
    base: dict[str, Any] = {
        "recorded_at": T0,
        "freqtrade_trade_id": 1,
        "pair": "BTC/USDT",
        "status": PositionStatus.OPEN,
        "entry_order_id": ID(),
        "amount": "0.2",
        "avg_entry_price": "100",
        "stop_price": "97",
    }
    return Position(**(base | kw))


def test_position_open_closed_rules() -> None:
    _position()
    _position(status=PositionStatus.CLOSED, exit_price="101", realised_pnl="0.18")
    with pytest.raises(ValidationError):
        _position(status=PositionStatus.CLOSED)
    with pytest.raises(ValidationError):
        _position(exit_price="101")


def test_performance_record_period() -> None:
    PerformanceRecord(
        recorded_at=T0,
        strategy_definition_id=ID(),
        period_start=T0,
        period_end=T1,
        trades=0,
        net_pnl="0",
        fees="0",
        max_drawdown="0",
    )
    with pytest.raises(ValidationError):
        PerformanceRecord(
            recorded_at=T0,
            strategy_definition_id=ID(),
            period_start=T1,
            period_end=T0,
            trades=0,
            net_pnl="0",
            fees="0",
            max_drawdown="0",
        )


def test_system_event() -> None:
    e = SystemEvent(recorded_at=T0, kind="startup", payload={"version": "0.1.0"})
    assert e.kind == "startup"


def test_advance_must_be_strictly_later() -> None:
    with pytest.raises(InvalidTransition):
        advance(_order(), OrderStatus.CANCELLED, "0", T0)
