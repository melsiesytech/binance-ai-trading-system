from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from trading_system.domain.enums import DataQualityStatus, RiskOutcome, StrategyStatus
from trading_system.domain.types import (
    Amount,
    Money,
    Pair,
    Price,
    Ratio,
    Record,
    Timeframe,
    UtcDatetime,
)

T0 = datetime(2026, 1, 1, 12, tzinfo=UTC)


class _M(BaseModel):
    at: UtcDatetime | None = None
    money: Money | None = None
    price: Price | None = None
    amount: Amount | None = None
    ratio: Ratio | None = None
    pair: Pair | None = None
    tf: Timeframe | None = None


def test_naive_datetime_refused() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        _M(at=datetime(2026, 1, 1, 12))


def test_aware_datetime_normalised_to_utc() -> None:
    cairo = timezone(timedelta(hours=2))
    m = _M(at=datetime(2026, 1, 1, 14, tzinfo=cairo))
    assert m.at == T0
    assert m.at is not None and m.at.utcoffset() == timedelta(0)
    assert m.at.tzinfo is UTC


@pytest.mark.parametrize("field", ["money", "price", "amount", "ratio"])
@pytest.mark.parametrize("value", [0.1, True, 1])
def test_decimals_refuse_float_bool_int(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        _M(**{field: value})


def test_decimals_accept_quoted_and_decimal() -> None:
    m = _M(money="-1.5", price=Decimal("2"), amount="0", ratio="0.25")
    assert m.money == Decimal("-1.5")
    assert m.ratio == Decimal("0.25")


@pytest.mark.parametrize("field, value", [("amount", "-1"), ("price", "0"), ("ratio", "1.01")])
def test_decimal_bounds(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        _M(**{field: value})


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_decimal_refused(value: str) -> None:
    with pytest.raises(ValidationError):
        _M(money=value)


@pytest.mark.parametrize("pair", ["BTC/USDT:USDT", "btc/usdt", "BTC/EUR", "BTCUSDT", "/USDT"])
def test_bad_pairs_refused(pair: str) -> None:
    with pytest.raises(ValidationError):
        _M(pair=pair)


def test_pair_accepted() -> None:
    assert _M(pair="BTC/USDT").pair == "BTC/USDT"


def test_timeframe_validated() -> None:
    assert _M(tf="1h").tf == "1h"
    with pytest.raises(ValidationError):
        _M(tf="1M")


class _R(Record):
    note: str


def test_record_frozen_with_id_and_utc_time() -> None:
    r = _R(recorded_at=T0, note="x")
    assert r.id.version == 4
    with pytest.raises(ValidationError):
        r.note = "y"  # type: ignore[misc]
    assert _R(recorded_at=T0, note="x").id != r.id


def test_record_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        _R(recorded_at=T0, note="x", other=1)  # type: ignore[call-arg]


def test_record_requires_aware_recorded_at() -> None:
    with pytest.raises(ValidationError):
        _R(recorded_at=datetime(2026, 1, 1), note="x")


def test_enums_exact_values() -> None:
    assert [o.value for o in RiskOutcome] == ["APPROVED", "REJECTED", "DEFERRED", "REQUIRES_REVIEW"]
    assert [s.value for s in StrategyStatus] == [
        "DRAFT",
        "BACKTESTED",
        "VALIDATED",
        "SCREENED",
        "CONFIRMED",
        "PAPER",
        "SUSPENDED",
        "RETIRED",
    ]
    assert DataQualityStatus.OK.value == "OK"
