from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from sqlalchemy.dialects import postgresql, sqlite

from trading_system.persistence.types import ExactDecimal, UtcDateTime

PG = postgresql.dialect()
LITE = sqlite.dialect()


@pytest.mark.parametrize(
    "value",
    ["15000000000.5", "99999999999999999999.999999999999999999", "0.000000000000000001", "-5"],
)
def test_exact_decimal_accepts_full_designed_range(value: str) -> None:
    d = Decimal(value)
    assert ExactDecimal().process_bind_param(d, PG) == d
    stored = ExactDecimal().process_bind_param(d, LITE)
    assert ExactDecimal().process_result_value(stored, LITE) == d


@pytest.mark.parametrize(
    "value, message",
    [
        ("1E+20", "too large"),
        ("-100000000000000000000", "too large"),
        ("0.0000000000000000001", "decimal places"),
        ("NaN", "finite"),
    ],
)
def test_exact_decimal_refuses_out_of_range(value: str, message: str) -> None:
    for dialect in (PG, LITE):
        with pytest.raises(ValueError, match=message):
            ExactDecimal().process_bind_param(Decimal(value), dialect)


def test_exact_decimal_sqlite_text_is_plain_notation() -> None:
    assert ExactDecimal().process_bind_param(Decimal("1.0E+3"), LITE) == "1000"
    assert ExactDecimal().process_bind_param(Decimal("2.50"), LITE) == "2.5"


def test_utc_datetime_round_trip_and_naive_refused() -> None:
    cairo = datetime(2026, 1, 1, 14, tzinfo=timezone(timedelta(hours=2)))
    stored = UtcDateTime().process_bind_param(cairo, LITE)
    back = UtcDateTime().process_result_value(stored, LITE)
    assert back == datetime(2026, 1, 1, 12, tzinfo=UTC)
    assert back is not None and back.tzinfo is UTC
    with pytest.raises(ValueError, match="naive"):
        UtcDateTime().process_bind_param(datetime(2026, 1, 1), PG)
