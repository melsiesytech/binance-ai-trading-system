"""Column types that round-trip domain values exactly on SQLite and PostgreSQL.

Stable on purpose: migrations import these classes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal, localcontext
from typing import Any

from sqlalchemy import DateTime, Dialect, Numeric, String
from sqlalchemy.types import TypeDecorator, TypeEngine

DECIMAL_PRECISION = 38
DECIMAL_SCALE = 18
MAX_INTEGER_DIGITS = DECIMAL_PRECISION - DECIMAL_SCALE  # 20: |value| < 1e20


class ExactDecimal(TypeDecorator[Decimal]):
    """NUMERIC(38, 18) on PostgreSQL; text on SQLite, whose NUMERIC is a float."""

    impl = Numeric(DECIMAL_PRECISION, DECIMAL_SCALE)
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "sqlite":
            return dialect.type_descriptor(String(64))
        return dialect.type_descriptor(Numeric(DECIMAL_PRECISION, DECIMAL_SCALE, asdecimal=True))

    def process_bind_param(self, value: Decimal | None, dialect: Dialect) -> Any:
        if value is None:
            return None
        if not isinstance(value, Decimal) or not value.is_finite():
            raise ValueError("ExactDecimal accepts finite Decimal values only")
        with localcontext() as ctx:
            ctx.prec = 2 * DECIMAL_PRECISION  # never round while checking or normalising
            return self._bind(value, dialect)

    def _bind(self, value: Decimal, dialect: Dialect) -> Any:
        exponent = value.as_tuple().exponent
        if isinstance(exponent, int) and exponent < -DECIMAL_SCALE:
            value = value.normalize()  # trailing zeros are not real precision
            exponent = value.as_tuple().exponent
            if isinstance(exponent, int) and exponent < -DECIMAL_SCALE:
                raise ValueError(f"{value} has more than {DECIMAL_SCALE} decimal places")
        if value != 0 and value.adjusted() >= MAX_INTEGER_DIGITS:
            raise ValueError(f"{value} is too large (max {MAX_INTEGER_DIGITS} integer digits)")
        if dialect.name == "sqlite":
            text = format(value.normalize(), "f")
            return "0" if text in ("-0", "0") else text
        return value

    def process_result_value(self, value: Any, dialect: Dialect) -> Decimal | None:
        if value is None:
            return None
        return Decimal(str(value))


class UtcDateTime(TypeDecorator[datetime]):
    """Timezone-aware UTC in and out. SQLite drops the zone, so it is re-attached."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> Any:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("naive datetime refused by the ledger")
        value = value.astimezone(UTC)
        return value.replace(tzinfo=None) if dialect.name == "sqlite" else value

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
