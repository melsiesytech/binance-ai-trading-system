"""Validated primitive types and the base ``Record``.

Money, prices, amounts and ratios are ``Decimal`` built from strings or Decimals only:
floats (binary rounding), bools and ints (silent unit mistakes) are refused, as in
``RiskConfig``. Datetimes must be timezone-aware and are normalised to UTC.
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field

from trading_system.data.quality import timeframe_delta

PAIR_RE = re.compile(r"^[A-Z0-9]+/USDT$")


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime must have a timezone (UTC)")
    return value.astimezone(UTC)


def _decimal_input(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, str | Decimal):
        raise ValueError('decimal values must be quoted strings or Decimal, e.g. "0.1"')
    return value


def _finite(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ValueError("decimal value must be finite")
    return value


def _pair(value: str) -> str:
    if not PAIR_RE.match(value):
        raise ValueError(f"{value!r} is not a spot BASE/USDT pair")
    return value


def _timeframe(value: str) -> str:
    timeframe_delta(value)
    return value


MONEY_DECIMALS = 18  # the ledger's scale (persistence.types.DECIMAL_SCALE)
_MONEY_STEP = Decimal(1).scaleb(-MONEY_DECIMALS)


def fit_scale(value: Decimal) -> Decimal:
    """``value`` rounded half-even to 18 decimal places when it has more; unchanged
    otherwise. For computed values (float reprs, products such as amount × price) whose
    digits beyond 18 places are noise the ledger would refuse."""
    exponent = value.as_tuple().exponent
    if not isinstance(exponent, int) or exponent >= -MONEY_DECIMALS:
        return value
    with localcontext() as ctx:
        ctx.prec = 80  # quantize must not hit the context limit
        return value.quantize(_MONEY_STEP, rounding=ROUND_HALF_EVEN)


UtcDatetime = Annotated[datetime, AfterValidator(_utc)]
Money = Annotated[Decimal, BeforeValidator(_decimal_input), AfterValidator(_finite)]
Price = Annotated[Money, Field(gt=0)]
Amount = Annotated[Money, Field(ge=0)]
Ratio = Annotated[Money, Field(ge=0, le=1)]
Pair = Annotated[str, AfterValidator(_pair)]
Timeframe = Annotated[str, AfterValidator(_timeframe)]


class Value(BaseModel):
    """Frozen value object (not stored as its own ledger row)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Record(Value):
    """A ledger record: immutable, identified, timestamped."""

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    recorded_at: UtcDatetime
