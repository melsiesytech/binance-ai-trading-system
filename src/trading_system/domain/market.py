"""Market records (docs/MARKET_DATA_SPECIFICATION.md).

Candles are not stored in the ledger: Freqtrade's files hold raw OHLCV and the ledger
references a candle by ``(pair, timeframe, candle_open_time)``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from trading_system.domain.enums import DataQualityStatus
from trading_system.domain.types import (
    Amount,
    Pair,
    Price,
    Record,
    Timeframe,
    UtcDatetime,
    Value,
)


class TradingPair(Value):
    pair: Pair
    base: str
    quote: Literal["USDT"] = "USDT"
    price_step: Price
    amount_step: Price
    min_notional: Price
    active: bool = True

    @model_validator(mode="after")
    def _base_matches(self) -> TradingPair:
        if self.pair != f"{self.base}/{self.quote}":
            raise ValueError(f"pair {self.pair} does not match base {self.base}")
        return self


class Candle(Value):
    pair: Pair
    timeframe: Timeframe
    open_time: UtcDatetime
    open: Price
    high: Price
    low: Price
    close: Price
    volume: Amount

    @model_validator(mode="after")
    def _consistent(self) -> Candle:
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("high is below open, close or low")
        if self.low > min(self.open, self.close):
            raise ValueError("low is above open or close")
        return self


class MarketObservation(Record):
    """Data-quality verdict for one pair/timeframe at one closed candle."""

    pair: Pair
    timeframe: Timeframe
    candle_open_time: UtcDatetime
    quality: DataQualityStatus
    detail: str = Field(max_length=500)
    last_price: Price | None = None
    spread_bps: Amount | None = None
    quote_volume_24h: Amount | None = None


__all__ = ["Candle", "MarketObservation", "TradingPair"]
