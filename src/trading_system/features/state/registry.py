"""Catalogue of market-state features: one ``FeatureDef`` per ``st_`` column.

The catalogue is the single source for the generated documentation
(``docs/MARKET_STATE_FEATURES.md``), for the confirmable-scope rule and for the look-ahead
tests, which are parametrised over ``FEATURES``. ``warmup`` is the number of leading 1h
candles needed before the column can be valid (row index ``warmup - 1`` is the first valid
one when the series starts on a 1d boundary). ``data_dependent`` marks features that are also
NaN until a swing or level exists: their ``warmup`` is only a lower bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

STATE_FEATURE_SET_VERSION = "1.0.0"

Scope = Literal["pair", "reference", "universe", "research_data"]
Dimension = Literal[
    "structure", "trend", "momentum", "volume", "volatility", "liquidity", "context"
]
Timeframe = Literal["1h", "4h", "1d"]
TF_HOURS: dict[Timeframe, int] = {"1h": 1, "4h": 4, "1d": 24}  # 1h candles per timeframe candle

# Only these scopes can be computed by the Freqtrade side, so only they can be confirmed.
CONFIRMABLE_SCOPES = frozenset({"pair", "reference"})

DIMENSIONS: tuple[Dimension, ...] = (
    "structure",
    "trend",
    "momentum",
    "volume",
    "volatility",
    "liquidity",
    "context",
)


@dataclass(frozen=True)
class FeatureDef:
    column: str
    dimension: Dimension
    scope: Scope
    timeframe: Timeframe
    definition: str
    source: str
    warmup: int
    data_dependent: bool = False


FEATURES: dict[str, FeatureDef] = {}


def register(feature: FeatureDef) -> None:
    if not feature.column.startswith("st_"):
        raise ValueError(f"state feature columns start with st_: {feature.column}")
    if feature.column in FEATURES:
        raise ValueError(f"duplicate state feature: {feature.column}")
    FEATURES[feature.column] = feature
