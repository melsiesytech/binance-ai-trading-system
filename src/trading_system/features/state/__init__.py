"""Causal multi-timeframe market-state features (1h, 4h, 1d), joined by close time.

``build_state`` adds the requested ``st_`` columns to a 1h OHLCV frame. A higher-timeframe
value is visible only on the first 1h row whose close time is at or after the bucket's close.
The catalogue is ``registry.FEATURES``; the generated documentation is
``docs/MARKET_STATE_FEATURES.md``.
"""

from __future__ import annotations

from collections.abc import Collection

import pandas as pd

from trading_system.features.state import context as _context
from trading_system.features.state import cross as _cross  # noqa: F401  (registers the features)
from trading_system.features.state import liquidity as _liquidity
from trading_system.features.state import momentum as _momentum
from trading_system.features.state import structure as _structure
from trading_system.features.state import trend as _trend
from trading_system.features.state import volatility as _volatility
from trading_system.features.state import volume as _volume
from trading_system.features.state.frames import Frames
from trading_system.features.state.registry import CONFIRMABLE_SCOPES, FEATURES

__all__ = ["build_state"]


def build_state(
    df_1h: pd.DataFrame,
    *,
    reference_1h: pd.DataFrame | None = None,
    columns: Collection[str] | None = None,
) -> pd.DataFrame:
    """``df_1h`` with the requested ``pair``/``reference`` state columns added (``None`` = all
    of those scopes). An unknown column or one whose scope is not confirmable raises
    ``ValueError``. ``reference_1h`` (BTC/USDT 1h) feeds the reference scope.

    Always a copy with the same rows as ``df_1h``. ``columns=[]`` adds nothing (an unchanged
    copy). An input shorter than a feature's window (an empty one included) is not an error:
    that column is present and NaN where it is not warm yet (all NaN when nothing is), and
    a NaN condition never enters (fail closed)."""
    if columns is None:
        wanted = [c for c, f in FEATURES.items() if f.scope in CONFIRMABLE_SCOPES]
    else:
        wanted = list(dict.fromkeys(columns))
        for column in wanted:
            feature = FEATURES.get(column)
            if feature is None:
                raise ValueError(f"unknown state feature: {column}")
            if feature.scope not in CONFIRMABLE_SCOPES:
                raise ValueError(f"state feature {column} (scope {feature.scope}) is research-only")
    frames = Frames(df_1h)
    parts = [
        _structure.compute_structure(frames, wanted),
        _trend.compute_trend(frames, wanted),
        _momentum.compute_momentum(frames, wanted),
        _volume.compute_volume(frames, wanted),
        _volatility.compute_volatility(frames, wanted),
        _liquidity.compute_liquidity(frames, wanted),
        _context.compute_reference(df_1h, reference_1h, wanted),
    ]
    out = df_1h.copy()
    for part in parts:
        for column in part.columns:
            out[column] = part[column]
    return out
