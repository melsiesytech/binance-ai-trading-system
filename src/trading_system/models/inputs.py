"""The values a model reads from one row of ``classify(build_features(...))``."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

MODEL_FEATURES: tuple[str, ...] = (
    "atr_pct",
    "vol_rank",
    "rsi14",
    "ret_z",
    "ref_ret_z",
    "h4_adx14",
    "h4_ema50_slope",
    "h4_ema_sep",  # h4_ema50 / h4_ema200 - 1
    "rel_volume",  # volume / vol_median20
    "regime_confidence",
)
_RATIOS = {  # derived feature: (numerator, denominator, offset)
    "h4_ema_sep": ("h4_ema50", "h4_ema200", -1.0),
    "rel_volume": ("volume", "vol_median20", 0.0),
}


def _number(value: Any) -> float | None:
    """``value`` as a finite float; None for anything else, including bools and strings."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _value(row: Mapping[str, Any], feature: str) -> float | None:
    if feature not in _RATIOS:
        return _number(row.get(feature))
    top, bottom, offset = _RATIOS[feature]
    numerator, denominator = _number(row.get(top)), _number(row.get(bottom))
    if numerator is None or denominator is None or denominator == 0:
        return None
    return _number(numerator / denominator + offset)


def model_inputs(row: Mapping[str, Any], features: Sequence[str]) -> list[float] | None:
    """One float per feature, or None when any is missing, non-numeric, not finite or not in
    ``MODEL_FEATURES``. ``row`` may be a pandas Series."""
    values: list[float] = []
    for feature in features:
        value = _value(row, feature) if feature in MODEL_FEATURES else None
        if value is None:
            return None
        values.append(value)
    return values
