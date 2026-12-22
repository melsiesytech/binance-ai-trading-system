"""Context features: BTC reference state and calendar windows.

The reference features (scope ``reference``) are computed from a BTC/USDT 1h frame joined on
the candle's open time; without a reference they are NaN. ``calendar_features`` (scope
``research_data``) marks candles close to a scheduled event; it is never reachable through
``build_state``.
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import timedelta

import numpy as np
import pandas as pd

from trading_system.features.state.frames import Frames
from trading_system.features.state.momentum import log_return
from trading_system.features.state.registry import TF_HOURS, FeatureDef, register
from trading_system.features.state.trend import compute_trend
from trading_system.features.state.volatility import RANK_WINDOW, compute_volatility

RS_WINDOW = 168
WINDOW_HOURS = 2  # D-33: an event counts within 2 h of the candle close, either side
CATEGORIES = ("macro", "exchange")

register(
    FeatureDef(
        "st_btc_trend_state",
        "context",
        "reference",
        "4h",
        "BTC/USDT st_ema_stack_4h (+1 / 0 / -1) at the same candle; NaN without a reference.",
        "st_ema_stack_4h of the reference",
        TF_HOURS["4h"] * 200,
    )
)
register(
    FeatureDef(
        "st_btc_vol_state",
        "context",
        "reference",
        "1h",
        "BTC/USDT st_vol_state (-1 / 0 / +1) at the same candle; NaN without a reference.",
        "st_vol_state of the reference",
        20 + RANK_WINDOW - 1,
    )
)
register(
    FeatureDef(
        "st_rs_btc_168",
        "context",
        "reference",
        "1h",
        "st_ret_168 minus the BTC/USDT st_ret_168 at the same candle; NaN without a reference.",
        "st_ret_168",
        RS_WINDOW + 1,
    )
)
register(
    FeatureDef(
        "st_macro_window",
        "context",
        "research_data",
        "1h",
        f"1.0 when a macro event starts within [candle close - {WINDOW_HOURS} h, candle close + "
        f"{WINDOW_HOURS} h] and was known by the candle close, else 0.0 (D-33 window).",
        "macro calendar",
        1,
    )
)
register(
    FeatureDef(
        "st_event_window",
        "context",
        "research_data",
        "1h",
        f"1.0 when an exchange event starts within [candle close - {WINDOW_HOURS} h, candle "
        f"close + {WINDOW_HOURS} h] and was known by the candle close, else 0.0 (D-33 window).",
        "exchange event calendar",
        1,
    )
)


def _on_dates(dates: pd.Series, reference_1h: pd.DataFrame, series: pd.Series) -> np.ndarray:
    """``series`` (indexed like ``reference_1h``) placed on ``dates`` by candle open time."""
    keyed = pd.Series(series.to_numpy(float), index=pd.DatetimeIndex(reference_1h["date"]))
    return np.asarray(keyed.reindex(pd.DatetimeIndex(dates)).to_numpy(float))


def compute_reference(
    df_1h: pd.DataFrame, reference_1h: pd.DataFrame | None, columns: Collection[str]
) -> pd.DataFrame:
    """The requested reference-scope columns, indexed like ``df_1h``; NaN without a reference."""
    wanted = [
        c for c in ("st_btc_trend_state", "st_btc_vol_state", "st_rs_btc_168") if c in columns
    ]
    nan = np.full(len(df_1h), np.nan)
    out: dict[str, np.ndarray] = {c: nan for c in wanted}
    if reference_1h is not None and wanted:
        if reference_1h["date"].duplicated().any():
            raise ValueError("duplicate dates in the reference frame")
        ref_frames = Frames(reference_1h)
        if "st_btc_trend_state" in wanted:
            stack = compute_trend(ref_frames, ["st_ema_stack_4h"])["st_ema_stack_4h"]
            out["st_btc_trend_state"] = _on_dates(df_1h["date"], reference_1h, stack)
        if "st_btc_vol_state" in wanted:
            vol = compute_volatility(ref_frames, ["st_vol_state"])["st_vol_state"]
            out["st_btc_vol_state"] = _on_dates(df_1h["date"], reference_1h, vol)
        if "st_rs_btc_168" in wanted:
            ref_ret = log_return(reference_1h["close"], RS_WINDOW)
            own = log_return(df_1h["close"], RS_WINDOW).to_numpy(float)
            out["st_rs_btc_168"] = own - _on_dates(df_1h["date"], reference_1h, ref_ret)
    return pd.DataFrame(out, index=df_1h.index)


def _naive_utc(values: pd.Series) -> np.ndarray:
    ts = pd.DatetimeIndex(values)
    ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
    return np.asarray(ts.tz_localize(None).to_numpy().astype("datetime64[ns]"))


def calendar_features(df_1h: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """``st_macro_window`` and ``st_event_window`` for the candles of ``df_1h``.

    ``events`` has ``known_at``, ``starts_at`` and ``category`` (``macro`` or ``exchange``). A
    candle gets 1.0 when an event of the category starts within ``WINDOW_HOURS`` hours of its
    close time and was known by that close time."""
    closes = _naive_utc(df_1h["date"] + timedelta(hours=1))
    n = len(closes)
    unknown = set(events["category"]) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown event category: {sorted(unknown)}")
    margin = np.timedelta64(WINDOW_HOURS, "h")
    result: dict[str, np.ndarray] = {}
    for column, category in (("st_macro_window", "macro"), ("st_event_window", "exchange")):
        sub = events[events["category"] == category]
        starts = _naive_utc(sub["starts_at"])
        known = _naive_utc(sub["known_at"])
        lower = np.maximum(starts - margin, known)  # the earliest close that may see the event
        upper = starts + margin
        first = np.searchsorted(closes, lower, side="left")
        last = np.searchsorted(closes, upper, side="right")
        diff = np.zeros(n + 1)
        keep = last > first
        np.add.at(diff, first[keep], 1.0)
        np.add.at(diff, last[keep], -1.0)
        result[column] = (np.cumsum(diff[:n]) > 0).astype(float)
    return pd.DataFrame(result, index=df_1h.index)
