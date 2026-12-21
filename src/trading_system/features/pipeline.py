"""Feature set for regime classification and strategy context (AI_INTELLIGENCE_SPECIFICATION.md).

``build_features`` adds causal 1h features and 4h context to a 1h OHLCV frame. A 4h
candle becomes visible only once it has closed, i.e. on the 1h row whose close time is
at or after the 4h candle's close. Strategies compute their own parameter-dependent
indicators from ``indicators``.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from trading_system.features import indicators as ind

FEATURE_SET_VERSION = "1.0.0"


def resample_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """4h candles from 1h candles, aligned to 00:00 UTC; only complete (4-candle) buckets.
    ``build_features`` makes each 4h candle visible only after it closes."""
    g = df_1h.set_index("date").resample("4h", label="left", closed="left", origin="epoch")
    agg = g.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    complete = g["close"].count() == 4
    return agg[complete].reset_index()


ATR_PERCENTILE_WINDOW = 90 * 24  # 90 days of 1h candles
RETURN_Z_WINDOW = 30 * 24  # 30 days of 1h returns

FEATURE_COLUMNS = [
    "atr14",
    "atr_pct",
    "atr_pct_rank",
    "rsi14",
    "donchian20_high",
    "vol_median20",
    "quote_vol_24h",
    "ret_z",
    "ref_ret_z",
    "h4_close",
    "h4_ema50",
    "h4_ema200",
    "h4_adx14",
    "h4_ema50_slope",
]


def _return_z(close: pd.Series) -> pd.Series:
    ret = np.log(close).diff()
    std = ret.shift(1).rolling(RETURN_Z_WINDOW, min_periods=RETURN_Z_WINDOW // 4).std()
    return ret / std


def _context_4h(df_4h: pd.DataFrame) -> pd.DataFrame:
    close = df_4h["close"]
    ema50 = ind.ema(close, 50)
    return pd.DataFrame(
        {
            "available_at": df_4h["date"] + timedelta(hours=4),
            "h4_close": close,
            "h4_ema50": ema50,
            "h4_ema200": ind.ema(close, 200),
            "h4_adx14": ind.adx(df_4h["high"], df_4h["low"], close, 14),
            "h4_ema50_slope": ema50 / ema50.shift(3) - 1,
        }
    )


def build_features(
    df_1h: pd.DataFrame, df_4h: pd.DataFrame, reference_1h: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Return ``df_1h`` with ``FEATURE_COLUMNS`` added. ``reference_1h`` (BTC/USDT 1h) gives
    ``ref_ret_z`` for the market-stress rule; without it the column is NaN."""
    out = df_1h.copy()
    high, low, close, volume = out["high"], out["low"], out["close"], out["volume"]
    out["atr14"] = ind.atr(high, low, close, 14)
    out["atr_pct"] = out["atr14"] / close
    out["atr_pct_rank"] = ind.rolling_percentile(out["atr_pct"], ATR_PERCENTILE_WINDOW)
    out["rsi14"] = ind.rsi(close, 14)
    out["donchian20_high"] = ind.donchian_high(high, 20)
    out["vol_median20"] = ind.rolling_median(volume, 20)
    out["quote_vol_24h"] = (close * volume).rolling(24, min_periods=24).sum()
    out["ret_z"] = _return_z(close)
    if reference_1h is None:
        out["ref_ret_z"] = np.nan
    else:
        ref = pd.DataFrame(
            {"date": reference_1h["date"], "ref_ret_z": _return_z(reference_1h["close"])}
        )
        out = out.merge(ref, on="date", how="left")

    ctx = _context_4h(df_4h).sort_values("available_at")
    out["_close_time"] = out["date"] + timedelta(hours=1)
    out = pd.merge_asof(
        out.sort_values("_close_time"),
        ctx,
        left_on="_close_time",
        right_on="available_at",
        direction="backward",
    )
    return out.drop(columns=["_close_time", "available_at"]).reset_index(drop=True)
