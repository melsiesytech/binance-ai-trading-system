from __future__ import annotations

import numpy as np
import pandas as pd


def make_frame(close: list[float], **extra: list[float] | float) -> pd.DataFrame:
    """A feature frame: OHLCV around ``close`` plus the fixed feature columns."""
    c = np.asarray(close, dtype=float)
    n = len(c)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
            "open": np.concatenate([[c[0]], c[:-1]]),
            "high": c * 1.002,
            "low": c * 0.998,
            "close": c,
            "volume": np.full(n, 100.0),
            "atr14": np.full(n, 1.0),
            "h4_close": c,
            "h4_ema50": c * 0.99,
            "h4_ema200": c * 0.95,
        }
    )
    for k, v in extra.items():
        df[k] = v
    return df
