"""Universe cross-section features (scope ``universe``, research only).

Computed over the members of the weekly universe at each 1h candle; a symbol that is not a
member at a candle neither contributes to nor receives the rank at that candle. All three
columns are NaN with fewer than ``MIN_MEMBERS`` contributing members.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from trading_system.features import indicators as ind
from trading_system.features.state.frames import Frames
from trading_system.features.state.registry import FeatureDef, register

MIN_MEMBERS = 5
CORR_WINDOW = 168
_CHUNK_BUDGET = 1_000_000  # float64 values per chunk of the (chunk, symbols, window) array

register(
    FeatureDef(
        "st_xs_mom_rank_168",
        "context",
        "universe",
        "1h",
        "Percentile rank in [0, 1] (average ranks on ties) of st_ret_168 among the universe "
        f"members with a value at the candle; NaN for a non-member or with fewer than "
        f"{MIN_MEMBERS} members.",
        "st_ret_168 of the members",
        169,
    )
)
register(
    FeatureDef(
        "st_breadth_h4_ema50",
        "context",
        "universe",
        "4h",
        "Share of the universe members whose latest closed 4h close is above the 4h EMA50; NaN "
        f"with fewer than {MIN_MEMBERS} members.",
        "indicators.ema",
        200,
    )
)
register(
    FeatureDef(
        "st_avg_corr_168",
        "context",
        "universe",
        "1h",
        f"Mean pairwise correlation of the members' 1h log returns over {CORR_WINDOW} candles, "
        "from (Var(sum z) - N) / (N (N - 1)) with z the standardised returns (population std) "
        f"of the N members with complete windows; NaN with fewer than {MIN_MEMBERS} members.",
        "st_ret_1 of the members",
        CORR_WINDOW + 1,
    )
)


def _wide(
    panel: Mapping[str, pd.DataFrame], symbols: list[str], grid: pd.DatetimeIndex, column: str
) -> np.ndarray:
    cols = [
        pd.Series(panel[s][column].to_numpy(float), index=pd.DatetimeIndex(panel[s]["date"]))
        .reindex(grid)
        .to_numpy()
        for s in symbols
    ]
    return np.column_stack(cols)


def _above_ema50(frame: pd.DataFrame) -> np.ndarray:
    """1.0 / 0.0 per 1h row: the latest closed 4h close above its EMA50 (NaN until it exists)."""
    frames = Frames(frame[["date", "open", "high", "low", "close", "volume"]])
    h4 = frames.candles(4)
    ema = ind.ema(h4["close"], 50)
    flag = (h4["close"] > ema).astype(float).mask(ema.isna())
    return np.asarray(frames.on_1h(4, flag).to_numpy(float))


def _avg_corr(returns: np.ndarray, member: np.ndarray) -> np.ndarray:
    t_len = returns.shape[0]
    out = np.full(t_len, np.nan)
    if t_len < CORR_WINDOW:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(returns, CORR_WINDOW, axis=0)
    chunk = max(1, _CHUNK_BUDGET // (returns.shape[1] * CORR_WINDOW))
    for start in range(0, windows.shape[0], chunk):
        win = windows[start : start + chunk]  # (chunk, symbols, window)
        mu = win.mean(axis=-1, keepdims=True)
        sd = win.std(axis=-1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (win - mu) / sd
        rows = np.arange(start, start + win.shape[0]) + CORR_WINDOW - 1
        valid = np.isfinite(z).all(axis=-1) & member[rows]
        count = valid.sum(axis=1)
        zsum = np.where(valid[..., None], z, 0.0).sum(axis=1)  # (chunk, window)
        var = zsum.var(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = (var - count) / (count * (count - 1.0))
        out[rows] = np.where(count >= MIN_MEMBERS, corr, np.nan)
    return out


def cross_section(
    panel: Mapping[str, pd.DataFrame], members: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Per symbol of ``panel`` (``build_state`` output with ``st_ret_1`` and ``st_ret_168``) a
    frame with ``date`` and the three universe columns. ``members`` has ``date`` (1h candle
    open) and ``symbol`` for every (candle, member) pair."""
    symbols = list(panel)
    for s in symbols:
        if panel[s]["date"].duplicated().any():
            raise ValueError(f"duplicate dates in the panel frame of {s}")
    names = ["st_xs_mom_rank_168", "st_breadth_h4_ema50", "st_avg_corr_168"]
    if not symbols:
        return {}
    starts = [panel[s]["date"].min() for s in symbols if len(panel[s])]
    ends = [panel[s]["date"].max() for s in symbols if len(panel[s])]
    if not starts:
        return {
            s: pd.DataFrame({"date": panel[s]["date"], **{c: [] for c in names}}) for s in symbols
        }
    grid = pd.date_range(min(starts), max(ends), freq="1h")
    member = np.zeros((len(grid), len(symbols)), dtype=bool)
    keyed = members[members["symbol"].isin(symbols)]
    rows = grid.get_indexer(pd.DatetimeIndex(keyed["date"]))
    cols = pd.Index(symbols).get_indexer(pd.Index(keyed["symbol"]))
    ok = rows >= 0
    member[rows[ok], cols[ok]] = True

    ret168 = _wide(panel, symbols, grid, "st_ret_168")
    ret1 = _wide(panel, symbols, grid, "st_ret_1")
    above = np.column_stack(
        [
            pd.Series(_above_ema50(panel[s]), index=pd.DatetimeIndex(panel[s]["date"]))
            .reindex(grid)
            .to_numpy()
            for s in symbols
        ]
    )

    has = member & np.isfinite(ret168)
    count = has.sum(axis=1)
    masked = pd.DataFrame(np.where(has, ret168, np.nan))
    rank = masked.rank(axis=1, method="average").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = (rank - 1.0) / (count[:, None] - 1.0)
    pct[count < MIN_MEMBERS] = np.nan

    has4 = member & np.isfinite(above)
    count4 = has4.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        breadth = np.where(has4, above, 0.0).sum(axis=1) / count4
    breadth[count4 < MIN_MEMBERS] = np.nan

    corr = _avg_corr(ret1, member)

    out: dict[str, pd.DataFrame] = {}
    for k, s in enumerate(symbols):
        idx = grid.get_indexer(pd.DatetimeIndex(panel[s]["date"]))
        frame = pd.DataFrame(
            {
                "date": panel[s]["date"].to_numpy(),
                names[0]: pct[idx, k],
                names[1]: breadth[idx],
                names[2]: corr[idx],
            }
        )
        out[s] = frame
    return out
