"""Regime evaluation (AI_INTELLIGENCE_SPECIFICATION.md, "Evaluation"): label stability,
forward return and volatility per label, and how well labels separate what happens next
(for the trend labels and, apart from them, the volatility labels).
A label set that does not separate forward returns, or does not change which strategy
does best, has no value. Reports only: nothing here changes a threshold or a status."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

DISCLAIMER = (
    "Historical evaluation of the regime labels and strategies. It is not evidence of future "
    "profit, and it changes no setting, threshold or strategy status."
)
MIN_GROUP = 30


def forward(frame: pd.DataFrame, horizon: int, column: str = "regime_label") -> pd.DataFrame:
    """Per candle: label, forward log return over ``horizon`` candles and the volatility of
    those candles' returns. The last ``horizon`` candles have no future and are dropped."""
    logc = np.log(frame["close"].to_numpy(dtype=float))
    n = len(logc)
    if n <= horizon:
        return pd.DataFrame(columns=["date", "label", "fwd", "fwd_vol"])
    fwd = logc[horizon:] - logc[:-horizon]
    step = np.diff(logc)
    vol = np.array([np.std(step[i : i + horizon]) for i in range(n - horizon)])
    return pd.DataFrame(
        {
            "date": frame["date"].to_numpy()[: n - horizon],
            "label": frame[column].astype(str).to_numpy()[: n - horizon],
            "fwd": fwd,
            "fwd_vol": vol,
        }
    )


def separation(groups: Mapping[str, Sequence[float]], min_group: int = MIN_GROUP) -> float:
    """Rank-based effect size of the Kruskal–Wallis test (epsilon², 0–1): how much of the
    variation in forward returns the labels explain. Groups smaller than ``min_group`` are
    left out; fewer than two groups gives 0."""
    kept = {k: np.asarray(v, dtype=float) for k, v in groups.items() if len(v) >= min_group}
    if len(kept) < 2:
        return 0.0
    values = np.concatenate(list(kept.values()))
    n = len(values)
    ranks = pd.Series(values).rank().to_numpy()
    h, start = 0.0, 0
    for g in kept.values():
        r = ranks[start : start + len(g)]
        h += len(g) * (r.mean() - (n + 1) / 2) ** 2
        start += len(g)
    h *= 12 / (n * (n + 1))
    return float(max(0.0, min(1.0, h / (n - 1))))


def _flip_rate(labels: np.ndarray) -> float:
    return float(np.mean(labels[1:] != labels[:-1])) if len(labels) > 1 else 0.0


def _axis(
    frames: Mapping[str, pd.DataFrame], horizon: int, column: str
) -> tuple[int, float, dict[str, Any]]:
    """Candles, separation and per-label statistics of one label column."""
    rows = [forward(f, horizon, column) for f in frames.values()]
    data = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    by_label: dict[str, Any] = {}
    for label, g in data.groupby("label") if not data.empty else []:
        by_label[str(label)] = {
            "count": len(g),
            "share": len(g) / len(data),
            "mean_forward_return": float(g["fwd"].mean()),
            "std_forward_return": float(g["fwd"].std(ddof=0)),
            "mean_forward_volatility": float(g["fwd_vol"].mean()),
        }
    labelled = data[data["label"] != "UNCERTAIN"] if not data.empty else data
    groups = (
        {str(k): g["fwd"].tolist() for k, g in labelled.groupby("label")} if len(labelled) else {}
    )
    return len(data), separation(groups), by_label


def regime_report(frames: Mapping[str, pd.DataFrame], horizon: int = 24) -> dict[str, Any]:
    candles, trend_separation, by_label = _axis(frames, horizon, "regime_label")
    _, vol_separation, vol_by_label = _axis(frames, horizon, "vol_label")
    flips = [_flip_rate(f["regime_label"].astype(str).to_numpy()) for f in frames.values()]
    return {
        "disclaimer": DISCLAIMER,
        "horizon_candles": horizon,
        "pairs": sorted(frames),
        "candles": candles,
        "flip_rate": float(np.mean(flips)) if flips else 0.0,
        "separation": trend_separation,
        "by_label": by_label,
        "volatility": {"by_label": vol_by_label, "separation": vol_separation},
    }
