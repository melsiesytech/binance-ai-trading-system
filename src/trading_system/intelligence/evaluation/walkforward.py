"""Walk-forward harness for regime models. An ML model replaces the rule baseline only if
it separates out-of-sample forward returns better, fold by fold (roadmap Phase 6). Each
fold trains on everything before its test range and is refit from scratch."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, Protocol

import numpy as np
import pandas as pd

from trading_system.intelligence.evaluation.regime import forward, separation


class RegimeModel(Protocol):
    def fit(self, train: pd.DataFrame) -> None: ...
    def predict(self, test: pd.DataFrame) -> pd.Series: ...


class RuleBaseline:
    """The Phase 5 rules: nothing to fit; the label is already in the analysed frame."""

    def fit(self, train: pd.DataFrame) -> None:
        return None

    def predict(self, test: pd.DataFrame) -> pd.Series:
        return test["regime_label"].astype(str)


def fold_ranges(start: Any, end: Any, folds: int) -> list[tuple[datetime, datetime, datetime]]:
    """Expanding window: ``folds + 1`` equal slices; fold i trains on slices 0..i and tests
    on slice i+1. Returns (train_end, test_start, test_end); test ranges never overlap."""
    edges = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), periods=folds + 2)
    return [(edges[i + 1], edges[i + 1], edges[i + 2]) for i in range(folds)]


def walk_forward(
    model: RegimeModel,
    frames: Mapping[str, pd.DataFrame],
    folds: int = 4,
    horizon: int = 24,
) -> dict[str, Any]:
    data = pd.concat([f.assign(pair=p) for p, f in frames.items()], ignore_index=True)
    out = []
    for train_end, test_start, test_end in fold_ranges(
        data["date"].min(), data["date"].max(), folds
    ):
        train = data[data["date"] < train_end]
        test = data[(data["date"] >= test_start) & (data["date"] < test_end)]
        model.fit(train)
        groups: dict[str, list[float]] = {}
        for _, g in test.groupby("pair"):
            g = g.assign(regime_label=model.predict(g).to_numpy())
            fw = forward(g, horizon)
            for label, rows in fw[fw["label"] != "UNCERTAIN"].groupby("label"):
                groups.setdefault(str(label), []).extend(rows["fwd"].tolist())
        out.append(
            {
                "train_end": str(train_end),
                "test": [str(test_start), str(test_end)],
                "separation": separation(groups),
            }
        )
    return {
        "folds": out,
        "mean_separation": float(np.mean([f["separation"] for f in out])) if out else 0.0,
    }
