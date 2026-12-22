"""Purged and embargoed walk-forward splits of labelled trades.

``[start, end)`` is cut into ``folds + 1`` equal time blocks. Fold k (1..folds) tests the
trades whose signal lies in block k and trains on every trade that closed before
``test_from − embargo``: a trade still open near the test window is purged, and the embargo
keeps the slow features of the last training candles away from the first test candles.
Block 0 is only ever trained on."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from trading_system.research.ml.dataset import LabelledTrade


@dataclass(frozen=True)
class Fold:
    """``train`` and ``test`` are indices into the trades given to ``walk_forward``."""

    index: int
    train: tuple[int, ...]
    test: tuple[int, ...]
    train_to: datetime
    test_from: datetime
    test_to: datetime


def walk_forward(
    trades: Sequence[LabelledTrade],
    start: datetime,
    end: datetime,
    folds: int,
    embargo: timedelta,
) -> list[Fold]:
    if not start < end:
        raise ValueError(f"start {start} must be before end {end}")
    if folds < 1:
        raise ValueError(f"folds must be at least 1, got {folds}")
    if embargo < timedelta(0):
        raise ValueError(f"embargo must not be negative, got {embargo}")
    for trade in trades:
        if not (start <= trade.signal_at < end and trade.signal_at <= trade.exit_at <= end):
            raise ValueError(f"trade {trade.pair} at {trade.signal_at} lies outside the range")
    width = (end - start) / (folds + 1)
    out = []
    for k in range(1, folds + 1):
        test_from = start + width * k
        test_to = end if k == folds else start + width * (k + 1)
        train_to = test_from - embargo
        out.append(
            Fold(
                index=k,
                train=tuple(i for i, t in enumerate(trades) if t.exit_at < train_to),
                test=tuple(i for i, t in enumerate(trades) if test_from <= t.signal_at < test_to),
                train_to=train_to,
                test_from=test_from,
                test_to=test_to,
            )
        )
    return out
