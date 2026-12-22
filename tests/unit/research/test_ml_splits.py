"""Purged and embargoed walk-forward folds of labelled trades (Phase 12, Task 7)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from trading_system.research.ml.dataset import LabelledTrade
from trading_system.research.ml.splits import walk_forward

START = datetime(2024, 1, 1, tzinfo=UTC)
END = START + timedelta(days=500)  # five blocks of 100 days
EMBARGO = timedelta(hours=168)


def _trades(hold: timedelta = timedelta(days=3)) -> list[LabelledTrade]:
    """One trade every 2 days, each held ``hold``; the last ones close before END."""
    out = []
    at = START
    while at + hold < END:
        out.append(LabelledTrade("ETH/USDT", at, at + hold, 0.1, (1.0,)))
        at += timedelta(days=2)
    return out


def test_walk_forward_five_blocks_four_folds() -> None:
    trades = _trades()
    folds = walk_forward(trades, START, END, 4, EMBARGO)
    assert [f.index for f in folds] == [1, 2, 3, 4]
    width = timedelta(days=100)
    for fold in folds:
        assert fold.test_from == START + width * fold.index
        assert fold.test_to == START + width * (fold.index + 1)
        assert fold.train_to == fold.test_from - EMBARGO
        assert fold.test == tuple(
            i for i, t in enumerate(trades) if fold.test_from <= t.signal_at < fold.test_to
        )
    assert folds[-1].test_to == END
    # block 0 is only ever trained on
    assert not any(trades[i].signal_at < START + width for f in folds for i in f.test)


def test_purge_and_embargo() -> None:
    trades = _trades(hold=timedelta(days=9))  # longer than the embargo: purging matters
    for fold in walk_forward(trades, START, END, 4, EMBARGO):
        assert fold.train
        assert all(trades[i].exit_at < fold.test_from - EMBARGO for i in fold.train)
        # every trade that closed before the embargo is used
        assert fold.train == tuple(
            i for i, t in enumerate(trades) if t.exit_at < fold.test_from - EMBARGO
        )


def test_test_sets_disjoint() -> None:
    folds = walk_forward(_trades(), START, END, 4, EMBARGO)
    seen: set[int] = set()
    for fold in folds:
        assert not seen & set(fold.test)
        assert not set(fold.train) & set(fold.test)
        seen |= set(fold.test)


def test_walk_forward_refuses_bad_ranges() -> None:
    with pytest.raises(ValueError):
        walk_forward([], END, START, 4, EMBARGO)
    with pytest.raises(ValueError):
        walk_forward([], START, END, 0, EMBARGO)
    with pytest.raises(ValueError):
        walk_forward([], START, END, 4, -EMBARGO)
    outside = [LabelledTrade("ETH/USDT", END, END + timedelta(hours=1), 0.1, None)]
    with pytest.raises(ValueError, match="outside"):
        walk_forward(outside, START, END, 4, EMBARGO)
