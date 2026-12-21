"""``in_sample_end``: the start of the holdout window in force, from the recorded anchor
(never recording one); no anchor means the screen is refused."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from trading_system.domain.events import SystemEvent
from trading_system.evidence.holdout import SPAN, anchor_end
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.research.screener.trials import ScreenRefused, in_sample_end

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
ANCHOR = datetime(2026, 6, 1, tzinfo=UTC)


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    url = f"sqlite:///{tmp_path / 'l.db'}"
    run_migrations(url)
    return Ledger(make_engine(url))


def test_screen_refuses_without_holdout_anchor(ledger: Ledger) -> None:
    with pytest.raises(ScreenRefused, match="no holdout anchor recorded yet"):
        in_sample_end(ledger, ANCHOR)
    assert ledger.recorded_since(SystemEvent, EPOCH, kind="holdout.anchored") == []  # not recorded


def test_in_sample_end_is_the_holdout_window_start(ledger: Ledger) -> None:
    anchor_end(ledger, ANCHOR + timedelta(hours=5))
    assert in_sample_end(ledger, ANCHOR) == ANCHOR - SPAN
    # after a quarter the window rolls forward and so does the in-sample end
    assert in_sample_end(ledger, ANCHOR + timedelta(days=92)) == ANCHOR + timedelta(days=91) - SPAN


def test_screen_refused_is_a_value_error() -> None:
    assert issubclass(ScreenRefused, ValueError)
