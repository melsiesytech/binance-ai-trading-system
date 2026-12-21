"""Trial registration for screens (Phase 10, Task 10); this module so far holds the holdout
guard of a screen: the in-sample range ends where the holdout window in force begins."""

from __future__ import annotations

from datetime import datetime

from trading_system.evidence.holdout import _recorded_anchor, current_window
from trading_system.persistence.ledger import Ledger


class ScreenRefused(ValueError):
    """A screen that may not run (no holdout anchor, or a range reaching the holdout)."""


def in_sample_end(ledger: Ledger, now: datetime) -> datetime:
    """The end (exclusive) of the in-sample range: the start of the holdout window in force
    at ``now``. Reads the recorded anchor and never records one: with none recorded the
    screen is refused (fail closed), because the window cannot be known."""
    anchor = _recorded_anchor(ledger)
    if anchor is None:
        raise ScreenRefused("no holdout anchor recorded yet: run validate once first")
    return current_window(anchor, now).start
