"""The data behind the page: one JSON object the browser refreshes, plus single runs."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trading_system.dashboard.runs import RunStore
from trading_system.dashboard.sources import paper_trades, validation_results

MAX_RUNS = 200
"""Runs listed on the page, newest first; older files stay on disk."""
LEDGER_SECONDS = 60.0


@dataclass
class Dashboard:
    reports: Path
    paper_db: Path
    start_equity: float
    ledger: Callable[[], dict[str, Any]] | None = None
    clock: Callable[[], float] = time.monotonic
    runs: RunStore = field(init=False)
    _ledger_at: float = field(init=False, default=float("-inf"))
    _ledger_value: dict[str, Any] | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.runs = RunStore(self.reports / "runs")

    def _read_ledger(self) -> dict[str, Any] | None:
        if self.ledger is None:
            return None
        if self.clock() - self._ledger_at >= LEDGER_SECONDS:
            self._ledger_value = self.ledger()
            self._ledger_at = self.clock()
        return self._ledger_value

    def state(self) -> dict[str, Any]:
        """Everything but the trades of the historical runs. A source that fails is named in
        ``problems`` (by type only: a database error can hold connection details)."""
        problems: list[str] = []

        def attempt(label: str, read: Callable[[], Any], default: Any) -> Any:
            try:
                return read()
            except Exception as exc:
                problems.append(f"{label} could not be read ({type(exc).__name__})")
                return default

        heads, bad = attempt("Historical runs", self.runs.heads, ([], 0))
        if bad:
            problems.append(f"{bad} run file(s) could not be read")
        return {
            "now": datetime.now(UTC).isoformat(),
            "runs": heads[:MAX_RUNS],
            "older_runs": max(0, len(heads) - MAX_RUNS),
            "paper": attempt(
                "Paper trades", lambda: paper_trades(self.paper_db, self.start_equity), None
            ),
            "validation": attempt(
                "Test reports", lambda: validation_results(self.reports / "validation"), {}
            ),
            "ledger": attempt("The ledger", self._read_ledger, None),
            "problems": problems,
        }
