"""Market-data disk budget: measure, refuse writes over budget, prune dated partitions."""

from __future__ import annotations

import shutil
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from trading_system.ops.alerts import CheckState


class BudgetExceeded(RuntimeError):
    """A write would take the market-data directory over its budget (fail closed)."""


def usage_bytes(root: Path) -> int:
    """Total size of regular files under ``root``; symlinks are not followed or counted."""
    if not root.is_dir():
        return 0
    total = 0
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            total += path.stat().st_size
        except FileNotFoundError:  # removed while walking
            continue
    return total


def require_room(root: Path, budget_bytes: int, incoming: int) -> None:
    used = usage_bytes(root)
    if used + incoming > budget_bytes:
        raise BudgetExceeded(
            f"market-data budget {budget_bytes / 1e9:.1f} GB: {used / 1e9:.1f} GB used, "
            f"{incoming / 1e9:.3f} GB incoming"
        )


class DiskBudget:
    """The budget for one writer run (an archive sync): the tree is walked once, on the first
    ``require``, and each write then adds the bytes it wrote (``add``), so a sync of thousands
    of files does not walk the store before each one."""

    def __init__(self, root: Path, budget_bytes: int) -> None:
        self.root = root
        self.budget_bytes = budget_bytes
        self._used: int | None = None

    @property
    def used(self) -> int:
        if self._used is None:
            self._used = usage_bytes(self.root)
        return self._used

    def require(self, incoming: int) -> None:
        """Raise ``BudgetExceeded`` if ``incoming`` more bytes would exceed the budget."""
        if self.used + incoming > self.budget_bytes:
            raise BudgetExceeded(
                f"market-data budget {self.budget_bytes / 1e9:.1f} GB: "
                f"{self.used / 1e9:.1f} GB used, {incoming / 1e9:.3f} GB incoming"
            )

    def add(self, written: int) -> None:
        """Count bytes written (negative when a rewrite shrank a file)."""
        self._used = self.used + written


def disk_state(usage: int, budget_bytes: int, warn_fraction: Decimal) -> CheckState:
    detail = f"market data uses {usage / 1e9:.1f} GB of the {budget_bytes / 1e9:.1f} GB budget"
    if usage > budget_bytes:
        return CheckState("critical", f"{detail}: over budget, writers refuse to write.")
    if Decimal(usage) >= Decimal(budget_bytes) * warn_fraction:
        return CheckState("warning", f"{detail}: nearing the limit.")
    return CheckState("ok", detail)


def prune_dated(directory: Path, keep: timedelta, now: datetime) -> list[Path]:
    """Remove ``date=YYYY-MM-DD`` subdirectories older than ``now - keep``."""
    if not directory.is_dir():
        return []
    cutoff = (now - keep).date()
    removed: list[Path] = []
    for child in sorted(directory.iterdir()):
        if child.is_symlink() or not child.is_dir() or not child.name.startswith("date="):
            continue
        try:
            day = date.fromisoformat(child.name.removeprefix("date="))
        except ValueError:
            continue
        if day < cutoff:
            shutil.rmtree(child)
            removed.append(child)
    return removed
