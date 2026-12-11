"""System events (startup, shutdown, emergency stop, reconciliation mismatch, ...)."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from trading_system.domain.types import Record


class SystemEvent(Record):
    kind: str = Field(pattern=r"^[a-z][a-z0-9_.-]{0,63}$")
    payload: dict[str, Any] = Field(default_factory=dict)
