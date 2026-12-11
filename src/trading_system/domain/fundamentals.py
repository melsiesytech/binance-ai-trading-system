"""Fundamental and context assessment (AI_INTELLIGENCE_SPECIFICATION.md, "Technical and
fundamental analysis"). Block-only: a flag can stop an entry, never create or size one."""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import Field, model_validator

from trading_system.domain.risk_inputs import FundamentalFlag
from trading_system.domain.types import Pair, Record, UtcDatetime, Value
from trading_system.domain.versions import SemVer, Sha256Hex

Category = Literal["exchange_events", "token_unlocks", "macro"]
CATEGORIES: tuple[str, ...] = get_args(Category)


class SourceRef(Value):
    """Which source file fed a category, and the version of it that was read."""

    category: Category
    name: str = Field(min_length=1, max_length=200)
    fetched_at: UtcDatetime
    sha256: Sha256Hex


class FundamentalAssessment(Record):
    pair: Pair
    as_of: UtcDatetime
    """Decision time: only observations known at or before it were used."""
    flags: dict[Category, FundamentalFlag]
    reasons: dict[Category, str] = Field(default_factory=dict)
    sources: list[SourceRef] = Field(default_factory=list)
    valid_until: UtcDatetime
    version: SemVer

    @property
    def blocking(self) -> list[str]:
        """Categories that stop an entry: BLOCK, and UNKNOWN (fail closed)."""
        return sorted(k for k, v in self.flags.items() if v != "CLEAR")

    @model_validator(mode="after")
    def _complete(self) -> FundamentalAssessment:
        if set(self.flags) != set(CATEGORIES):
            raise ValueError(f"every category must be assessed: {sorted(CATEGORIES)}")
        if self.valid_until <= self.as_of:
            raise ValueError("valid_until must be after as_of")
        return self
