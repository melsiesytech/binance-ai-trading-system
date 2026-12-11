"""Fundamentals source files (owner decision 2026-12-11: free sources plus curated files).

Every source is a YAML or JSON file of observations, each stamped with ``known_at``: the
time the fact became public. Rules may only use observations known at decision time, so
backtests see what was knowable then and nothing later (look-ahead bias)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from trading_system.domain.fundamentals import Category
from trading_system.domain.types import Money, UtcDatetime
from trading_system.domain.versions import SemVer, Sha256Hex


class FundamentalsError(ValueError):
    """A source or policy file that cannot be trusted. Never read as "all clear"."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Observation(_Strict):
    asset: str | None = Field(default=None, pattern=r"^[A-Z0-9]{1,20}$")
    """Base asset it applies to (``SOL`` → ``SOL/USDT``); ``None`` = every pair."""
    known_at: UtcDatetime
    starts_at: UtcDatetime
    ends_at: UtcDatetime | None = None
    detail: str = Field(min_length=1, max_length=500)
    source: str = Field(min_length=1, max_length=500)
    unlock_pct: Money | None = Field(default=None, ge=0, le=100)
    """Token unlocks only: share of circulating supply, in percent."""

    @model_validator(mode="after")
    def _order(self) -> Observation:
        if self.ends_at is not None and self.ends_at < self.starts_at:
            raise ValueError("ends_at must not be before starts_at")
        return self


class SourceFile(_Strict):
    source: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    category: Category
    reviewed_at: UtcDatetime
    """When the file was last checked or fetched."""
    covers_from: UtcDatetime | None = None
    covers_until: UtcDatetime | None = None
    """The period the file claims to be complete for; outside it the category is unknown."""
    observations: tuple[Observation, ...] = ()
    sha256: Sha256Hex

    @model_validator(mode="after")
    def _shape(self) -> SourceFile:
        if self.category == "token_unlocks" and any(
            o.unlock_pct is None or o.asset is None for o in self.observations
        ):
            raise ValueError("every token unlock needs an asset and unlock_pct")
        if self.covers_from and self.covers_until and self.covers_until < self.covers_from:
            raise ValueError("covers_until must not be before covers_from")
        return self

    def covers(self, at: Any) -> bool:
        return (self.covers_from is None or self.covers_from <= at) and (
            self.covers_until is None or at <= self.covers_until
        )


class Policy(_Strict):
    version: SemVer
    macro_before: timedelta
    macro_after: timedelta
    unlock_min_pct: Money = Field(gt=0)
    unlock_horizon: timedelta
    required: dict[Category, list[str]]
    """Sources each category needs in dry-run; a missing one makes the category UNKNOWN."""
    max_age: dict[str, timedelta | None]
    """Per source: older than this (by ``reviewed_at``) in dry-run → UNKNOWN. None: no age
    limit, for a source that declares its own ``covers_until`` (the macro calendar)."""
    unknown_blocks: dict[Category, bool]

    @model_validator(mode="after")
    def _complete(self) -> Policy:
        from trading_system.domain.fundamentals import CATEGORIES

        for name, mapping in (("required", self.required), ("unknown_blocks", self.unknown_blocks)):
            if set(mapping) != set(CATEGORIES):
                raise ValueError(f"{name} must name every category: {sorted(CATEGORIES)}")
        missing = {s for names in self.required.values() for s in names} - set(self.max_age)
        if missing:
            raise ValueError(f"max_age missing for required sources: {sorted(missing)}")
        return self


def _read(path: Path) -> tuple[Any, bytes]:
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    return data, raw


def load_sources(paths: Iterable[Path]) -> list[SourceFile]:
    """All or nothing: any unreadable or invalid file raises ``FundamentalsError``."""
    out: list[SourceFile] = []
    for path in paths:
        try:
            data, raw = _read(path)
            if not isinstance(data, dict):
                raise ValueError("top level must be a mapping")
            out.append(
                SourceFile.model_validate({**data, "sha256": hashlib.sha256(raw).hexdigest()})
            )
        except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError, ValidationError) as exc:
            raise FundamentalsError(f"{path.name}: {exc}") from exc
    names = [s.source for s in out]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise FundamentalsError(f"duplicate source names: {dupes}")
    return out


def load_policy(path: Path) -> Policy:
    try:
        data, _ = _read(path)
        if not isinstance(data, dict):
            raise ValueError("top level must be a mapping")
        hours = data.pop("max_age_hours", {})
        timing = {
            "macro_before": timedelta(minutes=data.pop("macro_before_minutes")),
            "macro_after": timedelta(minutes=data.pop("macro_after_minutes")),
            "unlock_horizon": timedelta(days=data.pop("unlock_horizon_days")),
            "max_age": {k: None if v is None else timedelta(hours=v) for k, v in hours.items()},
        }
        return Policy.model_validate({**data, **timing})
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError, ValidationError) as exc:
        raise FundamentalsError(f"{path.name}: {exc}") from exc
