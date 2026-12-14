"""Research data configuration (``config/research/data.yaml``): strict and provisional."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from trading_system.domain.versions import SemVer

MONTH_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class IntervalSpec(_Strict):
    since: str = Field(alias="from")
    symbols: Literal["all", "universe_members"]

    @field_validator("since")
    @classmethod
    def _month(cls, v: str) -> str:
        if not MONTH_PATTERN.match(v):
            raise ValueError(f"from must look like YYYY-MM, got {v!r}")
        return v


class ArchiveConfig(_Strict):
    intervals: dict[str, IntervalSpec]
    exclude_bases: tuple[str, ...]


class UniverseConfig(_Strict):
    """Weekly universe eligibility (spec 6.1); every value provisional."""

    size: int = Field(gt=0)
    min_median_daily_quote_volume_usdt: Decimal = Field(gt=0)
    volume_window_days: int = Field(gt=0)
    min_listed_days: int = Field(gt=0)
    relist_gap_days: int = Field(gt=0)
    fee_per_side: Decimal = Field(ge=0, lt=1)
    slippage_per_side: Decimal = Field(ge=0, lt=1)
    max_cost_to_stop: Decimal = Field(gt=0)
    stop_window_days: int = Field(gt=0)
    spread_window_days: int = Field(gt=0)
    max_missing_share: Decimal = Field(ge=0, lt=1)
    max_gap_hours: int = Field(ge=0)
    quality_window_days: int = Field(gt=0)
    notice_lookback_days: int = Field(gt=0)
    history_from: date


class ResearchDataConfig(_Strict):
    version: SemVer
    archive: ArchiveConfig
    universe: UniverseConfig


def load_research_data_config(path: Path) -> ResearchDataConfig:
    return ResearchDataConfig.model_validate(yaml.safe_load(path.read_text()))
