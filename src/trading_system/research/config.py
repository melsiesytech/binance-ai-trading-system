"""Research data configuration (``config/research/data.yaml``): strict and provisional."""

from __future__ import annotations

import re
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


class ResearchDataConfig(_Strict):
    version: SemVer
    archive: ArchiveConfig


def load_research_data_config(path: Path) -> ResearchDataConfig:
    return ResearchDataConfig.model_validate(yaml.safe_load(path.read_text()))
