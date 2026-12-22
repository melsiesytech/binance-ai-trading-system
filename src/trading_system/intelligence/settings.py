"""Backtest market assumptions (config/intelligence/research.yaml); neutral so that both
the Freqtrade pipeline and ``trading_system.research`` can import it."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ResearchSettings(BaseModel):
    """Backtest market assumptions (config/intelligence/research.yaml)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    half_spread: float = Field(gt=0, le=0.01)
    est_slippage: float = Field(ge=0, le=0.01)
    evidence_file: Path | None = None


def load_research_settings(path: Path) -> ResearchSettings:
    try:
        return ResearchSettings.model_validate(yaml.safe_load(Path(path).read_text()))
    except Exception as exc:
        raise ValueError(f"invalid research settings {path}: {exc}") from exc
