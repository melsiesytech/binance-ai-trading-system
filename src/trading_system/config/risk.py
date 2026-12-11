"""Risk limits: loaded from version-controlled YAML, validated, frozen and hashed.

Limits are read-only at runtime. Nothing in the system may change them; changes are
made in config, reviewed and approved by the owner.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator


def _no_float(value: Any) -> Any:
    if isinstance(value, float):
        raise ValueError("risk limits must be quoted strings, not floats")
    return value


Fraction = Annotated[Decimal, BeforeValidator(_no_float), Field(gt=0, le=1)]


class RiskConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["provisional", "approved"]
    risk_per_trade: Fraction
    daily_loss_limit: Fraction
    weekly_loss_limit: Fraction
    max_drawdown: Fraction
    max_allocation_per_asset: Fraction
    max_total_exposure: Fraction
    max_concurrent_positions: int = Field(ge=1)
    paper_wallet_usdt: Annotated[Decimal, BeforeValidator(_no_float), Field(gt=0)]

    @model_validator(mode="after")
    def _ordering(self) -> RiskConfig:
        if self.daily_loss_limit > self.weekly_loss_limit:
            raise ValueError("daily_loss_limit must not exceed weekly_loss_limit")
        if self.weekly_loss_limit > self.max_drawdown:
            raise ValueError("weekly_loss_limit must not exceed max_drawdown")
        if self.max_allocation_per_asset > self.max_total_exposure:
            raise ValueError("max_allocation_per_asset must not exceed max_total_exposure")
        return self


def load_risk_config(path: Path) -> RiskConfig:
    data = yaml.safe_load(path.read_text())
    return RiskConfig.model_validate(data)


def config_hash(cfg: RiskConfig) -> str:
    canonical = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
