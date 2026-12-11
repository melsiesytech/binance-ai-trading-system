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


def _quoted(value: Any) -> Any:
    if not isinstance(value, str):
        raise ValueError('risk limits must be quoted decimal strings, e.g. "0.0025"')
    return value


def _plain_int(value: Any) -> Any:
    if type(value) is not int:
        raise ValueError("must be a plain integer")
    return value


Fraction = Annotated[Decimal, BeforeValidator(_quoted), Field(gt=0, le=1)]


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate mapping keys instead of keeping the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise ValueError(f"duplicate key in risk config: {key}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


class RiskConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["provisional", "approved"]
    risk_per_trade: Fraction
    daily_loss_limit: Fraction
    weekly_loss_limit: Fraction
    max_drawdown: Fraction
    max_allocation_per_asset: Fraction
    max_total_exposure: Fraction
    max_concurrent_positions: Annotated[int, BeforeValidator(_plain_int), Field(ge=1)]
    paper_wallet_usdt: Annotated[Decimal, BeforeValidator(_quoted), Field(gt=0)]
    # Phase 4 (values from the risk specification; slippage_limit: owner decision 2026-12-11)
    spread_limit: Annotated[Decimal, BeforeValidator(_quoted), Field(gt=0, le=Decimal("0.01"))]
    slippage_limit: Annotated[Decimal, BeforeValidator(_quoted), Field(gt=0, le=Decimal("0.01"))]
    round_trip_fee: Annotated[Decimal, BeforeValidator(_quoted), Field(ge=0, le=Decimal("0.01"))]
    consecutive_loss_limit: Annotated[int, BeforeValidator(_plain_int), Field(ge=1)]
    consecutive_loss_cooldown_hours: Annotated[int, BeforeValidator(_plain_int), Field(ge=1)]
    data_grace_seconds: Annotated[int, BeforeValidator(_plain_int), Field(ge=0, le=3600)]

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
    data = yaml.load(path.read_text(), Loader=_UniqueKeyLoader)  # noqa: S506 (SafeLoader subclass)
    return RiskConfig.model_validate(data)


def config_hash(cfg: RiskConfig) -> str:
    canonical = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
