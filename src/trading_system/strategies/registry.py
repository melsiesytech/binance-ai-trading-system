"""Strategy registry: loads ``config/strategies/*.yaml`` into versioned definitions
(STRATEGY_ENGINE_SPECIFICATION.md). Only the specs listed in ``SPECS`` can load: a YAML
file cannot point at arbitrary code. Loading never promotes a strategy; the status in the
file is recorded as-is and only DRAFT or BACKTESTED is accepted from config."""

from __future__ import annotations

import hashlib
import inspect
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from trading_system.domain.enums import VOLATILITY_LABELS, RegimeLabel, StrategyStatus
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.domain.versions import ConfigVersion
from trading_system.strategies.base import StrategySpec
from trading_system.strategies.blocks import BLOCKS_CODE_HASH
from trading_system.strategies.range_reversion import RangeReversion
from trading_system.strategies.trend_pullback import TrendPullback
from trading_system.strategies.vol_breakout import VolBreakout

SPECS: dict[str, type] = {
    TrendPullback.key: TrendPullback,
    RangeReversion.key: RangeReversion,
    VolBreakout.key: VolBreakout,
}


class RegistryError(ValueError):
    """A strategy file that cannot be loaded safely."""


class _Param(BaseModel):
    model_config = ConfigDict(extra="forbid")
    default: float
    min: float
    max: float

    @model_validator(mode="after")
    def _in_range(self) -> _Param:
        if not self.min <= self.default <= self.max:
            raise ValueError(f"default {self.default} outside [{self.min}, {self.max}]")
        return self


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy_key: str
    name: str
    version: str
    category: str
    description: str
    timeframes: list[str]
    supported_regimes: list[RegimeLabel]
    status: Literal["DRAFT", "BACKTESTED"]
    enabled: bool
    parameters: dict[str, _Param] = Field(min_length=1)

    @field_validator("supported_regimes")
    @classmethod
    def _trend_axis_only(cls, v: list[RegimeLabel]) -> list[RegimeLabel]:
        if VOLATILITY_LABELS.intersection(v):
            raise ValueError(
                "volatility labels are a separate axis (D-87); use a volatility feature condition"
            )
        return v


@dataclass(frozen=True)
class RegistryItem:
    spec: StrategySpec
    definition: StrategyDefinition
    config_version: ConfigVersion
    params: dict[str, float]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_one(path: Path, now: datetime) -> RegistryItem:
    try:
        raw = yaml.safe_load(path.read_text())
        f = _File.model_validate(raw)
    except (yaml.YAMLError, ValidationError, OSError) as exc:
        raise RegistryError(f"{path.name}: {exc}") from exc
    cls = SPECS.get(f.strategy_key)
    if cls is None:
        raise RegistryError(f"{path.name}: no strategy implementation for {f.strategy_key!r}")
    if path.stem != f.strategy_key:
        raise RegistryError(f"{path.name}: file name must match strategy_key")
    spec: StrategySpec = cls()
    if set(f.supported_regimes) != set(spec.regimes) or len(f.supported_regimes) != len(
        set(f.supported_regimes)
    ):
        raise RegistryError(f"{path.name}: supported_regimes do not match the implementation")
    source = inspect.getsource(inspect.getmodule(cls))  # type: ignore[arg-type]
    code_hash = _sha((source + "\n" + BLOCKS_CODE_HASH).encode())
    content: dict[str, Any] = json.loads(f.model_dump_json())
    config_hash = _sha(
        json.dumps({"content": content, "code_hash": code_hash}, sort_keys=True).encode()
    )
    try:
        cv = ConfigVersion(
            recorded_at=now, kind="strategy", config_hash=config_hash, content=content
        )
        params = {k: p.default for k, p in f.parameters.items()}
        definition = StrategyDefinition(
            recorded_at=now,
            strategy_key=f.strategy_key,
            name=f.name,
            version=f.version,
            category=f.category,
            description=f.description,
            supported_regimes=f.supported_regimes,
            timeframes=f.timeframes,
            parameters={
                "values": params,
                "ranges": {k: [p.min, p.max] for k, p in f.parameters.items()},
            },
            code_hash=code_hash,
            status=StrategyStatus(f.status),
            enabled=f.enabled,
            config_version_id=cv.id,
        )
    except ValidationError as exc:
        raise RegistryError(f"{path.name}: {exc}") from exc
    return RegistryItem(spec=spec, definition=definition, config_version=cv, params=params)


def load_registry(directory: Path, now: datetime | None = None) -> dict[str, RegistryItem]:
    """Every ``*.yaml`` in ``directory``; any bad file fails the whole load (fail closed)."""
    at = now or datetime.now(UTC)
    items = [_load_one(p, at) for p in sorted(Path(directory).glob("*.yaml"))]
    if not items:
        raise RegistryError(f"no strategy files in {directory}")
    return {i.definition.strategy_key: i for i in items}


def with_params(item: RegistryItem, overrides: dict[str, float]) -> RegistryItem:
    """A copy running other parameter values (research sensitivity runs only). The ranges
    are not enforced here; the new values are recorded in a new config version, so the
    ledger shows what actually ran."""
    unknown = set(overrides) - set(item.params)
    if unknown:
        raise RegistryError(f"unknown parameters {sorted(unknown)} for {item.spec.key}")
    params = item.params | {k: float(v) for k, v in overrides.items()}
    content = item.config_version.content | {"parameter_values": params}
    config_hash = _sha(
        json.dumps(
            {"content": content, "code_hash": item.definition.code_hash}, sort_keys=True
        ).encode()
    )
    cv = ConfigVersion(
        recorded_at=item.config_version.recorded_at,
        kind="strategy",
        config_hash=config_hash,
        content=content,
    )
    definition = item.definition.model_copy(
        update={
            "id": uuid.uuid4(),
            "config_version_id": cv.id,
            "parameters": item.definition.parameters | {"values": params},
        }
    )
    return RegistryItem(spec=item.spec, definition=definition, config_version=cv, params=params)
