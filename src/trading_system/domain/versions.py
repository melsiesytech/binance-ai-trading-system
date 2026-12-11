"""Version records: every decision names the config and model versions it used, so it
can be replayed (docs/ARCHITECTURE.md)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from trading_system.config.risk import RiskConfig, config_hash
from trading_system.domain.types import Record, UtcDatetime

Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
SemVer = Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]
Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]


class ConfigVersion(Record):
    kind: Literal["risk", "strategy", "freqtrade"]
    config_hash: Sha256Hex
    content: dict[str, Any]

    @classmethod
    def for_risk(cls, cfg: RiskConfig, recorded_at: UtcDatetime) -> ConfigVersion:
        return cls(
            recorded_at=recorded_at,
            kind="risk",
            config_hash=config_hash(cfg),
            content=cfg.model_dump(mode="json"),
        )


class ModelVersion(Record):
    name: Slug
    version: SemVer
    kind: Literal["ruleset", "ml"]
    code_hash: Sha256Hex
    trained_until: UtcDatetime | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
