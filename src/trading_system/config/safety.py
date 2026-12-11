"""Paper-only safety settings, enforced at startup.

Every flag must be explicitly false-like. Anything ambiguous is treated as unsafe,
so the system refuses to start rather than guessing (fail closed).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

FALSE_SPELLINGS = frozenset({"false", "False", "FALSE", "0"})

ENV_NAMES = {
    "trading_mode": "TRADING_MODE",
    "live_trading_enabled": "LIVE_TRADING_ENABLED",
    "live_execution_implemented": "LIVE_EXECUTION_IMPLEMENTED",
    "allow_withdrawals": "ALLOW_WITHDRAWALS",
    "allow_margin": "ALLOW_MARGIN",
    "allow_futures": "ALLOW_FUTURES",
}


class UnsafeConfigurationError(RuntimeError):
    """Raised when configuration would permit anything beyond paper trading."""


class SafetySettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    trading_mode: Literal["paper"] = "paper"
    live_trading_enabled: Literal[False] = False
    live_execution_implemented: Literal[False] = False
    allow_withdrawals: Literal[False] = False
    allow_margin: Literal[False] = False
    allow_futures: Literal[False] = False

    @field_validator(
        "live_trading_enabled",
        "live_execution_implemented",
        "allow_withdrawals",
        "allow_margin",
        "allow_futures",
        mode="before",
    )
    @classmethod
    def _strict_false(cls, value: Any) -> bool:
        if value is False or (isinstance(value, str) and value in FALSE_SPELLINGS):
            return False
        raise ValueError(f"must be explicitly false, got {value!r}")


def _collect(env: Mapping[str, str | None]) -> dict[str, Any]:
    """Map env names to fields. If one name appears in several letter cases with
    different values, refuse: the effective value would depend on lookup order."""
    spellings: dict[str, set[str | None]] = {}
    for k, v in env.items():
        spellings.setdefault(k.upper(), set()).add(v)
    conflicts = sorted(name for name in ENV_NAMES.values() if len(spellings.get(name, set())) > 1)
    if conflicts:
        raise UnsafeConfigurationError(
            "Refusing to start: conflicting spellings for " + ", ".join(conflicts)
        )
    return {
        field: next(iter(spellings[name])) for field, name in ENV_NAMES.items() if name in spellings
    }


def load_safety_settings(
    env: Mapping[str, str | None] | None = None, env_file: Path | None = None
) -> SafetySettings:
    """Load safety settings from ``env`` (default: process environment) and an optional
    ``.env`` file. Process/explicit values take precedence over the file."""
    merged: dict[str, str | None] = {}
    if env_file is not None:
        merged.update(dotenv_values(env_file))
    merged.update(dict(os.environ) if env is None else dict(env))
    try:
        return SafetySettings(**_collect(merged))
    except ValidationError as exc:
        offenders = sorted({ENV_NAMES[str(err["loc"][0])] for err in exc.errors()})
        raise UnsafeConfigurationError(
            "Refusing to start: unsafe or ambiguous safety settings: " + ", ".join(offenders)
        ) from exc
