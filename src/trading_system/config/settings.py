"""Application settings. Safety settings are always checked first."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from trading_system.config.safety import SafetySettings, load_safety_settings


class ConfigurationError(ValueError):
    """Raised when application configuration is missing or invalid."""


class AppSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    database_url: SecretStr
    safety: SafetySettings


_FIELDS = {"app_env": "APP_ENV", "log_level": "LOG_LEVEL", "database_url": "DATABASE_URL"}


def load_app_settings(
    env: Mapping[str, str] | None = None, env_file: Path | None = None
) -> AppSettings:
    merged: dict[str, str | None] = {}
    if env_file is not None:
        merged.update(dotenv_values(env_file))
    merged.update(dict(os.environ) if env is None else dict(env))
    safety = load_safety_settings(merged)
    upper = {k.upper(): v for k, v in merged.items()}
    values = {f: upper[n] for f, n in _FIELDS.items() if upper.get(n) is not None}
    try:
        return AppSettings.model_validate({"safety": safety, **values})
    except ValidationError as exc:
        names = sorted({_FIELDS.get(str(e["loc"][0]), str(e["loc"][0])) for e in exc.errors()})
        raise ConfigurationError("Invalid configuration: " + ", ".join(names)) from exc
