"""The model ladder's fixed hyperparameters (``config/research/models.yaml``): strict and
provisional. They are never searched, so one ladder per in-sample window is one trial."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from trading_system.domain.models import MAX_SAMPLE_ROWS
from trading_system.domain.versions import SemVer


def _quoted(value: Any) -> Any:
    if not isinstance(value, str):
        raise ValueError('decimal values must be quoted strings, e.g. "0.05"')
    return value


QuotedDecimal = Annotated[Decimal, BeforeValidator(_quoted)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LinearConfig(_Strict):
    alpha: QuotedDecimal = Field(gt=0, allow_inf_nan=False)


class GbtConfig(_Strict):
    num_leaves: int = Field(strict=True, ge=2)
    max_depth: int = Field(strict=True, ge=1)
    learning_rate: QuotedDecimal = Field(gt=0, le=1, allow_inf_nan=False)
    num_boost_round: int = Field(strict=True, ge=1)
    min_data_in_leaf: int = Field(strict=True, ge=1)
    lambda_l2: QuotedDecimal = Field(ge=0, allow_inf_nan=False)
    seed: int = Field(strict=True, ge=0)


class ModelTrainingConfig(_Strict):
    version: SemVer
    linear: LinearConfig
    gbt: GbtConfig
    min_train_trades: int = Field(strict=True, ge=1)
    sample_rows: int = Field(strict=True, ge=1, le=MAX_SAMPLE_ROWS)


def load_model_training_config(path: Path) -> ModelTrainingConfig:
    return ModelTrainingConfig.model_validate(yaml.safe_load(path.read_text()))
