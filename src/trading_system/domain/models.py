"""ML model records (Phase 12): the artefact a model is loaded from, the raw walk-forward
evidence its adoption is recomputed from, and why each status change happened.

All three are append-only ledger rows. A ``ModelAdoption`` holds per-trade R and, per rung,
whether that rung's model kept the trade, never a statistic: whoever reads it recomputes the
adoption test itself, and the folds must match their hash. The ``ModelVersion`` record
(``domain.versions``) names each model; these rows refer to it.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from trading_system.domain.enums import ModelStatus
from trading_system.domain.types import PAIR_RE, Record, UtcDatetime
from trading_system.domain.versions import SemVer, Sha256Hex, Slug

ModelUse = Literal["trade_filter"]
FILTER_EVENT = "model.filter"  # SystemEvent kind: one ACTIVE-filter application per candle
Rung = Literal["linear", "gbt"]
RUNGS: tuple[str, ...] = ("rules", "linear", "gbt")  # lowest first
_MODEL_RUNGS = frozenset(RUNGS[1:])

_M = ModelStatus
MODEL_TRANSITIONS: frozenset[tuple[ModelStatus, ModelStatus]] = frozenset(
    {
        (_M.RESEARCH, _M.CANDIDATE),
        (_M.CANDIDATE, _M.VALIDATED),
        (_M.VALIDATED, _M.ACTIVE),
        *((s, _M.RETIRED) for s in _M if s is not _M.RETIRED),
    }
)

MAX_FEATURES = 64
MAX_SAMPLE_ROWS = 50
_SAMPLE_KEYS = {"inputs", "prediction"}
_FOLD_KEYS = {"fold", "train_to", "test_from", "test_to", "trades"}
_TRADE_KEYS = {"pair", "closed", "r", "kept"}


def _finite_float(value: Any) -> bool:
    return isinstance(value, float) and math.isfinite(value)


class ModelArtefact(Record):
    """The file a model version is loaded from, with a sample of inputs and predictions
    that whoever loads it must reproduce."""

    model_version_id: uuid.UUID
    name: Slug
    version: SemVer
    use: ModelUse
    rung: Rung
    strategy_key: Slug
    spec_hash: Sha256Hex  # the strategy's governance identity
    features: list[str]
    artefact_name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,120}\.json$")]
    artefact_sha256: Sha256Hex
    data_from: UtcDatetime
    data_to: UtcDatetime
    embargo_hours: int = Field(ge=0)
    hyperparameters: dict[str, Any]
    engine_version: Annotated[str, Field(min_length=1)]
    sample: list[dict[str, Any]]

    @model_validator(mode="after")
    def _consistent(self) -> ModelArtefact:
        if not self.data_from < self.data_to:
            raise ValueError("data_from must be before data_to")
        n = len(self.features)
        if not 1 <= n <= MAX_FEATURES or len(set(self.features)) != n:
            raise ValueError(f"features must be 1 to {MAX_FEATURES} unique names")
        if not 1 <= len(self.sample) <= MAX_SAMPLE_ROWS:
            raise ValueError(f"sample must hold 1 to {MAX_SAMPLE_ROWS} rows")
        for row in self.sample:
            if set(row) != _SAMPLE_KEYS:
                raise ValueError(f"a sample row has exactly inputs and prediction: {row}")
            inputs = row["inputs"]
            if not isinstance(inputs, list) or len(inputs) != n:
                raise ValueError(f"sample inputs must hold one value per feature ({n})")
            if not all(map(_finite_float, [*inputs, row["prediction"]])):
                raise ValueError(f"sample inputs and prediction must be finite floats: {row}")
        return self


def folds_digest(folds: Sequence[Mapping[str, Any]]) -> str:
    """sha256 of the folds as canonical JSON (sorted keys, no spaces)."""
    canonical = json.dumps(list(folds), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _time(value: Any, what: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be an ISO 8601 string, got {value!r}")
    at = datetime.fromisoformat(value)
    if at.utcoffset() != timedelta(0):
        raise ValueError(f"{what} must be UTC: {value}")
    return at


class ModelAdoption(Record):
    """One walk-forward ladder: per fold, the out-of-sample trades and which rung kept each.
    ``folds``: ``[{fold, train_to, test_from, test_to (ISO 8601 UTC),
    trades: [{pair, closed, r (float), kept: {rung: bool}}]}]``."""

    ladder_id: uuid.UUID
    strategy_key: Slug
    spec_hash: Sha256Hex
    use: ModelUse
    data_from: UtcDatetime
    data_to: UtcDatetime
    embargo_hours: int = Field(ge=0)
    folds: list[dict[str, Any]]
    trades_sha256: Sha256Hex
    model_version_ids: dict[str, str]  # rung -> ModelVersion id

    @model_validator(mode="after")
    def _consistent(self) -> ModelAdoption:
        if not self.data_from < self.data_to:
            raise ValueError("data_from must be before data_to")
        rungs = set(self.model_version_ids)
        if not rungs or not rungs <= _MODEL_RUNGS:
            raise ValueError(f"model_version_ids keys must be rungs above rules: {sorted(rungs)}")
        ids = list(self.model_version_ids.values())
        for value in ids:
            if not isinstance(value, str) or str(uuid.UUID(value)) != value:
                raise ValueError(f"model_version_ids must be canonical UUID strings: {value!r}")
        if len(set(ids)) != len(ids):
            raise ValueError("model_version_ids must name a different model for each rung")
        if not self.folds:
            raise ValueError("an adoption needs at least one fold")
        previous_end = self.data_from
        for number, fold in enumerate(self.folds, start=1):
            if set(fold) != _FOLD_KEYS:
                raise ValueError(f"a fold has exactly {sorted(_FOLD_KEYS)}: {sorted(fold)}")
            if type(fold["fold"]) is not int or fold["fold"] != number:
                raise ValueError("folds must be numbered 1..n in time order")
            train_to = _time(fold["train_to"], "train_to")
            start = _time(fold["test_from"], "test_from")
            end = _time(fold["test_to"], "test_to")
            if not self.data_from <= start < end <= self.data_to:
                raise ValueError(f"fold {number}: test window must lie inside the data range")
            if start < previous_end:
                raise ValueError(f"fold {number}: test windows must follow in time order")
            previous_end = end
            if train_to > start - timedelta(hours=self.embargo_hours):
                raise ValueError(f"fold {number}: train_to is inside the embargo before test_from")
            if not isinstance(fold["trades"], list):
                raise ValueError(f"fold {number}: trades must be a list")
            for trade in fold["trades"]:
                self._check_trade(trade, start, rungs)
        if self.trades_sha256 != folds_digest(self.folds):
            raise ValueError("trades_sha256 does not match the folds")
        return self

    def _check_trade(self, trade: Any, test_from: datetime, rungs: set[str]) -> None:
        if not isinstance(trade, dict) or set(trade) != _TRADE_KEYS:
            raise ValueError(f"a trade has exactly pair, closed, r and kept: {trade}")
        if not isinstance(trade["pair"], str) or not PAIR_RE.match(trade["pair"]):
            raise ValueError(f"trade pair {trade['pair']!r} is not a spot BASE/USDT pair")
        if not _finite_float(trade["r"]):
            raise ValueError(f"trade R must be a finite float: {trade['r']!r}")
        # after data_to would be holdout data: models never read it
        if not test_from <= _time(trade["closed"], "trade close time") <= self.data_to:
            raise ValueError(f"trade closed outside its fold's range: {trade['closed']}")
        kept = trade["kept"]
        if (
            not isinstance(kept, dict)
            or set(kept) != rungs
            or not all(isinstance(v, bool) for v in kept.values())
        ):
            raise ValueError(f"kept must give true or false for each of {sorted(rungs)}: {kept}")


class ModelTransition(Record):
    """Why one model status change happened, and under which rule set."""

    model_version_id: uuid.UUID
    strategy_key: Slug
    spec_hash: Sha256Hex
    name: Slug
    version: SemVer
    from_status: ModelStatus
    to_status: ModelStatus
    trigger: Literal["rules", "owner"]
    rule: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.]{0,63}$")]
    reason: Annotated[str, Field(min_length=1, max_length=500)]
    rules_sha256: Sha256Hex | None
    rules_signed: bool
    evidence: dict[str, Any]

    @model_validator(mode="after")
    def _changes_status(self) -> ModelTransition:
        if self.from_status == self.to_status:
            raise ValueError(f"from_status and to_status are both {self.to_status.value}")
        return self
