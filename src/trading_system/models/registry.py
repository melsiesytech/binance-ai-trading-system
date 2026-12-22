"""Ledger queries for model versions: a model's status is its newest transition."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from trading_system.domain.enums import ModelStatus
from trading_system.domain.models import ModelArtefact, ModelTransition
from trading_system.domain.versions import ModelVersion
from trading_system.models.artefact import ArtefactError
from trading_system.persistence.ledger import Ledger

_EVER = datetime(1970, 1, 1, tzinfo=UTC)


def model_status(ledger: Ledger, model_version_id: uuid.UUID) -> ModelStatus:
    newest = ledger.latest(ModelTransition, model_version_id=model_version_id)
    return ModelStatus.RESEARCH if newest is None else newest.to_status


def newest_model_transition(ledger: Ledger, strategy_key: str) -> ModelTransition | None:
    return ledger.latest(ModelTransition, strategy_key=strategy_key)


def active_filter(ledger: Ledger, spec_hash: str) -> tuple[ModelVersion, ModelArtefact] | None:
    """The ACTIVE trade filter for a strategy's governance identity, or None if there is
    none. ``ArtefactError`` when the ledger does not name exactly one usable model: the
    caller must not treat that as "no model"."""
    moves = ledger.recorded_since(ModelTransition, _EVER, spec_hash=spec_hash)
    found: list[tuple[ModelVersion, ModelArtefact]] = []
    for model_id in dict.fromkeys(move.model_version_id for move in moves):
        if model_status(ledger, model_id) is not ModelStatus.ACTIVE:
            continue
        artefacts = ledger.recorded_since(ModelArtefact, _EVER, model_version_id=model_id)
        version = ledger.get(ModelVersion, model_id)
        if version is None or len(artefacts) != 1 or artefacts[0].spec_hash != spec_hash:
            raise ArtefactError(f"active model {model_id}: no single matching artefact record")
        if artefacts[0].use == "trade_filter":
            found.append((version, artefacts[0]))
    if len(found) > 1:
        raise ArtefactError("more than one active filter")
    return found[0] if found else None
