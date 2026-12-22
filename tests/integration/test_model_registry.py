"""Registry queries over the model rows: a model's status and the one ACTIVE filter."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from trading_system.domain.enums import ModelStatus
from trading_system.domain.models import ModelArtefact, ModelTransition
from trading_system.domain.versions import ModelVersion
from trading_system.models.artefact import ArtefactError
from trading_system.models.registry import active_filter, model_status, newest_model_transition
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger

T0 = datetime(2026, 12, 1, tzinfo=UTC)
SPEC = "a" * 64
S = ModelStatus


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


def _model(
    ledger: Ledger,
    version: str = "1.0.0",
    *,
    artefacts: int = 1,
    spec: str = SPEC,
    strategy: str = "s1",
) -> ModelVersion:
    model = ledger.record(
        ModelVersion(
            recorded_at=T0,
            name=f"linear-filter-{strategy}",
            version=version,
            kind="ml",
            code_hash="c" * 64,
        )
    )
    for n in range(artefacts):
        ledger.record(
            ModelArtefact(
                recorded_at=T0 + timedelta(seconds=n),
                model_version_id=model.id,
                name=model.name,
                version=version,
                use="trade_filter",
                rung="linear",
                strategy_key=strategy,
                spec_hash=spec,
                features=["rsi14"],
                artefact_name=f"{model.name}-{version}.json",
                artefact_sha256="d" * 64,
                data_from=T0 - timedelta(days=100),
                data_to=T0,
                embargo_hours=168,
                hyperparameters={},
                engine_version="1.0.0",
                sample=[{"inputs": [55.0], "prediction": 0.1}],
            )
        )
    return model


def _move(
    ledger: Ledger, model: ModelVersion, *path: ModelStatus, hour: int = 0, spec: str = SPEC
) -> ModelTransition:
    last: Any = None
    for step, (frm, to) in enumerate(zip(path, path[1:], strict=False)):
        last = ledger.record(
            ModelTransition(
                recorded_at=T0 + timedelta(hours=hour, minutes=step),
                model_version_id=model.id,
                strategy_key=model.name.removeprefix("linear-filter-"),
                spec_hash=spec,
                name=model.name,
                version=model.version,
                from_status=frm,
                to_status=to,
                trigger="owner",
                rule="model.test",
                reason="test",
                rules_sha256=None,
                rules_signed=False,
                evidence={},
            )
        )
    return last


ACTIVATE = (S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)


def test_model_status_defaults_to_research(ledger: Ledger) -> None:
    assert model_status(ledger, uuid.uuid4()) is S.RESEARCH
    assert model_status(ledger, _model(ledger).id) is S.RESEARCH
    assert newest_model_transition(ledger, "s1") is None
    assert active_filter(ledger, SPEC) is None


def test_newest_transition_wins(ledger: Ledger) -> None:
    model = _model(ledger)
    newest = _move(ledger, model, *ACTIVATE)
    assert model_status(ledger, model.id) is S.ACTIVE
    assert newest_model_transition(ledger, "s1") == newest
    assert newest_model_transition(ledger, "s2") is None
    retired = _move(ledger, model, S.ACTIVE, S.RETIRED, hour=1)
    assert model_status(ledger, model.id) is S.RETIRED
    assert newest_model_transition(ledger, "s1") == retired
    assert active_filter(ledger, SPEC) is None


def test_active_filter_found(ledger: Ledger) -> None:
    old = _model(ledger, "1.0.0")
    _move(ledger, old, *ACTIVATE)
    _move(ledger, old, S.ACTIVE, S.RETIRED, hour=1)
    model = _model(ledger, "1.1.0")
    _move(ledger, model, *ACTIVATE, hour=2)
    _move(ledger, _model(ledger, "1.2.0"), *ACTIVATE[:3], hour=3)  # VALIDATED only
    found = active_filter(ledger, SPEC)
    assert found is not None
    version, artefact = found
    assert version == model
    assert artefact.model_version_id == model.id
    assert active_filter(ledger, "b" * 64) is None


def test_two_active_filters_raise(ledger: Ledger) -> None:
    for version in ("1.0.0", "1.1.0"):
        _move(ledger, _model(ledger, version), *ACTIVATE)
    with pytest.raises(ArtefactError, match="more than one active filter"):
        active_filter(ledger, SPEC)


@pytest.mark.parametrize("artefacts", [0, 2])
def test_active_model_without_exactly_one_artefact_raises(ledger: Ledger, artefacts: int) -> None:
    _move(ledger, _model(ledger, artefacts=artefacts), *ACTIVATE)
    with pytest.raises(ArtefactError, match="artefact"):
        active_filter(ledger, SPEC)


def test_active_model_with_another_specs_artefact_raises(ledger: Ledger) -> None:
    _move(ledger, _model(ledger, spec="b" * 64), *ACTIVATE)
    with pytest.raises(ArtefactError, match="artefact"):
        active_filter(ledger, SPEC)
