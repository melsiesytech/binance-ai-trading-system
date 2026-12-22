"""Model records (Phase 12): status lifecycle, artefact, adoption evidence, volatility."""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from trading_system.domain.enums import VOLATILITY_LABELS, ModelStatus, RegimeLabel
from trading_system.domain.intelligence import RegimeClassification
from trading_system.domain.models import (
    MODEL_TRANSITIONS,
    RUNGS,
    ModelAdoption,
    ModelArtefact,
    ModelTransition,
    folds_digest,
)

S = ModelStatus
T0 = datetime(2026, 1, 1, tzinfo=UTC)
H = "a" * 64
MODEL_ID = str(uuid.uuid4())

ALLOWED = [
    (S.RESEARCH, S.CANDIDATE),
    (S.CANDIDATE, S.VALIDATED),
    (S.VALIDATED, S.ACTIVE),
    (S.RESEARCH, S.RETIRED),
    (S.CANDIDATE, S.RETIRED),
    (S.VALIDATED, S.RETIRED),
    (S.ACTIVE, S.RETIRED),
]


def test_model_status_values() -> None:
    assert [s.value for s in ModelStatus] == [
        "RESEARCH",
        "CANDIDATE",
        "VALIDATED",
        "ACTIVE",
        "RETIRED",
    ]
    assert RUNGS == ("rules", "linear", "gbt")


@pytest.mark.parametrize("frm, to", ALLOWED)
def test_model_transitions_allowed(frm: ModelStatus, to: ModelStatus) -> None:
    assert (frm, to) in MODEL_TRANSITIONS


def test_no_other_model_transition_exists() -> None:
    assert frozenset(ALLOWED) == MODEL_TRANSITIONS


def test_retired_model_never_leaves() -> None:
    assert not [to for frm, to in MODEL_TRANSITIONS if frm is S.RETIRED]


def _artefact(**changes: Any) -> ModelArtefact:
    data: dict[str, Any] = {
        "recorded_at": T0,
        "model_version_id": uuid.uuid4(),
        "name": "linear-filter-s1",
        "version": "1.0.0",
        "use": "trade_filter",
        "rung": "linear",
        "strategy_key": "s1",
        "spec_hash": H,
        "features": ["rsi_14", "atr_pct"],
        "artefact_name": "linear-filter-s1-1.0.0.json",
        "artefact_sha256": H,
        "data_from": T0 - timedelta(days=100),
        "data_to": T0,
        "embargo_hours": 168,
        "hyperparameters": {"alpha": 10.0},
        "engine_version": "ml 1.0",
        "sample": [{"inputs": [1.0, 0.5], "prediction": 0.1}],
    }
    return ModelArtefact(**(data | changes))


def test_artefact_accepted() -> None:
    assert _artefact().features == ["rsi_14", "atr_pct"]


@pytest.mark.parametrize(
    "sample",
    [
        [{"inputs": [1.0], "prediction": 0.1}],
        [{"inputs": [1.0, 0.5, 2.0], "prediction": 0.1}],
    ],
)
def test_artefact_sample_length_mismatch_refused(sample: list[dict[str, Any]]) -> None:
    with pytest.raises(ValidationError, match="inputs"):
        _artefact(sample=sample)


@pytest.mark.parametrize(
    "sample",
    [
        [],
        [{"inputs": [1.0, 0.5], "prediction": 0.1}] * 51,
        [{"inputs": [1.0, float("nan")], "prediction": 0.1}],
        [{"inputs": [1.0, 0.5], "prediction": float("inf")}],
        [{"inputs": [1.0, "0.5"], "prediction": 0.1}],
        [{"inputs": [1.0, 0.5]}],
    ],
)
def test_artefact_bad_sample_refused(sample: list[dict[str, Any]]) -> None:
    with pytest.raises(ValidationError):
        _artefact(sample=sample)


@pytest.mark.parametrize("name", ["../x.json", "a/b.json", ".x.json", "x.pkl", "X.json"])
def test_artefact_name_with_separator_refused(name: str) -> None:
    with pytest.raises(ValidationError, match="artefact_name"):
        _artefact(artefact_name=name)


@pytest.mark.parametrize("features", [[], ["a", "a"], [f"f{i}" for i in range(65)]])
def test_artefact_features_bounds(features: list[str]) -> None:
    sample = [{"inputs": [0.0] * len(features), "prediction": 0.0}]
    with pytest.raises(ValidationError, match="features"):
        _artefact(features=features, sample=sample)


def _folds() -> list[dict[str, Any]]:
    folds = []
    for n in (1, 2):
        start = T0 + timedelta(days=30 * n)
        folds.append(
            {
                "fold": n,
                "train_to": (start - timedelta(hours=168)).isoformat(),
                "test_from": start.isoformat(),
                "test_to": (start + timedelta(days=30)).isoformat(),
                "trades": [
                    {
                        "pair": "BTC/USDT",
                        "closed": (start + timedelta(days=1)).isoformat(),
                        "r": 0.5,
                        "kept": {"linear": True},
                    }
                ],
            }
        )
    return folds


def _adoption(folds: list[dict[str, Any]], **changes: Any) -> ModelAdoption:
    data: dict[str, Any] = {
        "recorded_at": T0 + timedelta(days=200),
        "ladder_id": uuid.uuid4(),
        "strategy_key": "s1",
        "spec_hash": H,
        "use": "trade_filter",
        "data_from": T0,
        "data_to": T0 + timedelta(days=90),
        "embargo_hours": 168,
        "folds": folds,
        "trades_sha256": folds_digest(folds),
        "model_version_ids": {"linear": MODEL_ID},
    }
    return ModelAdoption(**(data | changes))


def test_folds_digest_is_canonical_sha256() -> None:
    folds = _folds()
    canonical = json.dumps(folds, sort_keys=True, separators=(",", ":"))
    assert folds_digest(folds) == hashlib.sha256(canonical.encode()).hexdigest()
    assert _adoption(folds).folds == folds


def test_adoption_digest_mismatch_refused() -> None:
    folds = _folds()
    digest = folds_digest(folds)
    changed = copy.deepcopy(folds)
    changed[0]["trades"][0]["r"] = 2.0
    with pytest.raises(ValidationError, match="trades_sha256"):
        _adoption(changed, trades_sha256=digest)


def test_adoption_embargo_violation_refused() -> None:
    folds = _folds()
    late = datetime.fromisoformat(folds[0]["test_from"]) - timedelta(hours=167)
    folds[0]["train_to"] = late.isoformat()
    with pytest.raises(ValidationError, match="embargo"):
        _adoption(folds)


@pytest.mark.parametrize("kept", [{}, {"gbt": True}, {"linear": True, "gbt": True}, {"linear": 1}])
def test_adoption_kept_keys_must_match_models(kept: dict[str, Any]) -> None:
    folds = _folds()
    folds[1]["trades"][0]["kept"] = kept
    with pytest.raises(ValidationError, match="kept"):
        _adoption(folds)


@pytest.mark.parametrize(
    "where, value, message",
    [
        (("fold",), 3, "numbered"),
        (("test_from",), (T0 + timedelta(days=30)).isoformat(), "order"),
        (("test_to",), (T0 + timedelta(days=91)).isoformat(), "inside"),
        (("test_to",), "2026-05-01T00:00:00", "UTC"),
        (("trades", 0, "closed"), (T0 + timedelta(days=59)).isoformat(), "closed"),
        (("trades", 0, "closed"), (T0 + timedelta(days=91)).isoformat(), "closed"),
        (("trades", 0, "r"), float("nan"), "finite"),
        (("trades", 0, "pair"), "BTC/EUR", "USDT"),
    ],
)
def test_adoption_bad_fold_refused(where: tuple[Any, ...], value: Any, message: str) -> None:
    folds = _folds()
    target: Any = folds[1]
    for key in where[:-1]:
        target = target[key]
    target[where[-1]] = value
    with pytest.raises(ValidationError, match=message):
        _adoption(folds)


@pytest.mark.parametrize(
    "ids",
    [
        {},
        {"rules": MODEL_ID},
        {"linear": "not-a-uuid"},
        {"linear": MODEL_ID.upper()},  # not canonical
        {"linear": MODEL_ID.replace("-", "")},  # not canonical
        {"linear": "{" + MODEL_ID + "}"},
    ],
)
def test_adoption_model_ids_must_be_rung_uuids(ids: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        _adoption(_folds(), model_version_ids=ids)


def test_adoption_model_ids_must_be_distinct() -> None:
    folds = _folds()
    for fold in folds:
        for trade in fold["trades"]:
            trade["kept"] = {"linear": trade["kept"]["linear"], "gbt": True}
    other = str(uuid.uuid4())
    assert _adoption(folds, model_version_ids={"linear": MODEL_ID, "gbt": other})
    with pytest.raises(ValidationError, match="different model for each rung"):
        _adoption(folds, model_version_ids={"linear": MODEL_ID, "gbt": MODEL_ID})


@pytest.mark.parametrize("trades", [{}, "trades", None, ({"pair": "BTC/USDT"},)])
def test_adoption_fold_trades_must_be_a_list(trades: Any) -> None:
    folds = _folds()
    folds[0]["trades"] = trades
    with pytest.raises(ValidationError, match="trades must be a list"):
        _adoption(folds)


def test_model_transition_must_change_status() -> None:
    data: dict[str, Any] = {
        "recorded_at": T0,
        "model_version_id": uuid.uuid4(),
        "strategy_key": "s1",
        "spec_hash": H,
        "name": "linear-filter-s1",
        "version": "1.0.0",
        "from_status": S.RESEARCH,
        "to_status": S.CANDIDATE,
        "trigger": "rules",
        "rule": "model.adopt",
        "reason": "adopted",
        "rules_sha256": None,
        "rules_signed": False,
        "evidence": {},
    }
    assert ModelTransition(**data).to_status is S.CANDIDATE
    with pytest.raises(ValidationError, match="both"):
        ModelTransition(**(data | {"to_status": S.RESEARCH}))


def _regime(volatility: RegimeLabel | None) -> RegimeClassification:
    return RegimeClassification(
        recorded_at=T0,
        feature_snapshot_id=uuid.uuid4(),
        model_version_id=uuid.uuid4(),
        label=RegimeLabel.TREND_UP,
        confidence="0.5",
        valid_until=T0 + timedelta(hours=1),
        volatility=volatility,
    )


@pytest.mark.parametrize("label", [None, RegimeLabel.UNCERTAIN, *sorted(VOLATILITY_LABELS)])
def test_regime_volatility_accepted(label: RegimeLabel | None) -> None:
    assert _regime(label).volatility == label


def test_regime_volatility_must_be_volatility_label() -> None:
    with pytest.raises(ValidationError, match="volatility"):
        _regime(RegimeLabel.TREND_UP)
