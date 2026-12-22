from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from trading_system.domain.models import ModelArtefact
from trading_system.models.artefact import (
    FORMAT,
    MAX_BYTES,
    MODELS_DIR_ENV,
    ArtefactDoc,
    ArtefactError,
    canonical_bytes,
    default_models_dir,
    load_artefact,
    predict,
)

T0 = datetime(2026, 12, 1, tzinfo=UTC)
NAME = "linear-filter-s1-1.0.0.json"


def _linear(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "format": FORMAT,
        "kind": "linear",
        "use": "trade_filter",
        "features": ["rsi14", "atr_pct"],
        "linear": {"intercept": 0.5, "coef": [2.0, -1.0], "mean": [1.0, 0.0], "scale": [2.0, 0.5]},
        "gbt": None,
    }
    return data | changes


def _leaf(value: float) -> dict[str, Any]:
    return {"feature": None, "threshold": None, "left": None, "right": None, "value": value}


def _split(feature: int, threshold: float, left: int, right: int) -> dict[str, Any]:
    return {
        "feature": feature,
        "threshold": threshold,
        "left": left,
        "right": right,
        "value": None,
    }


def _gbt(*trees: list[dict[str, Any]], **changes: Any) -> dict[str, Any]:
    nodes = trees or (
        [_split(0, 1.0, 1, 2), _leaf(10.0), _split(1, 0.0, 3, 4), _leaf(20.0), _leaf(30.0)],
        [_leaf(1.0)],
    )
    data = _linear(kind="gbt", linear=None)
    data["gbt"] = {"base": 0.5, "trees": [{"nodes": n} for n in nodes]}
    return data | changes


def _doc(data: dict[str, Any]) -> ArtefactDoc:
    return ArtefactDoc.model_validate(data)


def _record(data: bytes, **changes: Any) -> ModelArtefact:
    fields: dict[str, Any] = {
        "recorded_at": T0,
        "model_version_id": uuid.uuid4(),
        "name": "linear-filter-s1",
        "version": "1.0.0",
        "use": "trade_filter",
        "rung": "linear",
        "strategy_key": "s1",
        "spec_hash": "a" * 64,
        "features": ["rsi14", "atr_pct"],
        "artefact_name": NAME,
        "artefact_sha256": hashlib.sha256(data).hexdigest(),
        "data_from": T0 - timedelta(days=100),
        "data_to": T0,
        "embargo_hours": 168,
        "hyperparameters": {},
        "engine_version": "ml 1.0",
        "sample": [{"inputs": [3.0, 1.0], "prediction": 0.5}],
    }
    return ModelArtefact(**(fields | changes))


def _write(directory: Path, data: bytes, name: str = NAME) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(data)
    return path


@pytest.fixture
def stored(tmp_path: Path) -> tuple[Path, bytes]:
    data = canonical_bytes(_doc(_linear()))
    _write(tmp_path / "models", data)
    return tmp_path / "models", data


def test_predict_linear_known_values() -> None:
    # 0.5 + 2*(3-1)/2 - 1*(1-0)/0.5
    assert predict(_doc(_linear()), [3.0, 1.0]) == pytest.approx(0.5)


def test_predict_tree_hand_built() -> None:
    doc = _doc(_gbt())
    assert predict(doc, [1.0, 9.0]) == 11.5  # equal to the threshold goes left
    assert predict(doc, [2.0, 0.0]) == 21.5
    assert predict(doc, [2.0, 0.1]) == 31.5


@pytest.mark.parametrize("x", [[1.0], [1.0, 2.0, 3.0], [math.nan, 1.0], [math.inf, 1.0]])
def test_predict_refuses_bad_inputs(x: list[float]) -> None:
    for data in (_linear(), _gbt()):
        with pytest.raises(ArtefactError):
            predict(_doc(data), x)


def test_predict_refuses_non_finite_result() -> None:
    data = _linear()
    data["linear"]["coef"] = [1e308, 1e308]
    with pytest.raises(ArtefactError):
        predict(_doc(data), [1e10, 1e10])


@pytest.mark.parametrize(
    "nodes",
    [
        [_split(0, 1.0, 0, 1), _leaf(1.0)],  # points at itself
        [_split(0, 1.0, 1, 2), _split(0, 1.0, 0, 2), _leaf(1.0)],  # back to the root
        [_split(0, 1.0, 1, 2), _leaf(1.0)],  # child out of range
        [_split(0, 1.0, -1, 1), _leaf(1.0)],
        [_split(2, 1.0, 1, 2), _leaf(1.0), _leaf(2.0)],  # feature out of range
        [_split(-1, 1.0, 1, 2), _leaf(1.0), _leaf(2.0)],
        [_split(0, math.nan, 1, 2), _leaf(1.0), _leaf(2.0)],
        [_leaf(math.inf)],
        [_split(0, 1.0, 1, 2) | {"value": 1.0}, _leaf(1.0), _leaf(2.0)],
        [_leaf(1.0) | {"feature": 0}],
        [_leaf(1.0) | {"value": None}],
        [],
    ],
)
def test_cyclic_or_out_of_range_tree_refused(nodes: list[dict[str, Any]]) -> None:
    with pytest.raises(ValidationError):
        _doc(_gbt(nodes))


def test_deep_tree_is_evaluated_without_recursion() -> None:
    depth = 5000  # far beyond the interpreter's recursion limit
    chain = [_split(0, 1.0, i + 1, depth + 1) for i in range(depth)]
    chain += [_leaf(7.0), _leaf(0.0)]
    assert predict(_doc(_gbt(chain)), [0.0, 0.0]) == 7.5


def test_doc_with_both_sections_refused() -> None:
    both = _linear(gbt=_gbt()["gbt"])
    neither = _linear(linear=None)
    wrong = _gbt(kind="linear")
    for data in (both, neither, wrong):
        with pytest.raises(ValidationError):
            _doc(data)


@pytest.mark.parametrize(
    "section",
    [
        {"coef": [1.0]},
        {"mean": [1.0]},
        {"scale": [1.0, 0.0]},
        {"scale": [1.0, -1.0]},
        {"intercept": math.nan},
        {"coef": ["1.0", 1.0]},
    ],
)
def test_bad_linear_section_refused(section: dict[str, Any]) -> None:
    data = _linear()
    data["linear"] |= section
    with pytest.raises(ValidationError):
        _doc(data)


@pytest.mark.parametrize(
    "changes",
    [{"format": "ts-model/2"}, {"features": ["rsi14", "rsi14"]}, {"features": []}, {"x": 1}],
)
def test_bad_document_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _doc(_linear(**changes))


def test_canonical_bytes_stable() -> None:
    reordered = dict(reversed(list(_linear().items())))
    data = canonical_bytes(_doc(_linear()))
    assert data == canonical_bytes(_doc(reordered))
    assert data == canonical_bytes(ArtefactDoc.model_validate_json(data))
    assert data == json.dumps(_linear(), sort_keys=True, separators=(",", ":")).encode()


def test_default_models_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(MODELS_DIR_ENV, raising=False)
    assert default_models_dir() == Path("/freqtrade/user_data/models")
    monkeypatch.setenv(MODELS_DIR_ENV, str(tmp_path))
    assert default_models_dir() == tmp_path


def test_load_accepts_a_matching_artefact(stored: tuple[Path, bytes]) -> None:
    directory, data = stored
    assert load_artefact(directory, _record(data)) == _doc(_linear())


def test_load_refuses_sha_mismatch(stored: tuple[Path, bytes]) -> None:
    directory, data = stored
    with pytest.raises(ArtefactError, match="sha256"):
        load_artefact(directory, _record(data, artefact_sha256="0" * 64))


def test_load_refuses_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ArtefactError):
        load_artefact(tmp_path, _record(b""))
    with pytest.raises(ArtefactError):
        load_artefact(tmp_path / "absent", _record(b""))


@pytest.mark.parametrize(
    "name", ["../outside.json", "sub/inner.json", "/etc/passwd", "..", "", "a\x00.json"]
)
def test_load_refuses_path_traversal(stored: tuple[Path, bytes], name: str) -> None:
    directory, data = stored
    _write(directory.parent, data, "outside.json")
    _write(directory / "sub", data, "inner.json")
    # model_copy skips the record's own name pattern: the loader must check by itself
    record = _record(data).model_copy(update={"artefact_name": name})
    with pytest.raises(ArtefactError, match="name"):
        load_artefact(directory, record)


def test_load_refuses_symlink_escape(stored: tuple[Path, bytes]) -> None:
    directory, data = stored
    outside = _write(directory.parent / "elsewhere", data)
    (directory / "link.json").symlink_to(outside)
    with pytest.raises(ArtefactError, match="outside"):
        load_artefact(directory, _record(data, artefact_name="link.json"))
    (directory / "inside.json").symlink_to(directory / NAME)
    assert load_artefact(directory, _record(data, artefact_name="inside.json"))


def test_load_refuses_non_regular_file(tmp_path: Path) -> None:
    (tmp_path / NAME).mkdir()
    with pytest.raises(ArtefactError, match="regular"):
        load_artefact(tmp_path, _record(b""))


def test_load_refuses_fifo_without_blocking(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / NAME)
    with pytest.raises(ArtefactError, match="regular"):
        load_artefact(tmp_path, _record(b""))


def test_load_refuses_oversize(tmp_path: Path) -> None:
    data = canonical_bytes(_doc(_linear())) + b" " * MAX_BYTES
    _write(tmp_path, data)
    with pytest.raises(ArtefactError, match="bytes"):
        load_artefact(tmp_path, _record(data))


@pytest.mark.parametrize(
    "data", [b"not json", b"[" * 100_000, b"\x80\x04K\x01.", b'{"format":"ts-model/1"}']
)
def test_load_refuses_unparsable(tmp_path: Path, data: bytes) -> None:
    _write(tmp_path, data)
    with pytest.raises(ArtefactError):
        load_artefact(tmp_path, _record(data))


@pytest.mark.parametrize(
    "changes",
    [{"features": ["atr_pct", "rsi14"]}, {"rung": "gbt"}],
)
def test_load_refuses_feature_mismatch(stored: tuple[Path, bytes], changes: dict[str, Any]) -> None:
    directory, data = stored
    with pytest.raises(ArtefactError, match="does not match"):
        load_artefact(directory, _record(data, **changes))


@pytest.mark.parametrize("prediction", [0.5 + 1e-8, -0.5])
def test_load_refuses_sample_mismatch(stored: tuple[Path, bytes], prediction: float) -> None:
    directory, data = stored
    sample = [
        {"inputs": [3.0, 1.0], "prediction": 0.5},
        {"inputs": [3.0, 1.0], "prediction": prediction},
    ]
    with pytest.raises(ArtefactError, match="sample"):
        load_artefact(directory, _record(data, sample=sample))
