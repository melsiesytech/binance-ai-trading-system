"""Model fitting and export to the ``ts-model/1`` artefact format (Phase 12, Task 7)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from trading_system.models.artefact import ArtefactDoc, canonical_bytes, predict
from trading_system.models.inputs import MODEL_FEATURES
from trading_system.research.ml.config import load_model_training_config
from trading_system.research.ml.fit import fit_gbt, fit_linear, ml_code_hash

ROOT = Path(__file__).resolve().parents[3]
CFG = load_model_training_config(ROOT / "config" / "research" / "models.yaml")
FEATURES = list(MODEL_FEATURES)


def _data(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(FEATURES))) * np.arange(1, len(FEATURES) + 1)
    y = 0.3 * X[:, 0] - 0.2 * np.abs(X[:, 1]) + 0.1 * (X[:, 2] > 0) + rng.normal(size=n)
    return X, y


def test_config_loads_exactly() -> None:
    assert CFG.version == "1.0.0"
    assert str(CFG.linear.alpha) == "10" and str(CFG.gbt.learning_rate) == "0.05"
    assert (CFG.gbt.num_leaves, CFG.gbt.max_depth, CFG.gbt.num_boost_round) == (7, 3, 100)
    assert (CFG.gbt.min_data_in_leaf, str(CFG.gbt.lambda_l2), CFG.gbt.seed) == (30, "1", 0)
    assert (CFG.min_train_trades, CFG.sample_rows) == (100, 20)


def test_fit_linear_recovers_coefficients() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(loc=5.0, scale=[1.0, 2.0, 0.5], size=(5000, 3))
    X = np.column_stack([X, np.full(5000, 7.0)])  # a constant column: std 0 becomes 1
    y = 0.5 + 2.0 * X[:, 0] - 1.0 * X[:, 1] + 4.0 * X[:, 2] + rng.normal(size=5000) * 0.01
    doc = fit_linear(X, y, 1e-6, ["atr_pct", "vol_rank", "rsi14", "ret_z"])
    assert isinstance(doc, ArtefactDoc) and doc.kind == "linear" and doc.use == "trade_filter"
    spec = doc.linear
    assert spec is not None
    assert spec.scale[3] == 1.0 and spec.coef[3] == pytest.approx(0.0, abs=1e-9)
    raw = [c / s for c, s in zip(spec.coef, spec.scale, strict=True)]
    assert raw[:3] == pytest.approx([2.0, -1.0, 4.0], abs=1e-3)
    assert spec.intercept == pytest.approx(float(np.mean(y)))
    assert predict(doc, [5.0, 5.0, 5.0, 7.0]) == pytest.approx(0.5 + 25.0, abs=1e-2)
    assert all(type(v) is float for v in [spec.intercept, *spec.coef, *spec.mean, *spec.scale])


def test_fit_linear_refuses_bad_input() -> None:
    X, y = _data(50)
    with pytest.raises(ValueError):
        fit_linear(X, y[:-1], 10.0, FEATURES)
    with pytest.raises(ValueError):
        fit_linear(X, y, 0.0, FEATURES)
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_linear(X, y, 10.0, FEATURES)


def test_gbt_export_matches_booster() -> None:
    lgb = pytest.importorskip("lightgbm")
    X, y = _data(500)
    doc = fit_gbt(X, y, CFG.gbt, FEATURES)
    assert doc.kind == "gbt" and doc.gbt is not None and doc.features == FEATURES
    assert len(doc.gbt.trees) == CFG.gbt.num_boost_round
    params = {
        "objective": "regression",
        "num_leaves": 7,
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_data_in_leaf": 30,
        "lambda_l2": 1.0,
        "seed": 0,
        "deterministic": True,
        "num_threads": 1,
        "verbose": -1,
    }
    booster = lgb.train(params, lgb.Dataset(X, y), num_boost_round=100)
    expected = booster.predict(X)
    ours = np.array([predict(doc, row.tolist()) for row in X])
    assert float(np.max(np.abs(ours - expected))) <= 1e-9
    assert np.std(ours) > 0  # the trees split: the comparison is not vacuous


def test_gbt_deterministic_sha() -> None:
    pytest.importorskip("lightgbm")
    X, y = _data(400, seed=3)
    first = canonical_bytes(fit_gbt(X, y, CFG.gbt, FEATURES))
    assert canonical_bytes(fit_gbt(X.copy(), y.copy(), CFG.gbt, FEATURES)) == first


def test_ml_code_hash_is_stable_hex() -> None:
    value = ml_code_hash(CFG)
    assert len(value) == 64 and int(value, 16) >= 0
    assert ml_code_hash(CFG.model_copy()) == value


def test_ml_code_hash_follows_the_loaded_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hash covers the settings the ladder loaded, not a file an environment variable
    points to."""
    value = ml_code_hash(CFG)
    monkeypatch.setenv("TRADING_SYSTEM_CONFIG_DIR", "/nowhere")
    assert ml_code_hash(CFG) == value
    changed = CFG.model_copy(update={"gbt": CFG.gbt.model_copy(update={"seed": 1})})
    assert ml_code_hash(changed) != value


def test_config_refuses_unquoted_decimals() -> None:
    from pydantic import ValidationError

    from trading_system.research.ml.config import ModelTrainingConfig

    raw = CFG.model_dump(mode="json")
    raw["linear"]["alpha"] = 10.0
    with pytest.raises(ValidationError, match="quoted"):
        ModelTrainingConfig.model_validate(raw)


def test_tree_export_refuses_what_predict_cannot_evaluate() -> None:
    from trading_system.research.ml.fit import _tree_nodes

    leaf = {"leaf_value": 0.1}
    split = {"split_feature": 0, "threshold": 0.5, "decision_type": "<=", "missing_type": "None"}
    nodes = _tree_nodes(split | {"left_child": leaf, "right_child": leaf}, 1)
    assert [n.left for n in nodes] == [1, None, None] and nodes[0].right == 2
    for bad in (
        split | {"decision_type": "=="},  # categorical
        split | {"missing_type": "Zero"},  # zero as missing
        split | {"split_feature": 3},  # beyond the features
    ):
        with pytest.raises(ValueError):
            _tree_nodes(bad | {"left_child": leaf, "right_child": leaf}, 1)
