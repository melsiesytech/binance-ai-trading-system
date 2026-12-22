"""The ladder's model fits, exported to the ``ts-model/1`` artefact format that
``trading_system.models`` evaluates with plain Python. ``lightgbm`` is imported only inside
``fit_gbt``: nothing else in the package needs it."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from trading_system.models.artefact import ArtefactDoc, GbtSpec, LinearSpec, Tree, TreeNode
from trading_system.research.ml.config import GbtConfig

_PACKAGE = Path(__file__).resolve().parents[2]  # src/trading_system


def _models_yaml() -> Path:
    """``config/research/models.yaml``, found as the grammar library finds config/."""
    config = Path(os.environ.get("TRADING_SYSTEM_CONFIG_DIR", "/freqtrade/config"))
    if not config.is_dir():
        config = Path(__file__).resolve().parents[4] / "config"
    return config / "research" / "models.yaml"


def lightgbm_version() -> str:
    try:
        return importlib.metadata.version("lightgbm")
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def ml_code_hash() -> str:
    """sha256 over the code and settings a trained model depends on: ``research/ml/*.py``,
    ``models/inputs.py``, ``models/artefact.py``, the ``lightgbm`` version and
    ``models.yaml``."""
    digest = hashlib.sha256()
    sources = sorted((_PACKAGE / "research" / "ml").glob("*.py"))
    sources += [_PACKAGE / "models" / "inputs.py", _PACKAGE / "models" / "artefact.py"]
    for path in sources:
        digest.update(path.relative_to(_PACKAGE).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    digest.update(f"lightgbm {lightgbm_version()}\0".encode())
    digest.update(_models_yaml().read_bytes())
    return digest.hexdigest()


def _checked(X: np.ndarray, y: np.ndarray, features: Sequence[str]) -> tuple[np.ndarray, ...]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(X) == 0:
        raise ValueError(f"X {X.shape} and y {y.shape} must be (n, d) and (n,) with n > 0")
    if X.shape[1] != len(features):
        raise ValueError(f"X has {X.shape[1]} columns for {len(features)} features")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite")
    return X, y


def fit_linear(X: np.ndarray, y: np.ndarray, alpha: float, features: Sequence[str]) -> ArtefactDoc:
    """Ridge regression of R on the standardised inputs (training mean and population std; a
    constant column gets scale 1), in closed form; the intercept is mean(y)."""
    if not (np.isfinite(alpha) and alpha > 0):
        raise ValueError(f"alpha must be finite and above zero, got {alpha}")
    X, y = _checked(X, y, features)
    mean = X.mean(axis=0)
    constant = np.all(X[0] == X, axis=0)
    scale = np.where(constant, 1.0, X.std(axis=0))
    if not (np.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError("a feature's scale is not finite and above zero")
    Z = (X - mean) / scale
    intercept = float(y.mean())
    gram = Z.T @ Z + alpha * np.eye(Z.shape[1])
    coef = np.linalg.solve(gram, Z.T @ (y - intercept))
    return ArtefactDoc(
        format="ts-model/1",
        kind="linear",
        use="trade_filter",
        features=list(features),
        linear=LinearSpec(
            intercept=intercept,
            coef=[float(v) for v in coef],
            mean=[float(v) for v in mean],
            scale=[float(v) for v in scale],
        ),
    )


def gbt_params(cfg: GbtConfig) -> dict[str, Any]:
    """The LightGBM parameters of a fit: the config plus the fixed settings that make it
    a deterministic, single-threaded regression."""
    return {
        "objective": "regression",
        "num_leaves": cfg.num_leaves,
        "max_depth": cfg.max_depth,
        "learning_rate": float(cfg.learning_rate),
        "min_data_in_leaf": cfg.min_data_in_leaf,
        "lambda_l2": float(cfg.lambda_l2),
        "seed": cfg.seed,
        "deterministic": True,
        "num_threads": 1,
        "verbose": -1,
    }


def _tree_nodes(structure: Mapping[str, Any], n_features: int) -> list[TreeNode]:
    """A dumped tree in pre-order, so that every child's index follows its parent's. Only
    numerical ``<=`` splits are accepted; inputs are never missing (``model_inputs``), so the
    missing-value direction never applies, but zero-as-missing would and is refused."""
    nodes: list[TreeNode | None] = []

    def walk(node: Mapping[str, Any]) -> int:
        index = len(nodes)
        nodes.append(None)
        if "leaf_value" in node:
            nodes[index] = TreeNode(value=float(node["leaf_value"]))
            return index
        if node.get("decision_type") != "<=" or node.get("missing_type") == "Zero":
            kind, missing = node.get("decision_type"), node.get("missing_type")
            raise ValueError(f"unsupported split: {kind}, missing values {missing}")
        feature = int(node["split_feature"])
        if not 0 <= feature < n_features:
            raise ValueError(f"split on feature {feature} of {n_features}")
        left = walk(node["left_child"])
        right = walk(node["right_child"])
        nodes[index] = TreeNode(
            feature=feature, threshold=float(node["threshold"]), left=left, right=right
        )
        return index

    walk(structure)
    return [node for node in nodes if node is not None]


def fit_gbt(X: np.ndarray, y: np.ndarray, cfg: GbtConfig, features: Sequence[str]) -> ArtefactDoc:
    """Gradient-boosted regression trees of R, exported tree by tree through
    ``booster.dump_model()``. LightGBM folds the training mean into the first tree's leaves,
    so the base is 0."""
    import lightgbm

    X, y = _checked(X, y, features)
    booster = lightgbm.train(
        gbt_params(cfg), lightgbm.Dataset(X, y), num_boost_round=cfg.num_boost_round
    )
    dump = booster.dump_model()
    if int(dump.get("num_tree_per_iteration", 1)) != 1:
        raise ValueError("expected one tree per iteration")
    trees = [
        Tree(nodes=_tree_nodes(info["tree_structure"], len(features))) for info in dump["tree_info"]
    ]
    return ArtefactDoc(
        format="ts-model/1",
        kind="gbt",
        use="trade_filter",
        features=list(features),
        gbt=GbtSpec(base=0.0, trees=trees),
    )
