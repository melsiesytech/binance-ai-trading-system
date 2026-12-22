"""The model artefact file format ``ts-model/1``, its evaluation and its verified loading.

An artefact is canonical JSON holding one linear model or one set of boosted trees. It is
data only: nothing in it is ever executed. Every failure to read, verify or evaluate one
raises ``ArtefactError``, so that the caller can fail closed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from trading_system.domain.models import MAX_FEATURES, ModelArtefact, ModelUse, Rung

FORMAT = "ts-model/1"
MAX_BYTES = 5_000_000
MODELS_DIR_ENV = "TRADING_SYSTEM_MODELS_DIR"
_DEFAULT_MODELS_DIR = "/freqtrade/user_data/models"
_TOLERANCE = 1e-9


class ArtefactError(ValueError):
    """A model artefact that cannot be trusted or evaluated."""


def default_models_dir() -> Path:
    return Path(os.environ.get(MODELS_DIR_ENV) or _DEFAULT_MODELS_DIR)


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class LinearSpec(_Strict):
    intercept: float
    coef: list[float]
    mean: list[float]
    scale: list[float]

    @model_validator(mode="after")
    def _positive_scale(self) -> LinearSpec:
        if not all(s > 0 for s in self.scale):
            raise ValueError("every scale must be above zero")
        return self


class TreeNode(_Strict):
    """A leaf has ``value`` only; a split has the other four."""

    feature: int | None = Field(default=None, ge=0)
    threshold: float | None = None
    left: int | None = None
    right: int | None = None
    value: float | None = None

    @model_validator(mode="after")
    def _leaf_or_split(self) -> TreeNode:
        split = [x is not None for x in (self.feature, self.threshold, self.left, self.right)]
        leaf = self.value is not None
        if not (all(split) and not leaf or leaf and not any(split)):
            raise ValueError("a node is a leaf (value) or a split (feature, threshold, children)")
        return self


class Tree(_Strict):
    nodes: list[TreeNode] = Field(min_length=1)  # node 0 is the root

    @model_validator(mode="after")
    def _children_after_parent(self) -> Tree:
        # a child's index is above its parent's, so every walk ends: no cycle is possible
        for index, node in enumerate(self.nodes):
            for child in (node.left, node.right):
                if child is not None and not index < child < len(self.nodes):
                    raise ValueError(f"node {index}: child {child} must follow it in the tree")
        return self


class GbtSpec(_Strict):
    base: float
    trees: list[Tree]


class ArtefactDoc(_Strict):
    format: Literal["ts-model/1"]
    kind: Rung
    use: ModelUse
    features: list[str] = Field(min_length=1, max_length=MAX_FEATURES)
    linear: LinearSpec | None = None
    gbt: GbtSpec | None = None

    @model_validator(mode="after")
    def _consistent(self) -> ArtefactDoc:
        n = len(self.features)
        if len(set(self.features)) != n:
            raise ValueError("feature names must be unique")
        sections = {"linear": self.linear is not None, "gbt": self.gbt is not None}
        if sections != {name: name == self.kind for name in sections}:
            raise ValueError(f"a {self.kind} model holds exactly the {self.kind} section")
        if self.linear is not None:
            lengths = {len(self.linear.coef), len(self.linear.mean), len(self.linear.scale)}
            if lengths != {n}:
                raise ValueError(f"coef, mean and scale must each hold {n} values")
        if self.gbt is not None:
            for tree in self.gbt.trees:
                if any(node.feature is not None and node.feature >= n for node in tree.nodes):
                    raise ValueError(f"a tree splits on a feature index of {n} or more")
        return self


def canonical_bytes(doc: ArtefactDoc) -> bytes:
    """The one byte form of a document (sorted keys, no spaces, UTF-8): what is written
    and hashed."""
    return json.dumps(
        doc.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _leaf_value(tree: Tree, x: Sequence[float]) -> float:
    index = 0
    # each step moves to a higher index, so len(nodes) steps reach a leaf
    for _ in range(len(tree.nodes)):
        node = tree.nodes[index]
        if node.value is not None:
            return node.value
        if node.feature is None or node.threshold is None:
            break
        if node.left is None or node.right is None:
            break
        index = node.left if x[node.feature] <= node.threshold else node.right
    raise ArtefactError("tree walk did not reach a leaf")


def predict(doc: ArtefactDoc, x: Sequence[float]) -> float:
    """The model's output for inputs ``x``, ordered as ``doc.features``."""
    if len(x) != len(doc.features) or not all(math.isfinite(v) for v in x):
        raise ArtefactError(f"inputs must be {len(doc.features)} finite values")
    if doc.linear is not None:
        spec = doc.linear
        out = spec.intercept + sum(
            c * (v - m) / s for c, v, m, s in zip(spec.coef, x, spec.mean, spec.scale, strict=True)
        )
    elif doc.gbt is not None:
        out = doc.gbt.base + sum(_leaf_value(tree, x) for tree in doc.gbt.trees)
    else:
        raise ArtefactError("the document holds no model")
    if not math.isfinite(out):
        raise ArtefactError("the model's output is not finite")
    return float(out)


def _read(models_dir: Path, name: str) -> bytes:
    """The bytes of the regular file ``name`` inside ``models_dir``, at most MAX_BYTES."""
    if name in ("", ".", "..") or any(c in name for c in "/\\\0"):
        raise ArtefactError(f"artefact name {name!r} is not a plain file name")
    root = models_dir.resolve(strict=True)
    path = (root / name).resolve(strict=True)  # follows links: the target must stay inside
    if not path.is_relative_to(root):
        raise ArtefactError(f"artefact {name} points outside the models directory")
    # O_NOFOLLOW: no link swapped in after the check; O_NONBLOCK: a FIFO cannot hang us
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ArtefactError(f"artefact {name} is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(MAX_BYTES + 1)
    finally:
        os.close(fd)
    if len(data) > MAX_BYTES:
        raise ArtefactError(f"artefact {name} is over {MAX_BYTES} bytes")
    return data


def _load(models_dir: Path, art: ModelArtefact) -> ArtefactDoc:
    data = _read(models_dir, art.artefact_name)
    if hashlib.sha256(data).hexdigest() != art.artefact_sha256:
        raise ArtefactError(f"artefact {art.artefact_name}: sha256 differs from the record")
    doc = ArtefactDoc.model_validate_json(data)
    if (doc.kind, doc.use, doc.features) != (art.rung, art.use, art.features):
        raise ArtefactError(f"artefact {art.artefact_name}: kind, use or features does not match")
    if not art.sample:
        raise ArtefactError("the record has no sample to reproduce")
    for row in art.sample:
        if not abs(predict(doc, row["inputs"]) - row["prediction"]) <= _TOLERANCE:
            raise ArtefactError(f"artefact {art.artefact_name}: a sample is not reproduced")
    return doc


def load_artefact(models_dir: Path, art: ModelArtefact) -> ArtefactDoc:
    """The document ``art`` names, verified against it. Every failure is ``ArtefactError``."""
    try:
        return _load(models_dir, art)
    except ArtefactError:
        raise
    except Exception as exc:  # fail closed: whatever went wrong, the file is not usable
        raise ArtefactError(f"artefact {art.artefact_name!r}: {exc}") from exc
