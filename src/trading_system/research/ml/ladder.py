"""The model ladder of one strategy over one in-sample window (spec 6.6).

Per walk-forward fold, each rung above the rules (``linear``, then ``gbt``) is trained on the
fold's purged and embargoed training trades and marks which of the fold's test trades it keeps
(``predict > 0``). A trade without inputs is always kept: the model can only remove a trade it
can judge. The final models are trained on every trade with inputs and written as canonical
JSON artefacts. The ledger gets, in one transaction, a ``ModelVersion`` and a ``ModelArtefact``
per rung and one ``ModelAdoption`` holding the raw folds; governance recomputes the adoption
test from them. Nothing here writes a model status: a new model stays RESEARCH.

The ladder's hyperparameters are fixed (``models.yaml``) and only ``max_ladders_per_window``
ladders may be trained per window, so the folds cannot be mined by retraining."""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from trading_system.domain.models import (
    ModelAdoption,
    ModelArtefact,
    ModelUse,
    Rung,
    folds_digest,
)
from trading_system.domain.types import Record
from trading_system.domain.versions import ModelVersion
from trading_system.governance.rules import ModelRule
from trading_system.models.artefact import ArtefactDoc, canonical_bytes, predict
from trading_system.models.inputs import MODEL_FEATURES
from trading_system.persistence.ledger import Ledger
from trading_system.research.ml.config import ModelTrainingConfig
from trading_system.research.ml.dataset import LabelledTrade
from trading_system.research.ml.fit import fit_gbt, fit_linear, lightgbm_version, ml_code_hash
from trading_system.research.ml.splits import walk_forward
from trading_system.research.screener.trials import ScreenRefused, in_sample_end

LADDER_RUNGS: tuple[Rung, ...] = ("linear", "gbt")
USE: ModelUse = "trade_filter"
ENGINE_VERSION = "research.ml 12.0"
_EVER = datetime(1970, 1, 1, tzinfo=UTC)

Fitter = Callable[[np.ndarray, np.ndarray], ArtefactDoc]


class LadderRefused(ValueError):
    """A ladder that may not be trained (range into the holdout, window already used, too
    few trades). Raised before anything is fitted, written or recorded."""


@dataclass(frozen=True)
class LadderResult:
    adoption: ModelAdoption
    artefacts: dict[str, ModelArtefact]


def _window_filters(key: str, spec: str, end: datetime) -> dict[str, Any]:
    return {"strategy_key": key, "spec_hash": spec, "use": USE, "data_to": end}


def check_window(
    ledger: Ledger,
    key: str,
    spec: str,
    start: datetime,
    end: datetime,
    rule: ModelRule,
    now: datetime,
) -> uuid.UUID | None:
    """Refuse a range that does not end at the in-sample end in force at ``now`` (one window:
    a moved end would mine the folds) or a window that already holds
    ``max_ladders_per_window`` ladders. Reads the ledger only; call it before any data is
    read. Returns the newest ladder of the window (for the write's newest-row check)."""
    for name, moment in (("start", start), ("end", end), ("now", now)):
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise LadderRefused(f"{name} must be timezone-aware")
    if not start < end:
        raise LadderRefused(f"start {start.isoformat()} must be before end {end.isoformat()}")
    try:
        limit = in_sample_end(ledger, now)
    except ScreenRefused as exc:
        raise LadderRefused(str(exc)) from exc
    if end > limit:
        raise LadderRefused(
            f"end {end.isoformat()} reaches the holdout window (in-sample ends {limit.isoformat()})"
        )
    if end != limit:
        raise LadderRefused(
            f"end {end.isoformat()} is not the in-sample end in force ({limit.isoformat()})"
        )
    filters = _window_filters(key, spec, end)
    ladders = ledger.recorded_since(ModelAdoption, _EVER, **filters)
    if len(ladders) >= rule.max_ladders_per_window:
        raise LadderRefused(
            f"the window ending {end.isoformat()} already has {len(ladders)} ladder(s) for "
            f"this spec; at most {rule.max_ladders_per_window}"
        )
    return ladders[0].id if ladders else None


def _fitters(cfg: ModelTrainingConfig) -> dict[Rung, Fitter]:
    features = list(MODEL_FEATURES)
    alpha = float(cfg.linear.alpha)
    return {
        "linear": lambda X, y: fit_linear(X, y, alpha, features),
        "gbt": lambda X, y: fit_gbt(X, y, cfg.gbt, features),
    }


def _matrix(trades: Sequence[LabelledTrade], rows: Sequence[int]) -> tuple[np.ndarray, ...]:
    usable = [i for i in rows if trades[i].inputs is not None]
    X = np.array([trades[i].inputs for i in usable], dtype=float).reshape(-1, len(MODEL_FEATURES))
    y = np.array([trades[i].r for i in usable], dtype=float)
    return X, y


def _kept(doc: ArtefactDoc | None, trade: LabelledTrade) -> bool:
    if doc is None or trade.inputs is None:
        return True
    return bool(predict(doc, trade.inputs) > 0)


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


def _write_new(models_dir: Path, name: str, data: bytes) -> Path:
    """``data`` as ``models_dir/name``, never replacing an existing file: written to a
    temporary file, synced, then linked to its name (which fails if the name exists)."""
    target = models_dir / name
    fd, temp = tempfile.mkstemp(dir=models_dir, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp, 0o644)
        os.link(temp, target)  # FileExistsError: an existing name is never overwritten
    finally:
        os.unlink(temp)
    return target


def _remove(paths: Sequence[Path]) -> None:
    for path in paths:
        # best effort: the record was not written, so nothing refers to the file
        with contextlib.suppress(OSError):
            path.unlink()


def train_ladder(
    ledger: Ledger,
    trades: Sequence[LabelledTrade],
    *,
    key: str,
    version: str,
    spec: str,
    start: datetime,
    end: datetime,
    rule: ModelRule,
    cfg: ModelTrainingConfig,
    models_dir: Path,
    now: datetime,
) -> LadderResult:
    """Train, write and record one ladder; see the module doc. ``version`` is the strategy's
    version (the models are versioned on their own)."""
    newest = check_window(ledger, key, spec, start, end, rule, now)  # before trades are read
    embargo = timedelta(hours=rule.embargo_hours)
    folds = walk_forward(trades, start, end, rule.folds, embargo)
    everyone = range(len(trades))
    X_all, y_all = _matrix(trades, everyone)
    if len(X_all) < cfg.min_train_trades:
        raise LadderRefused(
            f"{len(X_all)} trades with model inputs; at least {cfg.min_train_trades} needed"
        )
    fitters = _fitters(cfg)

    trained = dict.fromkeys(LADDER_RUNGS, False)
    fold_rows: list[dict[str, Any]] = []
    for fold in folds:
        X, y = _matrix(trades, fold.train)
        docs: dict[Rung, ArtefactDoc | None] = {}
        for rung in LADDER_RUNGS:
            docs[rung] = fitters[rung](X, y) if len(X) >= cfg.min_train_trades else None
            trained[rung] |= docs[rung] is not None
        fold_rows.append(
            {
                "fold": fold.index,
                "train_to": _iso(fold.train_to),
                "test_from": _iso(fold.test_from),
                "test_to": _iso(fold.test_to),
                "trades": [
                    {
                        "pair": trades[i].pair,
                        "closed": _iso(trades[i].exit_at),
                        "r": float(trades[i].r),
                        "kept": {rung: _kept(docs[rung], trades[i]) for rung in LADDER_RUNGS},
                    }
                    for i in fold.test
                ],
            }
        )

    finals = {rung: fitters[rung](X_all, y_all) for rung in LADDER_RUNGS}
    ladder_id = uuid.uuid4()
    code_hash = ml_code_hash(cfg)
    sample_x = [[float(v) for v in row] for row in X_all[: cfg.sample_rows]]
    hyper = {"linear": cfg.linear.model_dump(mode="json"), "gbt": cfg.gbt.model_dump(mode="json")}
    records: list[Record] = []
    files: list[tuple[str, bytes]] = []
    artefacts: dict[str, ModelArtefact] = {}
    versions: dict[str, str] = {}
    for rung in LADDER_RUNGS:
        doc = finals[rung]
        name = f"{rung}-filter-{key}"[:64]
        number = 1 + len(ledger.recorded_since(ModelVersion, _EVER, name=name))
        model = ModelVersion(
            recorded_at=now,
            name=name,
            version=f"{number}.0.0",
            kind="ml",
            code_hash=code_hash,
            trained_until=end,
            metrics={"ladder_id": str(ladder_id), "trades": len(X_all), "trained": trained[rung]},
        )
        data = canonical_bytes(doc)
        sha = hashlib.sha256(data).hexdigest()
        filename = f"{model.name}-{model.version}-{sha[:8]}.json"
        art = ModelArtefact(
            recorded_at=now,
            model_version_id=model.id,
            name=model.name,
            version=model.version,
            use=USE,
            rung=rung,
            strategy_key=key,
            spec_hash=spec,
            features=list(doc.features),
            artefact_name=filename,
            artefact_sha256=sha,
            data_from=start,
            data_to=end,
            embargo_hours=rule.embargo_hours,
            hyperparameters=hyper[rung],
            engine_version=f"{ENGINE_VERSION}; lightgbm {lightgbm_version()}",
            sample=[{"inputs": x, "prediction": predict(doc, x)} for x in sample_x],
        )
        records += [model, art]
        files.append((filename, data))
        artefacts[rung] = art
        versions[rung] = str(model.id)
    adoption = ModelAdoption(
        recorded_at=now,
        ladder_id=ladder_id,
        strategy_key=key,
        spec_hash=spec,
        use=USE,
        data_from=start,
        data_to=end,
        embargo_hours=rule.embargo_hours,
        folds=fold_rows,
        trades_sha256=folds_digest(fold_rows),
        model_version_ids=versions,
    )

    written: list[Path] = []
    try:
        for filename, data in files:
            written.append(_write_new(models_dir, filename, data))
        ledger.record_all(
            [*records, adoption],
            newest_check=(ModelAdoption, _window_filters(key, spec, end), newest),
        )
    except BaseException:
        _remove(written)
        raise
    return LadderResult(adoption=adoption, artefacts=artefacts)
