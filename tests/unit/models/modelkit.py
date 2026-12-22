"""Builders for model governance tests: a strategy row, a holdout anchor and one recorded
ladder (``ModelVersion`` + ``ModelArtefact`` per rung, the artefact files, one
``ModelAdoption``) whose folds make a chosen rung the adopted one."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.intelligence import StrategyDefinition, transition
from trading_system.domain.models import ModelAdoption, ModelArtefact, folds_digest
from trading_system.domain.versions import ModelVersion
from trading_system.evidence.holdout import anchor_end, current_window
from trading_system.evidence.trials import spec_hash
from trading_system.governance.rules import ModelRule, load_rules
from trading_system.models.artefact import ArtefactDoc, canonical_bytes, predict
from trading_system.persistence.ledger import Ledger
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
KEY = "trend-pullback"
ITEM = load_registry(ROOT / "config/strategies")[KEY]
SPEC = spec_hash(
    KEY, ITEM.definition.version, ITEM.config_version.config_hash, ITEM.definition.code_hash
)
_RULE = load_rules(ROOT / "config/intelligence/governance.yaml").models
assert _RULE is not None
RULE: ModelRule = _RULE
NOW = datetime(2026, 12, 12, 12, tzinfo=UTC)
ANCHOR = datetime(2026, 12, 12, tzinfo=UTC)  # anchor_end(ledger, NOW)
LIMIT = current_window(ANCHOR, NOW).start  # the in-sample end in force at NOW
WIDTH = timedelta(weeks=10)  # one fold's test window
US = timedelta(microseconds=1)
FEATURES = ["rsi14", "atr_pct"]
_EVER = datetime(1970, 1, 1, tzinfo=UTC)
_PATH = {
    StrategyStatus.DRAFT: (),
    StrategyStatus.SCREENED: (StrategyStatus.SCREENED,),
    StrategyStatus.CONFIRMED: (StrategyStatus.SCREENED, StrategyStatus.CONFIRMED),
    StrategyStatus.PAPER: (StrategyStatus.SCREENED, StrategyStatus.CONFIRMED, StrategyStatus.PAPER),
}


def anchor(ledger: Ledger) -> datetime:
    """Record the holdout anchor (``ANCHOR``); the in-sample end at ``NOW`` is ``LIMIT``."""
    return anchor_end(ledger, NOW)


def strategy(
    ledger: Ledger, status: StrategyStatus = StrategyStatus.CONFIRMED, at: datetime | None = None
) -> StrategyDefinition:
    """trend-pullback's ledger row, moved to ``status`` (direct rows, no transitions)."""
    at = at or NOW - timedelta(days=1)
    cv = ledger.record(ITEM.config_version.model_copy(update={"recorded_at": at}))
    row = ledger.record(
        ITEM.definition.model_copy(update={"recorded_at": at, "config_version_id": cv.id})
    )
    for step, to in enumerate(_PATH[status], start=1):
        row = ledger.record(transition(row, to, at + step * US))
    return row


def linear_doc(intercept: float = 0.5) -> ArtefactDoc:
    return ArtefactDoc.model_validate(
        {
            "format": "ts-model/1",
            "kind": "linear",
            "use": "trade_filter",
            "features": FEATURES,
            "linear": {
                "intercept": intercept,
                "coef": [2.0, -1.0],
                "mean": [50.0, 0.01],
                "scale": [10.0, 0.005],
            },
        }
    )


def gbt_doc() -> ArtefactDoc:
    leaf = {"value": 0.25}
    return ArtefactDoc.model_validate(
        {
            "format": "ts-model/1",
            "kind": "gbt",
            "use": "trade_filter",
            "features": FEATURES,
            "gbt": {
                "base": 0.1,
                "trees": [
                    {
                        "nodes": [
                            {"feature": 0, "threshold": 50.0, "left": 1, "right": 2},
                            {"value": -0.5},
                            leaf,
                        ]
                    }
                ],
            },
        }
    )


def folds(
    adopted: str, *, data_to: datetime = LIMIT, n: int = 60, count: int = 4
) -> list[dict[str, Any]]:
    """``count`` folds ending at ``data_to``. Every other trade wins 2 R, the rest lose 1 R.
    The adopted rung keeps the winners and every fifth loser (the bound rises); a rung that is
    not adopted keeps what the rung below it keeps (no fold raised)."""
    out = []
    for k in range(count):
        test_from = data_to - (count - k) * WIDTH
        test_to = test_from + WIDTH - timedelta(hours=1)
        trades = []
        for i in range(n):
            win = i % 2 == 0
            picked = win or i % 10 == 1
            linear = picked if adopted == "linear" else True
            gbt = picked if adopted == "gbt" else linear
            trades.append(
                {
                    "pair": "BTC/USDT",
                    "closed": (test_from + (test_to - test_from) * (i + 1) / (n + 1)).isoformat(),
                    "r": 2.0 if win else -1.0,
                    "kept": {"linear": linear, "gbt": gbt},
                }
            )
        out.append(
            {
                "fold": k + 1,
                "train_to": (test_from - timedelta(hours=RULE.embargo_hours + 1)).isoformat(),
                "test_from": test_from.isoformat(),
                "test_to": test_to.isoformat(),
                "trades": trades,
            }
        )
    return out


@dataclass(frozen=True)
class Ladder:
    adoption: ModelAdoption
    versions: dict[str, ModelVersion]
    artefacts: dict[str, ModelArtefact]


def ladder(
    ledger: Ledger,
    models_dir: Path,
    adopted: str = "linear",
    *,
    data_to: datetime = LIMIT,
    at: datetime = NOW - timedelta(hours=1),
    spec: str = SPEC,
    key: str = KEY,
    fold_count: int = 4,
    embargo_hours: int | None = None,
    features: list[str] | None = None,
    trained: bool = True,
) -> Ladder:
    """One ladder as ``research models train`` records it, adopting ``adopted``."""
    models_dir.mkdir(parents=True, exist_ok=True)
    embargo = RULE.embargo_hours if embargo_hours is None else embargo_hours
    rows = folds(adopted, data_to=data_to, count=fold_count)
    ladder_id = uuid.uuid4()
    versions: dict[str, ModelVersion] = {}
    artefacts: dict[str, ModelArtefact] = {}
    for rung, doc in (("linear", linear_doc()), ("gbt", gbt_doc())):
        if features is not None:
            doc = doc.model_copy(update={"features": features})
        name = f"{rung}-filter-{key}"
        number = 1 + len(ledger.recorded_since(ModelVersion, _EVER, name=name))
        model = ModelVersion(
            recorded_at=at,
            name=name,
            version=f"{number}.0.0",
            kind="ml",
            code_hash="c" * 64,
            trained_until=data_to,
            metrics={"ladder_id": str(ladder_id), "trades": 240, "trained": trained},
        )
        data = canonical_bytes(doc)
        sha = hashlib.sha256(data).hexdigest()
        filename = f"{name}-{model.version}-{sha[:8]}.json"
        (models_dir / filename).write_bytes(data)
        x = [55.0, 0.012]
        art = ModelArtefact(
            recorded_at=at,
            model_version_id=model.id,
            name=name,
            version=model.version,
            use="trade_filter",
            rung=rung,  # type: ignore[arg-type]
            strategy_key=key,
            spec_hash=spec,
            features=list(doc.features),
            artefact_name=filename,
            artefact_sha256=sha,
            data_from=data_to - (fold_count + 3) * WIDTH,
            data_to=data_to,
            embargo_hours=embargo,
            hyperparameters={},
            engine_version="test",
            sample=[{"inputs": x, "prediction": predict(doc, x)}],
        )
        versions[rung], artefacts[rung] = model, art
    adoption = ModelAdoption(
        recorded_at=at,
        ladder_id=ladder_id,
        strategy_key=key,
        spec_hash=spec,
        use="trade_filter",
        data_from=data_to - (fold_count + 3) * WIDTH,
        data_to=data_to,
        embargo_hours=embargo,
        folds=rows,
        trades_sha256=folds_digest(rows),
        model_version_ids={rung: str(m.id) for rung, m in versions.items()},
    )
    ledger.record_all([*versions.values(), *artefacts.values(), adoption])
    return Ladder(adoption, versions, artefacts)
