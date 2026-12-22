"""The model ladder: labelled trades, walk-forward training and its recording (Phase 12,
Task 7)."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from research import screenkit as sk
from trading_system.domain.models import ModelAdoption, ModelArtefact, ModelTransition, folds_digest
from trading_system.domain.versions import ModelVersion
from trading_system.evidence.holdout import anchor_end
from trading_system.governance.adoption import ladder_decision
from trading_system.governance.rules import ModelRule, load_rules
from trading_system.models.artefact import load_artefact
from trading_system.models.inputs import MODEL_FEATURES
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.research.ml.config import load_model_training_config
from trading_system.research.ml.dataset import LabelledTrade, labelled_trades
from trading_system.research.ml.ladder import LadderRefused, train_ladder
from trading_system.research.screener.trials import in_sample_end

ROOT = Path(__file__).resolve().parents[3]
CFG = load_model_training_config(ROOT / "config" / "research" / "models.yaml")
_RULES = load_rules(ROOT / "config" / "intelligence" / "governance.yaml").models
assert _RULES is not None
RULE: ModelRule = _RULES
NOW = datetime(2026, 3, 2, 12, tzinfo=UTC)  # anchor: holdout window starts 2025-03-03
LIMIT = datetime(2025, 3, 3, tzinfo=UTC)
START = datetime(2024, 1, 1, tzinfo=UTC)
KEY = "trend-pullback"
SPEC = "d" * 64
EVER = datetime(1970, 1, 1, tzinfo=UTC)


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    book = Ledger(engine)
    anchor_end(book, NOW)
    yield book
    engine.dispose()


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    path = tmp_path / "models"
    path.mkdir()
    return path


@pytest.fixture
def needs_lgb() -> None:
    pytest.importorskip("lightgbm")


def _trades(n: int = 800, end: datetime = LIMIT, none_every: int = 0) -> list[LabelledTrade]:
    """Evenly spread trades; feature 0 carries the edge."""
    rng = np.random.default_rng(7)
    step = (end - START - timedelta(hours=10)) / n
    out = []
    for k in range(n):
        x = rng.normal(size=len(MODEL_FEATURES))
        r = (1.5 if x[0] > 0 else -1.0) + float(rng.normal()) * 0.3
        at = START + step * k
        inputs = None if none_every and k % none_every == 0 else tuple(float(v) for v in x)
        out.append(LabelledTrade("ETH/USDT", at, at + timedelta(hours=5), float(r), inputs))
    return out


def _train(ledger: Ledger, trades: Sequence[LabelledTrade], models_dir: Path, **kw: Any) -> Any:
    args: dict[str, Any] = {
        "key": KEY,
        "version": "1.0.0",
        "spec": SPEC,
        "start": START,
        "end": LIMIT,
        "rule": RULE,
        "cfg": CFG,
        "models_dir": models_dir,
        "now": NOW,
    } | kw
    return train_ladder(ledger, trades, **args)


class _Spy(Sequence[LabelledTrade]):
    """Trades that must never be read."""

    def __getitem__(self, index: Any) -> Any:
        raise AssertionError("trades were read")

    def __len__(self) -> int:
        raise AssertionError("trades were read")

    def __iter__(self) -> Any:
        raise AssertionError("trades were read")


def _nothing_recorded(ledger: Ledger, models_dir: Path) -> None:
    for model in (ModelAdoption, ModelArtefact, ModelVersion, ModelTransition):
        assert ledger.recorded_since(model, EVER) == []
    assert list(models_dir.iterdir()) == []


def test_ladder_refuses_range_into_holdout(ledger: Ledger, models_dir: Path) -> None:
    with pytest.raises(LadderRefused, match="holdout"):
        _train(ledger, _Spy(), models_dir, end=LIMIT + timedelta(hours=1))
    with pytest.raises(LadderRefused):
        _train(ledger, _Spy(), models_dir, start=LIMIT, end=LIMIT)
    _nothing_recorded(ledger, models_dir)


def test_ladder_refuses_end_before_in_sample_end(ledger: Ledger, models_dir: Path) -> None:
    """One window is the current in-sample end: moving the end back would mine the folds."""
    with pytest.raises(LadderRefused, match="in-sample end"):
        _train(ledger, _Spy(), models_dir, end=LIMIT - timedelta(days=7))
    _nothing_recorded(ledger, models_dir)


def test_ladder_without_holdout_anchor_refused(tmp_path: Path, models_dir: Path) -> None:
    url = f"sqlite:///{tmp_path / 'bare.db'}"
    run_migrations(url)
    engine = make_engine(url)
    try:
        with pytest.raises(LadderRefused, match="anchor"):
            _train(Ledger(engine), _Spy(), models_dir)
    finally:
        engine.dispose()


def test_second_ladder_in_window_refused(ledger: Ledger, models_dir: Path, needs_lgb: None) -> None:
    _train(ledger, _trades(), models_dir)
    files = sorted(models_dir.iterdir())
    with pytest.raises(LadderRefused, match="already"):
        _train(ledger, _Spy(), models_dir)
    assert sorted(models_dir.iterdir()) == files
    assert len(ledger.recorded_since(ModelAdoption, EVER)) == 1
    # a later window is another trial: allowed, and the next version of each model
    later = NOW + timedelta(days=100)
    end = in_sample_end(ledger, later)
    assert end > LIMIT
    result = _train(ledger, _trades(end=end), models_dir, end=end, now=later)
    ids = result.adoption.model_version_ids.values()
    versions = [ledger.get(ModelVersion, uuid.UUID(v)) for v in ids]
    assert [v.version for v in versions if v is not None] == ["2.0.0", "2.0.0"]


def test_ladder_records_adoption_and_artefacts(
    ledger: Ledger, models_dir: Path, needs_lgb: None
) -> None:
    trades = _trades()
    result = _train(ledger, trades, models_dir)
    adoption = ledger.latest(ModelAdoption, spec_hash=SPEC)
    assert adoption is not None and adoption == result.adoption
    assert adoption.trades_sha256 == folds_digest(adoption.folds)
    assert (adoption.data_from, adoption.data_to) == (START, LIMIT)
    assert adoption.embargo_hours == RULE.embargo_hours and adoption.use == "trade_filter"
    assert len(adoption.folds) == RULE.folds
    tested = [t for fold in adoption.folds for t in fold["trades"]]
    assert tested and all(set(t["kept"]) == {"linear", "gbt"} for t in tested)
    assert all(type(t["r"]) is float for t in tested)
    assert any(not t["kept"]["linear"] for t in tested)  # the models did filter
    assert set(adoption.model_version_ids) == {"linear", "gbt"}
    ladder_decision(adoption.folds, RULE)  # governance can read the folds

    assert set(result.artefacts) == {"linear", "gbt"}
    for rung, version_id in adoption.model_version_ids.items():
        version = ledger.get(ModelVersion, uuid.UUID(version_id))
        assert version is not None
        assert (version.name, version.version, version.kind) == (
            f"{rung}-filter-{KEY}",
            "1.0.0",
            "ml",
        )
        assert version.trained_until == LIMIT
        assert version.metrics == {
            "ladder_id": str(adoption.ladder_id),
            "trades": len(trades),
            "trained": True,
        }
        rows = ledger.recorded_since(ModelArtefact, EVER, model_version_id=version.id)
        assert len(rows) == 1 and rows[0] == result.artefacts[rung]
        art = rows[0]
        assert art.rung == rung and art.spec_hash == SPEC and art.strategy_key == KEY
        assert art.features == list(MODEL_FEATURES)
        assert len(art.sample) == CFG.sample_rows
        assert art.artefact_name.startswith(f"{rung}-filter-{KEY}-1.0.0-")
        data = (models_dir / art.artefact_name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == art.artefact_sha256
        assert art.artefact_name.endswith(f"-{art.artefact_sha256[:8]}.json")
        doc = load_artefact(models_dir, art)
        assert doc.kind == rung
    assert sorted(p.name for p in models_dir.iterdir()) == sorted(
        a.artefact_name for a in result.artefacts.values()
    )


def test_nan_inputs_always_kept(ledger: Ledger, models_dir: Path, needs_lgb: None) -> None:
    trades = _trades(none_every=3)
    result = _train(ledger, trades, models_dir)
    by_close = {(t.exit_at.isoformat(), t.r): t for t in trades}
    seen = 0
    for fold in result.adoption.folds:
        for row in fold["trades"]:
            if by_close[(row["closed"], row["r"])].inputs is None:
                assert row["kept"] == {"linear": True, "gbt": True}
                seen += 1
    assert seen > 0
    for art in result.artefacts.values():  # samples hold only rows with inputs
        assert all(len(row["inputs"]) == len(MODEL_FEATURES) for row in art.sample)


def test_too_few_training_trades_keep_everything(
    ledger: Ledger, models_dir: Path, needs_lgb: None
) -> None:
    """Fold 1 trains on block 0 only; with fewer than min_train_trades there, it keeps all."""
    trades = _trades(n=400)  # 80 per block: fold 1 has fewer than 100 training trades
    result = _train(ledger, trades, models_dir)
    first = result.adoption.folds[0]["trades"]
    assert first and all(row["kept"] == {"linear": True, "gbt": True} for row in first)


def test_too_few_trades_refused(ledger: Ledger, models_dir: Path) -> None:
    with pytest.raises(LadderRefused, match="trades"):
        _train(ledger, _trades(n=CFG.min_train_trades - 1), models_dir)
    _nothing_recorded(ledger, models_dir)


def test_files_never_overwritten(
    ledger: Ledger, models_dir: Path, tmp_path: Path, needs_lgb: None
) -> None:
    result = _train(ledger, _trades(), models_dir)
    names = [a.artefact_name for a in result.artefacts.values()]
    # a fresh ledger trains the same ladder again: same names in the same directory
    url = f"sqlite:///{tmp_path / 'other.db'}"
    run_migrations(url)
    engine = make_engine(url)
    try:
        other = Ledger(engine)
        anchor_end(other, NOW)
        target = models_dir / names[-1]
        target.write_bytes(b"not mine")
        with pytest.raises(FileExistsError):
            _train(other, _trades(), models_dir)
        assert target.read_bytes() == b"not mine"
        assert sorted(p.name for p in models_dir.iterdir()) == sorted(names)
        assert other.recorded_since(ModelAdoption, EVER) == []
    finally:
        engine.dispose()


def test_failed_write_removes_files(
    ledger: Ledger, models_dir: Path, monkeypatch: pytest.MonkeyPatch, needs_lgb: None
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("database gone")

    monkeypatch.setattr(ledger, "record_all", broken)
    with pytest.raises(RuntimeError):
        _train(ledger, _trades(), models_dir)
    assert list(models_dir.iterdir()) == []


def test_ladder_writes_no_status(ledger: Ledger, models_dir: Path, needs_lgb: None) -> None:
    _train(ledger, _trades(), models_dir)
    assert ledger.recorded_since(ModelTransition, EVER) == []


# --- labelled trades from the screener ----------------------------------------------------


def _feature_base(n: int, nan_row: int) -> Any:
    b = sk.base(sk.flat(n))
    f = b.frame
    for column in ("atr_pct", "vol_rank", "rsi14", "ret_z", "ref_ret_z", "h4_adx14"):
        f[column] = np.arange(n, dtype=float) + 0.5
    f["h4_ema50_slope"] = 0.01
    f["h4_ema50"], f["h4_ema200"] = 102.0, 100.0
    f["vol_median20"] = 500.0
    f.loc[nan_row, "ref_ret_z"] = np.nan
    return b


def test_labelled_trades_take_inputs_at_the_signal() -> None:
    n = 40
    base = _feature_base(n, nan_row=10)
    entries = {2: (98.0, None), 10: (98.0, None), 30: (98.0, None)}
    strategy = sk.strategy(
        entries,
        path="vector",
        exits=[{"block": "time_stop", "args": {"hours": "$max_hours"}}],
        max_hours=3,
    )
    params = sk.params(max_hours=3)
    end = sk.START + sk.H * 34  # the trade from row 30 is still open at the end
    out = labelled_trades({"ETHUSDT": base}, strategy, params, sk.COSTS, sk.START, end, None)
    assert [t.signal_at for t in out] == [sk.START + sk.H * 2, sk.START + sk.H * 10]
    first, second = out
    assert first.pair == "ETH/USDT" and first.exit_at > first.signal_at
    assert first.inputs is not None
    assert first.inputs[:6] == (2.5,) * 6
    assert first.inputs[6:] == pytest.approx((0.01, 0.02, 2.0, 1.0))
    assert all(type(v) is float for v in first.inputs) and type(first.r) is float
    assert second.inputs is None  # ref_ret_z is NaN on its signal row
