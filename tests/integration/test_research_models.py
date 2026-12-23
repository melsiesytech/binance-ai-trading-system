"""``research models train``: the model ladder over the in-sample universe (Phase 12, Task 7)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from research.helpers import put_hourly  # pythonpath = tests/unit (pyproject)
from research.screenkit import save_week

import trading_system.__main__ as cli
from trading_system.domain.enums import StrategyStatus
from trading_system.domain.models import ModelAdoption, ModelArtefact, ModelTransition
from trading_system.evidence.holdout import anchor_end
from trading_system.governance.states import RuleStamp, apply_transition
from trading_system.models.artefact import MODELS_DIR_ENV
from trading_system.models.inputs import MODEL_FEATURES
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.research.data.store import ResearchStore
from trading_system.research.ml import dataset as dataset_module
from trading_system.research.ml.dataset import LabelledTrade
from trading_system.research.screener import data as data_module
from trading_system.research.universe import select as select_module
from trading_system.strategies import registry as registry_module
from trading_system.strategies.registry import load_registry

START = datetime(2025, 1, 6, tzinfo=UTC)
NOW = datetime(2026, 3, 2, 12, tzinfo=UTC)  # holdout window starts 2025-03-03
END = datetime(2025, 3, 3, tzinfo=UTC)  # where the stored candles end (8 weeks)
KEY = "trend-pullback"
EVER = datetime(1970, 1, 1, tzinfo=UTC)
TRAIN = ("train", "--strategy", KEY, "--from", "20250106", "--now", NOW.isoformat())


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Ledger, Path, Path]]:
    pytest.importorskip("lightgbm")
    root = tmp_path / "md"
    store = ResearchStore(root)
    for symbol in ("BTCUSDT", "ETHUSDT"):
        put_hourly(store, symbol, START, END, quote_volume=1e7)
    for week in range(8):
        save_week(store, (START + timedelta(days=7 * week)).date(), ["ETHUSDT"])
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    ledger = Ledger(engine)
    anchor_end(ledger, NOW)
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(select_module, "universe_members", lambda _store: ["ETHUSDT"])
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv(MODELS_DIR_ENV, str(models))
    monkeypatch.chdir(tmp_path)
    yield ledger, root, models
    engine.dispose()


def _run(capsys: Any, root: Path, *argv: str) -> tuple[int, dict[str, Any]]:
    code = cli.main(["research", "models", *argv, "--root", str(root)])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _synthetic(n: int = 300) -> list[LabelledTrade]:
    rng = np.random.default_rng(0)
    step = (END - START - timedelta(hours=10)) / n
    out = []
    for k in range(n):
        x = tuple(float(v) for v in rng.normal(size=len(MODEL_FEATURES)))
        at = START + step * k
        r = (1.0 if x[0] > 0 else -1.0) + float(rng.normal()) * 0.2
        out.append(LabelledTrade("ETH/USDT", at, at + timedelta(hours=4), r, x))
    return out


def test_research_models_cli(
    env: tuple[Ledger, Path, Path], capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, root, models = env
    # the real pipeline on flat candles: no trade, so no ladder, and nothing recorded
    code, out = _run(capsys, root, *TRAIN)
    assert code == 1 and out == {"refused": "0 trades with model inputs; at least 100 needed"}
    assert ledger.recorded_since(ModelAdoption, EVER) == [] and list(models.iterdir()) == []

    seen: dict[str, Any] = {}

    def fake(bases: Any, strategy: Any, params: Any, costs: Any, start: datetime,
             end: datetime, fundamentals: Any) -> list[LabelledTrade]:  # fmt: skip
        seen.update(pairs=sorted(bases), costs=costs, start=start, end=end, key=strategy.key)
        return _synthetic()

    monkeypatch.setattr(dataset_module, "labelled_trades", fake)
    code, out = _run(capsys, root, *TRAIN)
    assert code == 0, out
    adoption = ledger.latest(ModelAdoption, strategy_key=KEY)
    assert adoption is not None
    assert out == {
        "ladder_id": str(adoption.ladder_id),
        "trades": 300,
        "folds": 4,
        "models": {
            "linear": f"linear-filter-{KEY}@1.0.0",
            "gbt": f"gbt-filter-{KEY}@1.0.0",
        },
    }
    assert seen["pairs"] == ["ETHUSDT"] and seen["key"] == KEY  # universe members
    assert (seen["start"], seen["end"]) == (START, END)
    assert (adoption.data_from, adoption.data_to) == (START, END)
    assert seen["costs"].fee_per_side == pytest.approx(0.002)  # the gate's stressed costs
    assert seen["costs"].slippage_per_side == pytest.approx(0.0015)
    names = {a.artefact_name for a in ledger.recorded_since(ModelArtefact, EVER)}
    assert {p.name for p in models.iterdir()} == names and len(names) == 2
    assert ledger.recorded_since(ModelTransition, EVER) == []

    # a second ladder in the same window is refused before any data is read
    read: list[str] = []
    monkeypatch.setattr(data_module, "load_bases", lambda *a, **k: read.append("bases"))
    code, out = _run(capsys, root, *TRAIN)
    assert code == 1 and "already has 1 ladder" in out["refused"] and read == []
    assert len(ledger.recorded_since(ModelAdoption, EVER)) == 1


def test_from_in_the_holdout_reads_nothing(
    env: tuple[Ledger, Path, Path], capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, root, models = env
    read: list[str] = []
    monkeypatch.setattr(data_module, "load_bases", lambda *a, **k: read.append("bases"))
    argv = ("train", "--strategy", KEY, "--from", "20250310", "--now", NOW.isoformat())
    code, out = _run(capsys, root, *argv)
    assert code == 1 and "must be before end" in out["refused"] and read == []
    later = datetime.now(UTC) + timedelta(days=1)
    code, out = _run(capsys, root, "train", "--strategy", KEY, "--now", later.isoformat())
    assert code == 1 and "future" in out["refused"] and read == []
    assert ledger.recorded_since(ModelAdoption, EVER) == [] and list(models.iterdir()) == []


def test_unknown_strategy_is_refused(env: tuple[Ledger, Path, Path], capsys: Any) -> None:
    _, root, _ = env
    code, out = _run(capsys, root, "train", "--strategy", "nope", "--now", NOW.isoformat())
    assert code == 1 and "unknown strategy" in out["refused"]


def test_models_job_uses_the_cli_path(
    env: tuple[Ledger, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The research service's job trains through the same code as the command, over
    ``[history_from, in_sample_end(now))``."""
    ledger, root, models = env
    config_dir = Path(__file__).resolve().parents[2] / "config"
    item = load_registry(config_dir / "strategies", START)[KEY]
    ledger.record(item.config_version)
    row = ledger.record(item.definition)
    for hours, to in enumerate((StrategyStatus.SCREENED, StrategyStatus.CONFIRMED), 1):
        row = apply_transition(
            ledger,
            row,
            to,
            trigger="rules",
            rule="test.rule",
            reason="test",
            evidence={},
            stamp=RuleStamp(None, False, None),
            event_kind="strategy.changed",
            now=START + timedelta(hours=hours),
        )[0]
    seen: dict[str, datetime] = {}

    def fake(bases: Any, strategy: Any, params: Any, costs: Any, start: datetime,
             end: datetime, fundamentals: Any) -> list[LabelledTrade]:  # fmt: skip
        seen.update(start=start, end=end)
        return _synthetic()

    monkeypatch.setattr(dataset_module, "labelled_trades", fake)
    monkeypatch.setattr(data_module, "load_bases", lambda *a, **k: {})
    monkeypatch.setattr(registry_module, "load_registry", lambda _dir: {KEY: item})
    job = cli._models_evidence_job(config_dir, ledger, ResearchStore(root))
    result = job(NOW)
    assert result.ok and not result.alerts, result.summary
    adoption = ledger.latest(ModelAdoption, strategy_key=KEY)
    assert adoption is not None and adoption.data_to == END
    assert seen == {"start": datetime(2023, 1, 2, tzinfo=UTC), "end": END}
    assert len(list(models.iterdir())) == 2
    assert job(NOW).summary == "recorded: nothing"  # once per window
