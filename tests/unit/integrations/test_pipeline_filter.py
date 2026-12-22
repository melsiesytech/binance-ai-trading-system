"""An ACTIVE model as a read-only veto on the Conductor pipeline (Phase 12, Task 10).

D-95: no ACTIVE model → the rules decide; an ACTIVE model that fails (unreadable or tampered
artefact, a missing input, any error) → no new entry. R2: a veto never turns NO_TRADE into a
trade (no runner-up promotion). R3: one ``model.filter`` event per strategy, pair and candle.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.engine import Engine

from trading_system.config.risk import load_risk_config
from trading_system.domain.decisions import RiskDecision, TradeProposal
from trading_system.domain.enums import ModelStatus, RiskOutcome, StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.models import ModelArtefact, ModelTransition
from trading_system.domain.versions import ModelVersion
from trading_system.evidence.trials import spec_hash
from trading_system.governance.states import RuleStamp, apply_transition
from trading_system.integrations.freqtrade import pipeline as pl
from trading_system.intelligence.fundamentals import FundamentalsView, load_policy
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.selection import Evidence
from trading_system.models.artefact import ArtefactDoc, canonical_bytes, predict
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.portfolio.snapshot import ClosedTrade, MarkedPosition
from trading_system.risk.service import RiskGate
from trading_system.strategies.promotion import PROMOTED
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = load_registry(ROOT / "config" / "strategies")
REGIME = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml")
RISK = load_risk_config(ROOT / "config" / "risk" / "provisional.yaml")
POLICY = load_policy(ROOT / "config" / "fundamentals" / "policy.yaml")
PAIRS = ("BTC/USDT", "ETH/USDT")
KEY = "trend-pullback"
ITEM = REGISTRY[KEY]
SPEC = spec_hash(
    KEY, ITEM.definition.version, ITEM.config_version.config_hash, ITEM.definition.code_hash
)
T0 = datetime(2024, 1, 1, tzinfo=UTC)
S = ModelStatus


def _uptrend(start: float, n: int = 1400, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    close = start * np.exp(0.0008 * t + 0.02 * np.sin(2 * np.pi * t / 48) + rng.normal(0, 5e-4, n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
            "open": open_,
            "high": np.maximum(open_, close) * 1.002,
            "low": np.minimum(open_, close) * 0.998,
            "close": close,
            "volume": rng.uniform(400, 600, n),
        }
    )


BTC = pl.analyse(_uptrend(60000.0), REGISTRY, REGIME, research=True, evidence=Evidence())
_PICKED = BTC[(BTC[pl.COL_SELECTED] == KEY) & (BTC["regime_label"] == "TREND_UP")]
assert not _PICKED.empty, "synthetic data produced no trend-pullback selection"
CANDLE: datetime = _PICKED.iloc[0]["date"].to_pydatetime()
NOW = CANDLE + timedelta(hours=1, seconds=5)


def market(pair: str) -> dict[str, Any]:
    return {
        "symbol": pair,
        "base": pair.split("/")[0],
        "quote": "USDT",
        "precision": {"amount": 0.00001, "price": 0.01},
        "limits": {"cost": {"min": 5.0}},
    }


class Wallet:
    def cash(self) -> Decimal:
        return Decimal("100")

    def open_positions(self, now: datetime) -> list[MarkedPosition]:
        return []

    def closed_trades(self) -> list[ClosedTrade]:
        return []

    def fees_paid(self) -> Decimal:
        return Decimal(0)

    def open_trade_ids(self) -> set[int]:
        return set()


def _engine(path: Path) -> Engine:
    url = f"sqlite:///{path}"
    run_migrations(url)
    return make_engine(url)


def _new_ledger(path: Path) -> Ledger:
    return Ledger(_engine(path))


def _paper(ledger: Ledger) -> None:
    """The owner promoted trend-pullback to PAPER with positive TREND_UP evidence cells."""
    cv = ledger.record(ITEM.config_version.model_copy(update={"recorded_at": T0}))
    row = ledger.record(
        ITEM.definition.model_copy(update={"recorded_at": T0, "config_version_id": cv.id})
    )
    stamp = RuleStamp(rules_sha256=None, rules_signed=False, gate_thresholds_sha256=None)
    cells = [
        {"trend": "TREND_UP", "volatility": v, "mean_r": 2.0, "trades": 100, "lower_bound_r": 2.0}
        for v in ("LOW_VOLATILITY", "HIGH_VOLATILITY")
    ]
    for step, status in enumerate(
        (StrategyStatus.SCREENED, StrategyStatus.CONFIRMED, StrategyStatus.PAPER), start=1
    ):
        promoted = status is StrategyStatus.PAPER
        row, _ = apply_transition(
            ledger,
            row,
            status,
            trigger="owner",
            rule="owner.promote",
            reason="filter test",
            evidence={},
            stamp=stamp,
            event_kind=PROMOTED if promoted else "strategy.advanced",
            event_payload={"cells": cells} if promoted else None,
            now=T0 + timedelta(seconds=step),
        )


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    engine = _engine(tmp_path / "ledger.db")
    led = Ledger(engine)
    _paper(led)
    yield led
    engine.dispose()


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    path = tmp_path / "models"
    path.mkdir()
    return path


def activate(
    ledger: Ledger,
    models_dir: Path,
    *,
    intercept: float,
    coef: float = 0.0,
    spec: str = SPEC,
    version: str = "1.0.0",
) -> tuple[ModelVersion, ModelArtefact, Path]:
    """An ACTIVE linear trade filter on ``rsi14``: ``intercept + coef * (rsi14 - 50)``."""
    doc = ArtefactDoc.model_validate(
        {
            "format": "ts-model/1",
            "kind": "linear",
            "use": "trade_filter",
            "features": ["rsi14"],
            "linear": {"intercept": intercept, "coef": [coef], "mean": [50.0], "scale": [1.0]},
        }
    )
    data = canonical_bytes(doc)
    sha = hashlib.sha256(data).hexdigest()
    model = ModelVersion(
        recorded_at=T0,
        name=f"linear-filter-{KEY}",
        version=version,
        kind="ml",
        code_hash="c" * 64,
        trained_until=T0,
        metrics={},
    )
    name = f"{model.name}-{model.version}-{sha[:8]}.json"
    path = models_dir / name
    path.write_bytes(data)
    art = ModelArtefact(
        recorded_at=T0,
        model_version_id=model.id,
        name=model.name,
        version=model.version,
        use="trade_filter",
        rung="linear",
        strategy_key=KEY,
        spec_hash=spec,
        features=["rsi14"],
        artefact_name=name,
        artefact_sha256=sha,
        data_from=T0 - timedelta(days=100),
        data_to=T0,
        embargo_hours=168,
        hyperparameters={},
        engine_version="test",
        sample=[{"inputs": [55.0], "prediction": predict(doc, [55.0])}],
    )
    ledger.record_all([model, art])
    path_ = (S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)
    for step, (frm, to) in enumerate(zip(path_, path_[1:], strict=False), start=1):
        ledger.record(
            ModelTransition(
                recorded_at=T0 + timedelta(minutes=step),
                model_version_id=model.id,
                strategy_key=KEY,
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
    return model, art, path


def source(
    ledger: Ledger,
    models_dir: Path | None,
    frames: dict[str, pd.DataFrame] | None = None,
    *,
    research: bool = False,
) -> pl.PipelineProposalSource:
    gate = RiskGate(ledger, RISK, PAIRS, trading_mode="paper", research=research)
    view = FundamentalsView(lambda: [], POLICY, research=research)
    if not research:
        view = _Clear(lambda: [], POLICY, research=False)
    f = {"BTC/USDT": BTC} if frames is None else frames
    return pl.PipelineProposalSource(
        ledger,
        gate,
        REGISTRY,
        f.get,
        Wallet(),
        pl.SyntheticBook(market, half_spread=0.0002, est_slippage=0.0005),
        PAIRS,
        timeframe="1h",
        fundamentals=view,
        models_dir=models_dir,
    )


class _Clear(FundamentalsView):
    """No reviewed fundamentals files in a test: nothing blocks."""

    def assess(self, pair: str, at: datetime) -> Any:
        from trading_system.intelligence.fundamentals import assess

        return assess(pair, at, [], POLICY, research=True)


def events(ledger: Ledger) -> list[SystemEvent]:
    return ledger.recorded_since(SystemEvent, T0 - timedelta(days=1), kind=pl.FILTER_EVENT)


def _with(frame: pd.DataFrame, **values: Any) -> pd.DataFrame:
    out = frame.copy()
    i = out.index[out["date"] == pd.Timestamp(CANDLE)][0]
    for column, value in values.items():
        out.loc[i, column] = value
    return out


def _approved(d: RiskDecision | None) -> RiskDecision:
    assert d is not None and d.outcome is RiskOutcome.APPROVED, d and [
        c for c in d.checks if not c.passed
    ]
    return d


# --- no model, research mode ---------------------------------------------------------


def test_no_active_model_keeps(ledger: Ledger, models_dir: Path) -> None:
    d = _approved(source(ledger, models_dir).decision_for("BTC/USDT", CANDLE, NOW))
    assert ledger.lineage(d.id).proposal.pair == "BTC/USDT"
    assert events(ledger) == []  # no ACTIVE model: the rules decide, nothing to record


def test_no_models_dir_ignores_an_active_model(ledger: Ledger, models_dir: Path) -> None:
    activate(ledger, models_dir, intercept=-1.0)
    _approved(source(ledger, None).decision_for("BTC/USDT", CANDLE, NOW))
    assert events(ledger) == []


def test_research_mode_ignores_models(tmp_path: Path, models_dir: Path) -> None:
    led = _new_ledger(tmp_path / "research.db")
    activate(led, models_dir, intercept=-1.0)
    src = source(led, models_dir, research=True)
    d = src.decision_for("BTC/USDT", CANDLE, NOW)
    assert d is not None and d.outcome is RiskOutcome.APPROVED
    assert events(led) == []


# --- veto and keep -------------------------------------------------------------------


def test_negative_prediction_vetoes(ledger: Ledger, models_dir: Path) -> None:
    activate(ledger, models_dir, intercept=-0.25)
    assert source(ledger, models_dir).decision_for("BTC/USDT", CANDLE, NOW) is None
    assert ledger.latest(TradeProposal, pair="BTC/USDT") is None
    [event] = events(ledger)
    assert event.payload["kept"] is False
    assert event.payload["prediction"] == -0.25
    assert event.payload["fallback"] is None


def test_zero_prediction_vetoes(ledger: Ledger, models_dir: Path) -> None:
    activate(ledger, models_dir, intercept=0.0)
    assert source(ledger, models_dir).decision_for("BTC/USDT", CANDLE, NOW) is None


def _proposal_fields(ledger: Ledger, d: RiskDecision) -> dict[str, Any]:
    proposal = ledger.lineage(d.id).proposal
    return {
        name: getattr(proposal, name)
        for name in (
            "pair",
            "timeframe",
            "candle_open_time",
            "entry_price",
            "stop_price",
            "proposed_notional",
            "idempotency_key",
        )
    }


def _decision_fields(d: RiskDecision) -> dict[str, Any]:
    return {
        "outcome": d.outcome,
        "approved_notional": d.approved_notional,
        "checks": [(c.code, c.passed) for c in d.checks],
    }


def test_positive_prediction_never_adds_or_sizes(tmp_path: Path, models_dir: Path) -> None:
    plain = _new_ledger(tmp_path / "plain.db")
    _paper(plain)
    filtered = _new_ledger(tmp_path / "filtered.db")
    _paper(filtered)
    activate(filtered, models_dir, intercept=5.0)
    without = _approved(source(plain, None).decision_for("BTC/USDT", CANDLE, NOW))
    kept = _approved(source(filtered, models_dir).decision_for("BTC/USDT", CANDLE, NOW))
    assert _decision_fields(kept) == _decision_fields(without)
    assert _proposal_fields(filtered, kept) == _proposal_fields(plain, without)
    a, b = plain.lineage(without.id), filtered.lineage(kept.id)
    assert a.opportunity.expected_edge_bps == b.opportunity.expected_edge_bps
    assert a.opportunity.reasons == b.opportunity.reasons  # same score, never changed
    [event] = events(filtered)
    assert event.payload["kept"] is True and event.payload["prediction"] == 5.0
    # a candle the rules do not select stays without a decision, whatever the model says
    quiet = BTC[BTC[pl.COL_SELECTED] == ""].iloc[-1]["date"].to_pydatetime()
    src = source(filtered, models_dir)
    assert src.decision_for("BTC/USDT", quiet, quiet + timedelta(hours=1)) is None


# --- R2: a veto never promotes a runner-up, never breaks a tie -----------------------


def _two_pairs(btc: dict[str, Any], eth: dict[str, Any]) -> dict[str, pd.DataFrame]:
    return {"BTC/USDT": _with(BTC, **btc), "ETH/USDT": _with(BTC, **eth)}


def test_vetoed_winner_gives_no_trade(ledger: Ledger, models_dir: Path, tmp_path: Path) -> None:
    # BTC wins on confidence; the model (rsi14 - 50) vetoes BTC (30) and would keep ETH (70)
    frames = _two_pairs(
        {"regime_confidence": 0.9, "rsi14": 30.0}, {"regime_confidence": 0.7, "rsi14": 70.0}
    )
    unfiltered = source(_fresh(tmp_path), None, frames)
    assert unfiltered.decision_for("BTC/USDT", CANDLE, NOW) is not None
    assert unfiltered.decision_for("ETH/USDT", CANDLE, NOW) is None  # the runner-up
    activate(ledger, models_dir, intercept=0.0, coef=1.0)
    src = source(ledger, models_dir, frames)
    assert src.decision_for("BTC/USDT", CANDLE, NOW) is None
    assert src.decision_for("ETH/USDT", CANDLE, NOW) is None  # no runner-up promotion
    assert ledger.latest(TradeProposal) is None
    [event] = events(ledger)  # only the winner is filtered
    assert event.payload["pair"] == "BTC/USDT" and event.payload["kept"] is False


def test_tie_stays_no_trade_when_one_side_is_vetoed(
    ledger: Ledger, models_dir: Path, tmp_path: Path
) -> None:
    frames = _two_pairs({"rsi14": 30.0}, {"rsi14": 70.0})  # equal scores: a tie
    unfiltered = source(_fresh(tmp_path), None, frames)
    assert unfiltered.decision_for("BTC/USDT", CANDLE, NOW) is None
    assert unfiltered.decision_for("ETH/USDT", CANDLE, NOW) is None
    activate(ledger, models_dir, intercept=0.0, coef=1.0)
    src = source(ledger, models_dir, frames)
    assert src.decision_for("BTC/USDT", CANDLE, NOW) is None
    assert src.decision_for("ETH/USDT", CANDLE, NOW) is None  # the veto broke no tie
    assert ledger.latest(TradeProposal) is None


def _fresh(folder: Path) -> Ledger:
    """A second PAPER ledger, without any model."""
    led = _new_ledger(folder / "fresh.db")
    _paper(led)
    return led


# --- D-95: a failing ACTIVE model blocks the entry -----------------------------------


@pytest.mark.parametrize("damage", ["tamper", "delete"])
def test_tampered_artefact_blocks_entry(ledger: Ledger, models_dir: Path, damage: str) -> None:
    _, art, path = activate(ledger, models_dir, intercept=5.0)
    src = source(ledger, models_dir)
    if damage == "tamper":
        path.write_bytes(path.read_bytes().replace(b"5.0", b"6.0"))
    else:
        path.unlink()
    assert src.decision_for("BTC/USDT", CANDLE, NOW) is None
    assert ledger.latest(TradeProposal) is None
    [event] = events(ledger)
    assert event.payload["kept"] is False and event.payload["prediction"] is None
    assert event.payload["artefact_sha256"] == art.artefact_sha256
    assert event.payload["fallback"]
    if damage == "tamper":
        assert "sha256" in event.payload["fallback"]


def test_tampered_after_a_keep_blocks_entry(ledger: Ledger, models_dir: Path) -> None:
    """The hash is checked on every call: no cached model survives a replaced file."""
    _, _, path = activate(ledger, models_dir, intercept=5.0)
    src = source(ledger, models_dir)
    assert src._top(CANDLE, NOW) is not None
    path.write_bytes(path.read_bytes().replace(b"5.0", b"6.0"))
    assert src._top(CANDLE, NOW) is None
    assert len(events(ledger)) == 1  # R3: still one event for the candle


@pytest.mark.parametrize("value", [math.nan, math.inf, None])
def test_nan_input_blocks_entry(ledger: Ledger, models_dir: Path, value: Any) -> None:
    activate(ledger, models_dir, intercept=5.0)
    frames = {"BTC/USDT": _with(BTC, rsi14=value)}
    assert source(ledger, models_dir, frames).decision_for("BTC/USDT", CANDLE, NOW) is None
    [event] = events(ledger)
    assert event.payload["kept"] is False and event.payload["prediction"] is None
    assert "input" in event.payload["fallback"]


def test_any_model_error_blocks_entry(
    ledger: Ledger, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    activate(ledger, models_dir, intercept=5.0)

    def boom(*args: Any, **kwargs: Any) -> float:
        raise RuntimeError("numeric trouble")

    monkeypatch.setattr(pl, "predict", boom)
    assert source(ledger, models_dir).decision_for("BTC/USDT", CANDLE, NOW) is None
    [event] = events(ledger)
    assert event.payload["fallback"] == "RuntimeError: numeric trouble"


def test_ambiguous_registry_blocks_entry(ledger: Ledger, models_dir: Path) -> None:
    """Two ACTIVE filters for one identity: ``active_filter`` raises; that is not "no model"."""
    activate(ledger, models_dir, intercept=5.0)
    activate(ledger, models_dir, intercept=4.0, version="2.0.0")
    assert source(ledger, models_dir).decision_for("BTC/USDT", CANDLE, NOW) is None
    [event] = events(ledger)
    assert event.payload["kept"] is False and event.payload["model"] is None
    assert "more than one active filter" in event.payload["fallback"]


def test_model_of_another_identity_is_not_applied(ledger: Ledger, models_dir: Path) -> None:
    activate(ledger, models_dir, intercept=-1.0, spec="b" * 64)
    _approved(source(ledger, models_dir).decision_for("BTC/USDT", CANDLE, NOW))
    assert events(ledger) == []


# --- the event ----------------------------------------------------------------------


def test_filter_event_recorded(ledger: Ledger, models_dir: Path) -> None:
    model, art, _ = activate(ledger, models_dir, intercept=0.75)
    _approved(source(ledger, models_dir).decision_for("BTC/USDT", CANDLE, NOW))
    [event] = events(ledger)
    assert event.recorded_at == NOW
    assert event.payload == {
        "pair": "BTC/USDT",
        "candle_open": CANDLE.isoformat(),
        "strategy": KEY,
        "spec_hash": SPEC,
        "model": model.name,
        "version": model.version,
        "artefact_sha256": art.artefact_sha256,
        "prediction": 0.75,
        "kept": True,
        "fallback": None,
    }


def test_filter_event_recorded_once_per_candle(ledger: Ledger, models_dir: Path) -> None:
    """Two selected pairs, asked for in either order and again: one event per candle, for
    the winner (ETH here), and none for the loser."""
    activate(ledger, models_dir, intercept=0.75)
    frames = {
        "BTC/USDT": _with(BTC, regime_confidence=0.7),
        "ETH/USDT": _with(BTC, regime_confidence=0.9),
    }
    for pair in ("BTC/USDT", "ETH/USDT"):  # both are selected at this candle
        row = frames[pair].loc[frames[pair]["date"] == pd.Timestamp(CANDLE)].iloc[0]
        assert row[pl.COL_SELECTED] == KEY
    src = source(ledger, models_dir, frames)
    assert src.decision_for("BTC/USDT", CANDLE, NOW) is None  # not the winner
    first = src.decision_for("ETH/USDT", CANDLE, NOW + timedelta(seconds=20))
    again = src.decision_for("ETH/USDT", CANDLE, NOW + timedelta(seconds=30))
    assert src.decision_for("BTC/USDT", CANDLE, NOW + timedelta(seconds=40)) is None
    assert first is not None and again is not None and again.id == first.id
    assert ledger.lineage(_approved(first).id).proposal.pair == "ETH/USDT"
    [event] = events(ledger)
    assert (event.payload["pair"], event.payload["kept"]) == ("ETH/USDT", True)
    # a later candle where the two pairs tie: NO_TRADE before the filter, so no event
    later = _PICKED.iloc[1]["date"].to_pydatetime()
    assert src.decision_for("ETH/USDT", later, later + timedelta(hours=1)) is None
    assert len(events(ledger)) == 1
    # with one pair it is that pair's candle: a second event, for the new candle
    single = source(ledger, models_dir)
    single.decision_for("BTC/USDT", later, later + timedelta(hours=1, seconds=5))
    assert sorted(e.payload["candle_open"] for e in events(ledger)) == [
        CANDLE.isoformat(),
        later.isoformat(),
    ]


def test_recorded_veto_stands_for_the_candle(ledger: Ledger, models_dir: Path) -> None:
    activate(ledger, models_dir, intercept=0.0, coef=1.0)
    src = source(ledger, models_dir, {"BTC/USDT": _with(BTC, rsi14=30.0)})
    assert src.decision_for("BTC/USDT", CANDLE, NOW) is None
    src._frames = {"BTC/USDT": _with(BTC, rsi14=70.0)}.get  # a rewritten frame
    assert src.decision_for("BTC/USDT", CANDLE, NOW) is None
    assert len(events(ledger)) == 1


def test_event_write_failure_blocks_entry(
    ledger: Ledger,
    models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    activate(ledger, models_dir, intercept=5.0)
    src = source(ledger, models_dir)
    record = Ledger.record

    def failing(self: Ledger, item: Any) -> Any:
        if isinstance(item, SystemEvent) and item.kind == pl.FILTER_EVENT:
            raise RuntimeError("database gone")
        return record(self, item)

    monkeypatch.setattr(Ledger, "record", failing)
    with caplog.at_level("WARNING", logger=pl.__name__):
        assert src.decision_for("BTC/USDT", CANDLE, NOW) is None
    assert ledger.latest(TradeProposal) is None
    (warning,) = [r for r in caplog.records if r.name == pl.__name__]
    assert warning.levelname == "WARNING"
    assert "not written; candidate dropped: RuntimeError" in warning.getMessage()
    assert "database gone" not in warning.getMessage()  # the type only
    monkeypatch.setattr(Ledger, "record", record)
    # the next call records the event and may then go on
    _approved(src.decision_for("BTC/USDT", CANDLE, NOW + timedelta(seconds=10)))
    assert len(events(ledger)) == 1


def test_one_filter_event_kind_for_writer_and_reader() -> None:
    """The pipeline writes and the daily report reads the same domain constant."""
    from trading_system.domain import models as dm
    from trading_system.ops import report

    assert dm.FILTER_EVENT == "model.filter"
    assert pl.FILTER_EVENT is dm.FILTER_EVENT and report.FILTER_EVENT is dm.FILTER_EVENT
