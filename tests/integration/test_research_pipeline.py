"""The research pipeline without Freqtrade: analysed frames → proposal → RiskGate →
ledger, plus the exit helpers and fill recording (Phase 5 Task 7)."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from trading_system.config.risk import load_risk_config
from trading_system.domain.decisions import TradeProposal
from trading_system.domain.enums import (
    DataQualityStatus,
    OrderSide,
    PositionStatus,
    RegimeLabel,
    RiskOutcome,
)
from trading_system.domain.execution import Order, Position
from trading_system.domain.fundamentals import FundamentalAssessment
from trading_system.domain.intelligence import RegimeClassification
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.integrations.freqtrade import pipeline as pl
from trading_system.intelligence.fundamentals import (
    FundamentalsView,
    Observation,
    SourceFile,
    load_policy,
)
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.selection import Evidence
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.portfolio.snapshot import ClosedTrade, MarkedPosition
from trading_system.risk import controls
from trading_system.risk.service import RiskGate
from trading_system.strategies.base import TradeView
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = load_registry(ROOT / "config" / "strategies")
REGIME = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml")
RISK = load_risk_config(ROOT / "config" / "risk" / "provisional.yaml")
PAIRS = ("BTC/USDT", "ETH/USDT")
POLICY = load_policy(ROOT / "config" / "fundamentals" / "policy.yaml")


def macro_source(*events: datetime) -> list[SourceFile]:
    return [
        SourceFile(
            source="macro-calendar",
            category="macro",
            reviewed_at=datetime(2024, 12, 1, tzinfo=UTC),
            observations=tuple(
                Observation(
                    known_at=t - timedelta(days=30), starts_at=t, detail="US CPI", source="test"
                )
                for t in events
            ),
            sha256="f" * 64,
        )
    ]


def clear_view(research: bool = True) -> FundamentalsView:
    return FundamentalsView(lambda: macro_source(), POLICY, research=research)


def uptrend(start: float, n: int = 1400, seed: int = 1, phase: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    close = start * np.exp(
        0.0008 * t + 0.02 * np.sin(2 * np.pi * t / 48 + phase) + rng.normal(0, 0.0005, n)
    )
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


FRAMES = {
    "BTC/USDT": pl.analyse(uptrend(60000.0), REGISTRY, REGIME, research=True, evidence=Evidence()),
    "ETH/USDT": pl.analyse(
        uptrend(3000.0, seed=2, phase=1.0), REGISTRY, REGIME, research=True, evidence=Evidence()
    ),
}


def market(pair: str) -> dict[str, Any]:
    base = pair.split("/")[0]
    return {
        "symbol": pair,
        "base": base,
        "quote": "USDT",
        "precision": {"amount": 0.00001, "price": 0.01},
        "limits": {"cost": {"min": 5.0}},
    }


class Wallet:
    def __init__(self) -> None:
        self.cash_value = Decimal("100")
        self.positions: list[MarkedPosition] = []
        self.ids: set[int] = set()

    def cash(self) -> Decimal:
        return self.cash_value

    def open_positions(self, now: datetime) -> list[MarkedPosition]:
        return self.positions

    def closed_trades(self) -> list[ClosedTrade]:
        return []

    def fees_paid(self) -> Decimal:
        return Decimal(0)

    def open_trade_ids(self) -> set[int]:
        return self.ids


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


def source(
    ledger: Ledger,
    research: bool = True,
    frames: dict[str, pd.DataFrame] | None = None,
    wallet: Wallet | None = None,
    evidence: Evidence | None = None,
    fundamentals: FundamentalsView | None = None,
) -> pl.PipelineProposalSource:
    gate = RiskGate(ledger, RISK, PAIRS, trading_mode="paper", research=research)
    book = pl.SyntheticBook(market, half_spread=0.0002, est_slippage=0.0005)
    f = FRAMES if frames is None else frames
    return pl.PipelineProposalSource(
        ledger,
        gate,
        REGISTRY,
        f.get,
        wallet or Wallet(),
        book,
        PAIRS,
        timeframe="1h",
        evidence=evidence,
        fundamentals=fundamentals or clear_view(research),
    )


def first_selected(pair: str, key: str | None = None) -> pd.Series:
    df = FRAMES[pair]
    rows = df[df[pl.COL_SELECTED] != ""]
    if key:
        rows = rows[rows[pl.COL_SELECTED] == key]
    assert not rows.empty, f"synthetic {pair} data produced no selection"
    return rows.iloc[0]


def lone(pair: str) -> dict[str, pd.DataFrame]:
    return {pair: FRAMES[pair]}


# --- analysis ------------------------------------------------------------------------


def test_resample_4h_keeps_only_complete_buckets() -> None:
    df = uptrend(100.0, n=10)  # 00:00 .. 09:00 → buckets 00, 04 complete; 08 partial
    h4 = pl.resample_4h(df)
    assert list(h4["date"].dt.hour) == [0, 4]
    first = df.iloc[0:4]
    assert h4.iloc[0]["open"] == first["open"].iloc[0]
    assert h4.iloc[0]["high"] == first["high"].max() and h4.iloc[0]["low"] == first["low"].min()
    assert h4.iloc[0]["close"] == first["close"].iloc[-1]
    assert h4.iloc[0]["volume"] == pytest.approx(first["volume"].sum())


def test_analyse_selects_in_research_only() -> None:
    row = first_selected("BTC/USDT", "trend-pullback")
    assert row["regime_label"] == "TREND_UP"
    assert row[pl.COL_STOP] == row[pl.sig_col("trend-pullback", "stop")]
    assert row[pl.COL_STOP] < row["close"]
    strict = pl.analyse(uptrend(60000.0), REGISTRY, REGIME, research=False, evidence=Evidence())
    assert (strict[pl.COL_SELECTED] == "").all()  # DRAFT strategies never selected


def test_analyse_is_causal() -> None:
    full = uptrend(60000.0)
    a = pl.analyse(full.iloc[:1200], REGISTRY, REGIME, research=True, evidence=Evidence())
    b = pl.analyse(full, REGISTRY, REGIME, research=True, evidence=Evidence()).iloc[:1200]
    cols = [pl.COL_SELECTED, pl.COL_STOP, "regime_label", pl.sig_col("vol-breakout", "entry")]
    pd.testing.assert_frame_equal(a[cols], b[cols])


# --- proposals -----------------------------------------------------------------------


def test_selected_candle_is_approved_with_full_lineage(ledger: Ledger) -> None:
    row = first_selected("BTC/USDT")
    candle = row["date"].to_pydatetime()
    src = source(ledger, frames=lone("BTC/USDT"))
    d = src.decision_for("BTC/USDT", candle, candle + timedelta(hours=1, seconds=5))
    assert d is not None and d.outcome is RiskOutcome.APPROVED, d and [
        c for c in d.checks if not c.passed
    ]
    lin = ledger.lineage(d.id)
    assert lin.strategy.strategy_key == row[pl.COL_SELECTED]
    assert lin.regime.label.value == row["regime_label"]
    assert lin.proposal.stop_price <= Decimal(str(row[pl.COL_STOP]))
    assert lin.proposal.stop_price == pytest.approx(
        Decimal(str(row[pl.COL_STOP])), abs=Decimal("0.01")
    )
    assert lin.proposal.entry_price % Decimal("0.01") == 0
    assert lin.observation.candle_open_time == candle
    assert lin.model_version.name == "regime-rules"
    assert d.inputs["research"] == "true"
    again = src.decision_for("BTC/USDT", candle, candle + timedelta(hours=1, seconds=9))
    assert again is not None and again.id == d.id  # retry: the stored decision
    assert ledger.latest(PortfolioSnapshot) is not None


def test_new_process_reuses_the_stored_proposal(ledger: Ledger) -> None:
    candle = first_selected("BTC/USDT")["date"].to_pydatetime()
    now = candle + timedelta(hours=1)
    d1 = source(ledger, frames=lone("BTC/USDT")).decision_for("BTC/USDT", candle, now)
    d2 = source(ledger, frames=lone("BTC/USDT")).decision_for("BTC/USDT", candle, now)
    assert d1 is not None and d2 is not None and d1.id == d2.id


def test_strategy_rows_are_reused_and_owner_status_kept(ledger: Ledger) -> None:
    candle = first_selected("BTC/USDT")["date"].to_pydatetime()
    src = source(ledger, frames=lone("BTC/USDT"))
    src.decision_for("BTC/USDT", candle, candle + timedelta(hours=1))
    from trading_system.domain.intelligence import StrategyDefinition

    first = ledger.latest(StrategyDefinition, strategy_key="vol-breakout")
    source(ledger).sync_strategies(candle + timedelta(hours=2))
    assert ledger.latest(StrategyDefinition, strategy_key="vol-breakout") == first


def test_no_selection_or_missing_frame_gives_none(ledger: Ledger) -> None:
    df = FRAMES["BTC/USDT"]
    quiet = df[df[pl.COL_SELECTED] == ""].iloc[-1]["date"].to_pydatetime()
    src = source(ledger)
    assert src.decision_for("BTC/USDT", quiet, quiet + timedelta(hours=1)) is None
    assert src.decision_for("SOL/USDT", quiet, quiet + timedelta(hours=1)) is None
    far = df["date"].iloc[-1].to_pydatetime() + timedelta(days=3)
    assert src.decision_for("BTC/USDT", far, far + timedelta(hours=1)) is None


def test_only_the_top_ranked_pair_is_proposed(ledger: Ledger) -> None:
    row = first_selected("BTC/USDT")
    candle = row["date"].to_pydatetime()
    btc = FRAMES["BTC/USDT"].copy()
    eth = FRAMES["ETH/USDT"].copy()
    b = btc.index[btc["date"] == row["date"]][0]
    btc.loc[b, "regime_confidence"] = 0.7
    i = eth.index[eth["date"] == row["date"]][0]
    eth.loc[i, [pl.COL_SELECTED, pl.COL_STOP, "regime_label", "regime_confidence"]] = [
        row[pl.COL_SELECTED],
        eth.loc[i, "close"] * 0.98,
        row["regime_label"],
        0.9,
    ]
    src = source(ledger, frames={"BTC/USDT": btc, "ETH/USDT": eth})
    now = candle + timedelta(hours=1)
    assert src.decision_for("BTC/USDT", candle, now) is None  # outranked by ETH
    assert src.decision_for("ETH/USDT", candle, now) is not None
    assert ledger.latest(TradeProposal, pair="BTC/USDT") is None


def test_emergency_stop_rejects(ledger: Ledger) -> None:
    candle = first_selected("BTC/USDT")["date"].to_pydatetime()
    controls.set_emergency_stop(ledger, True, "test", candle)
    d = source(ledger, frames=lone("BTC/USDT")).decision_for(
        "BTC/USDT", candle, candle + timedelta(hours=1)
    )
    assert d is not None and d.outcome is not RiskOutcome.APPROVED
    assert any(c.code == "EMERGENCY_STOP" and not c.passed for c in d.checks)


def test_strict_mode_never_approves_a_draft(ledger: Ledger) -> None:
    row = first_selected("BTC/USDT")
    candle = row["date"].to_pydatetime()
    now = candle + timedelta(hours=1)
    # without evidence the ranking already says NO_TRADE
    assert (
        source(ledger, research=False, frames=lone("BTC/USDT")).decision_for(
            "BTC/USDT", candle, now
        )
        is None
    )
    # with strong evidence it reaches the gate, which refuses the DRAFT strategy
    ev = Evidence.model_validate(
        {
            "entries": [
                {
                    "strategy_key": row[pl.COL_SELECTED],
                    "regime": row["regime_label"],
                    "expectancy_r": 2.0,
                    "trades": 300,
                }
            ]
        }
    )
    # dry-run ignores evidence files; force evidence in to prove the gate still refuses
    strict = source(ledger, research=False, frames=lone("BTC/USDT"), evidence=ev)
    strict.current_evidence = lambda now: ev  # type: ignore[method-assign]
    d = strict.decision_for("BTC/USDT", candle, now)
    assert d is not None and d.outcome is RiskOutcome.REJECTED
    assert any(c.code == "STRATEGY_ELIGIBLE" and not c.passed for c in d.checks)


def test_gap_in_data_rejects(ledger: Ledger) -> None:
    row = first_selected("BTC/USDT")
    df = FRAMES["BTC/USDT"]
    holed = df.drop(index=df.index[df["date"] == row["date"] - timedelta(hours=5)])
    d = source(ledger, frames={"BTC/USDT": holed}).decision_for(
        "BTC/USDT", row["date"].to_pydatetime(), row["date"].to_pydatetime() + timedelta(hours=1)
    )
    assert d is not None and d.outcome is not RiskOutcome.APPROVED
    assert any(c.code == "DATA_STATUS" and not c.passed for c in d.checks)


def test_ledger_and_freqtrade_disagree_rejects(ledger: Ledger) -> None:
    candle = first_selected("BTC/USDT")["date"].to_pydatetime()
    w = Wallet()
    w.ids = {7}  # Freqtrade has a trade the ledger does not know
    d = source(ledger, frames=lone("BTC/USDT"), wallet=w).decision_for(
        "BTC/USDT", candle, candle + timedelta(hours=1)
    )
    assert d is not None and d.outcome is RiskOutcome.REJECTED
    assert any(c.code == "STATE_CONSISTENT" and not c.passed for c in d.checks)


def test_broken_frame_provider_gives_none(ledger: Ledger) -> None:
    def boom(pair: str) -> pd.DataFrame:
        raise RuntimeError("dp gone")

    gate = RiskGate(ledger, RISK, PAIRS, trading_mode="paper", research=True)
    src = pl.PipelineProposalSource(
        ledger,
        gate,
        REGISTRY,
        boom,
        Wallet(),
        pl.SyntheticBook(market, 0.0002, 0.0005),
        PAIRS,
        fundamentals=clear_view(),
    )
    t = datetime(2025, 2, 1, tzinfo=UTC)
    with pytest.raises(RuntimeError):
        src.decision_for("BTC/USDT", t, t + timedelta(hours=1))  # the bridge fails closed


# --- fills, exits, books ---------------------------------------------------------------


def test_fills_are_recorded_and_count_as_open(ledger: Ledger) -> None:
    row = first_selected("BTC/USDT")
    candle = row["date"].to_pydatetime()
    src = source(ledger, frames=lone("BTC/USDT"))
    d = src.decision_for("BTC/USDT", candle, candle + timedelta(hours=1))
    assert d is not None and d.outcome is RiskOutcome.APPROVED
    t1 = candle + timedelta(hours=1)
    src.record_entry(
        trade_id=1,
        order_id="o1",
        pair="BTC/USDT",
        tag=row[pl.COL_SELECTED],
        signal_candle=candle,
        price=float(row["close"]),
        amount=0.0002,
        fee=0.012,
        stop=float(row[pl.COL_STOP]),
        at=t1,
    )
    pos = ledger.latest(Position, freqtrade_trade_id=1)
    assert pos is not None and pos.status is PositionStatus.OPEN
    order = ledger.get(Order, pos.entry_order_id)
    assert order is not None and order.proposal_id == d.proposal_id
    assert order.side is OrderSide.BUY
    src.record_exit(
        trade_id=1,
        order_id="o2",
        pair="BTC/USDT",
        price=float(row["close"]) * 0.99,
        amount=0.0002,
        fee=0.012,
        realised_pnl=-0.15,
        at=t1 + timedelta(hours=3),
    )
    closed = ledger.latest(Position, freqtrade_trade_id=1)
    assert closed is not None and closed.status is PositionStatus.CLOSED
    assert closed.realised_pnl == Decimal("-0.15")


def test_entry_without_proposal_is_refused(ledger: Ledger) -> None:
    src = source(ledger)
    t = datetime(2025, 2, 1, tzinfo=UTC)
    with pytest.raises(LookupError):
        src.record_entry(
            trade_id=1,
            order_id="o1",
            pair="BTC/USDT",
            tag="trend-pullback",
            signal_candle=t,
            price=100.0,
            amount=1.0,
            fee=0.0,
            stop=98.0,
            at=t,
        )
    with pytest.raises(LookupError):
        src.record_exit(
            trade_id=9,
            order_id="x",
            pair="BTC/USDT",
            price=1.0,
            amount=1.0,
            fee=0.0,
            realised_pnl=0.0,
            at=t,
        )


def test_exit_helpers() -> None:
    item = REGISTRY["vol-breakout"]
    view = TradeView(entry_price=100.0, stop=96.0, target=None, hours_open=5.0, highest_close=110.0)
    row = {"close": 109.0, "atr14": 2.0, pl.sig_col("vol-breakout", "donchian_exit_low"): 100.0}
    assert pl.stop_for(item, view, row) == pytest.approx(105.0)
    assert pl.exit_for(item, view, row) is None
    assert pl.exit_for(item, view, row | {"close": 99.0}) == "donchian_exit"
    trend = REGISTRY["trend-pullback"]
    tv = TradeView(entry_price=100.0, stop=98.0, target=104.0, hours_open=1.0, highest_close=100.0)
    assert pl.stop_for(trend, tv, {"close": 101.0}) == 98.0
    assert pl.exit_for(trend, tv, {"close": 104.5, "h4_close": 1.0, "h4_ema50": 1.0}) == "target"


def test_books() -> None:
    t = datetime(2025, 2, 1, tzinfo=UTC)
    snap = pl.SyntheticBook(market, 0.0002, 0.0005).snapshot(
        "BTC/USDT", t, 60000.0, DataQualityStatus.OK
    )
    assert snap.bid == pytest.approx(Decimal("59988")) and snap.ask == pytest.approx(
        Decimal("60012")
    )
    assert snap.pair.min_notional == Decimal("5") and snap.pair.amount_step == Decimal("0.00001")
    tick = pl.TickerBook(market, lambda p: {"bid": 59990.0, "ask": 60010.0}, 0.0005).snapshot(
        "BTC/USDT", t, 60000.0, DataQualityStatus.OK
    )
    assert tick.bid == Decimal("59990.0") and tick.est_slippage == Decimal("0.0005")
    with pytest.raises(ValueError):
        pl.SyntheticBook(
            lambda p: market(p) | {"limits": {"cost": {"min": float("nan")}}}, 0.0002, 0.0005
        ).snapshot("BTC/USDT", t, 1.0, DataQualityStatus.OK)
    with pytest.raises(ValueError):
        pl.TickerBook(market, lambda p: {"bid": None, "ask": 1.0}, 0.0005).snapshot(
            "BTC/USDT", t, 1.0, DataQualityStatus.OK
        )


def test_research_settings(tmp_path: Path) -> None:
    s = pl.load_research_settings(ROOT / "config" / "intelligence" / "research.yaml")
    assert s.half_spread == pytest.approx(0.0002) and s.est_slippage == pytest.approx(0.0005)
    assert s.evidence_file is None
    bad = tmp_path / "r.yaml"
    bad.write_text("half_spread: 0.5\nest_slippage: 0.0005\n")
    with pytest.raises(ValueError):
        pl.load_research_settings(bad)


def test_trade_view_from_frame() -> None:
    df = FRAMES["BTC/USDT"]
    opened = df["date"].iloc[1000].to_pydatetime()
    now = opened + timedelta(hours=5, minutes=3)
    v = pl.trade_view(100.0, 98.0, float("nan"), opened, now, df)
    assert v.target is None and v.stop == 98.0 and v.hours_open == pytest.approx(5.05)
    held = df[
        (df["date"] >= pd.Timestamp(opened))
        & (df["date"] + timedelta(hours=1) <= pd.Timestamp(now))
    ]
    assert len(held) == 5 and v.highest_close == pytest.approx(held["close"].max())
    assert pl.trade_view(100.0, 98.0, 104.0, opened, opened, df).highest_close == 100.0
    assert pl.trade_view(100.0, 98.0, 104.0, opened, now, None).highest_close == 100.0


def test_fallback_exit_never_holds_forever() -> None:
    item = REGISTRY["trend-pullback"]  # max_hours 72
    assert pl.fallback_exit(item, 71.0) is None
    assert pl.fallback_exit(item, 72.0) == "time_stop"
    assert pl.fallback_exit(None, 167.0) is None
    assert pl.fallback_exit(None, pl.FALLBACK_MAX_HOURS) == "time_stop_fallback"


def test_dry_run_selects_a_strategy_the_owner_promoted(ledger: Ledger) -> None:
    from trading_system.domain.enums import StrategyStatus
    from trading_system.domain.intelligence import StrategyDefinition, transition

    src = source(ledger, research=False)
    t = datetime(2026, 12, 11, tzinfo=UTC)
    current = src.current_registry(t)
    strict = pl.analyse(uptrend(60000.0), current, REGIME, research=False, evidence=Evidence())
    assert (strict[pl.COL_SELECTED] == "").all()  # all DRAFT
    row = ledger.latest(StrategyDefinition, strategy_key="trend-pullback")
    assert row is not None
    row = ledger.record(transition(row, StrategyStatus.SCREENED, t + timedelta(milliseconds=500)))
    row = ledger.record(transition(row, StrategyStatus.CONFIRMED, t + timedelta(seconds=1)))
    ledger.record(transition(row, StrategyStatus.PAPER, t + timedelta(seconds=2)))
    promoted = src.current_registry(t + timedelta(seconds=3))
    assert promoted["trend-pullback"].definition.status is StrategyStatus.PAPER
    assert promoted["vol-breakout"].definition.status is StrategyStatus.DRAFT
    frame = pl.analyse(uptrend(60000.0), promoted, REGIME, research=False, evidence=Evidence())
    assert set(frame[pl.COL_SELECTED]) == {"", "trend-pullback"}


def test_row_of_another_code_or_config_is_not_eligible(ledger: Ledger) -> None:
    """Final review F9 (D-86 stopgap): if the ledger's newest row for a key is no longer the
    code and config this process loaded (another writer recorded a changed strategy), it is
    not eligible: not selected, no evidence, refused by the risk engine."""
    from trading_system.domain.enums import StrategyStatus
    from trading_system.domain.intelligence import StrategyDefinition, transition

    src = source(ledger, research=False)
    t = datetime(2026, 12, 11, tzinfo=UTC)
    src.current_registry(t)
    row = ledger.latest(StrategyDefinition, strategy_key="trend-pullback")
    assert row is not None
    row = ledger.record(transition(row, StrategyStatus.SCREENED, t + timedelta(milliseconds=500)))
    row = ledger.record(transition(row, StrategyStatus.CONFIRMED, t + timedelta(seconds=1)))
    paper = ledger.record(transition(row, StrategyStatus.PAPER, t + timedelta(seconds=2)))
    assert src.current_registry(t + timedelta(seconds=3))["trend-pullback"].definition.eligible
    other = paper.model_copy(  # the same status, another code version
        update={
            "id": uuid.uuid4(),
            "code_hash": "9" * 64,
            "recorded_at": t + timedelta(seconds=4),
        }
    )
    ledger.record(other)
    current = src.current_registry(t + timedelta(seconds=5))
    assert current["trend-pullback"].definition.id == other.id
    assert not current["trend-pullback"].definition.eligible
    frame = pl.analyse(uptrend(60000.0), current, REGIME, research=False, evidence=Evidence())
    assert (frame[pl.COL_SELECTED] == "").all()
    assert src.current_evidence(t + timedelta(seconds=5)).entries == ()
    stored = ledger.latest(StrategyDefinition, strategy_key="trend-pullback")
    assert stored is not None and stored.enabled  # the ledger row itself is unchanged


def test_snapshots_every_candle_measure_the_daily_loss(ledger: Ledger) -> None:
    w = Wallet()
    src = source(ledger, wallet=w)
    day1 = datetime(2025, 2, 3, 10, tzinfo=UTC)
    src.record_snapshot(day1)
    w.cash_value = Decimal("101.5")  # a trade closed in profit
    for h in range(1, 14):  # every candle until 23:00
        src.record_snapshot(day1 + timedelta(hours=h))
    w.cash_value = Decimal("100")  # day 2 losses
    s = src.record_snapshot(datetime(2025, 2, 4, 9, tzinfo=UTC))
    assert s.day_start_equity == Decimal("101.5")
    assert (s.day_start_equity - s.equity) / s.day_start_equity > Decimal("0.01")
    assert s.peak_equity == Decimal("101.5")


def test_one_snapshot_per_candle(ledger: Ledger) -> None:
    src = source(ledger)
    t = datetime(2025, 2, 3, 9, tzinfo=UTC)
    a = src.record_snapshot(t + timedelta(seconds=5))
    b = src.record_snapshot(t + timedelta(seconds=35))
    assert a.id == b.id
    c = src.record_snapshot(t + timedelta(hours=1, seconds=1))
    assert c.id != a.id


def test_fundamental_block_rejects_and_is_recorded(ledger: Ledger) -> None:
    candle = first_selected("BTC/USDT")["date"].to_pydatetime()
    now = candle + timedelta(hours=1, seconds=5)
    view = FundamentalsView(
        lambda: macro_source(now + timedelta(minutes=30)), POLICY, research=True
    )
    d = source(ledger, frames=lone("BTC/USDT"), fundamentals=view).decision_for(
        "BTC/USDT", candle, now
    )
    assert d is not None and d.outcome is RiskOutcome.REJECTED
    (check,) = [c for c in d.checks if c.code == "FUNDAMENTAL_BLOCK"]
    assert not check.passed and "macro" in check.detail
    stored = ledger.latest(FundamentalAssessment, pair="BTC/USDT")
    assert stored is not None and stored.flags["macro"] == "BLOCK" and stored.as_of == now


def test_unreadable_sources_in_dry_run_block_every_category(ledger: Ledger) -> None:
    def broken() -> list[SourceFile]:
        raise OSError("disk gone")

    view = FundamentalsView(broken, POLICY, research=False)
    a = view.assess("BTC/USDT", datetime(2026, 6, 1, tzinfo=UTC))
    assert set(a.flags.values()) == {"UNKNOWN"}
    assert all("disk gone" in r for r in a.reasons.values())


def test_unreadable_sources_in_research_refuse_to_start() -> None:
    def broken() -> list[SourceFile]:
        raise OSError("disk gone")

    with pytest.raises(OSError, match="disk gone"):
        FundamentalsView(broken, POLICY, research=True)


def test_correlations_with_every_other_pair_reach_the_gate(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    candle = first_selected("BTC/USDT")["date"].to_pydatetime()
    src = source(ledger)
    seen: dict[str, Any] = {}
    real = RiskGate.assess

    def spy(self: RiskGate, *args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs.get("correlations") or {})
        return real(self, *args, **kwargs)

    monkeypatch.setattr(RiskGate, "assess", spy)
    d = src.decision_for("BTC/USDT", candle, candle + timedelta(hours=1, seconds=5))
    assert d is not None
    assert set(seen) == {"ETH/USDT"}
    assert Decimal(-1) <= seen["ETH/USDT"] <= Decimal(1)


def test_dry_run_ranking_uses_only_promotion_evidence(ledger: Ledger, tmp_path: Path) -> None:
    import json

    from trading_system.domain.enums import RegimeLabel, StrategyStatus
    from trading_system.domain.intelligence import StrategyDefinition, transition
    from trading_system.domain.research import HoldoutAccess, ParityCheck
    from trading_system.domain.versions import ConfigVersion
    from trading_system.evidence.gate import load_gate
    from trading_system.evidence.inputs import perturbations
    from trading_system.evidence.regime_cells import CellParams
    from trading_system.evidence.trials import spec_hash
    from trading_system.governance import owner
    from trading_system.strategies import promotion as pr

    from test_promotion_flow import STAMP, record_reference  # isort: skip

    file_evidence = Evidence.model_validate(
        {
            "entries": [
                {
                    "strategy_key": "range-reversion",
                    "regime": "RANGE",
                    "expectancy_r": 9.0,
                    "trades": 99,
                }
            ],
            "basis": "in-sample",
        }
    )
    src = source(ledger, research=False, evidence=file_evidence)
    t = datetime(2026, 12, 11, tzinfo=UTC)
    src.current_registry(t)
    assert src.current_evidence(t).entries == ()  # the file is ignored outside research
    row = ledger.latest(StrategyDefinition, strategy_key="trend-pullback")
    assert row is not None
    row = ledger.record(transition(row, StrategyStatus.SCREENED, t + timedelta(milliseconds=500)))
    row = ledger.record(transition(row, StrategyStatus.CONFIRMED, t + timedelta(seconds=1)))
    record_reference(ledger, pairs=["BTC/USDT"])
    cv = ledger.get(ConfigVersion, row.config_version_id)
    assert cv is not None
    report = tmp_path / "r.json"
    spec = spec_hash("trend-pullback", row.version, cv.config_hash, row.code_hash)
    ledger.record(
        HoldoutAccess(
            recorded_at=t,
            spec_hash=spec,
            window_start=datetime(2025, 10, 1, tzinfo=UTC),
            window_end=datetime(2026, 4, 1, tzinfo=UTC),
            granted=True,
            reason="granted: first access for this spec",
        )
    )
    ledger.record(
        ParityCheck(
            recorded_at=t,
            spec_hash=spec,
            strategy_key="trend-pullback",
            version=row.version,
            data_from=datetime(2025, 1, 1, tzinfo=UTC),
            data_to=datetime(2025, 9, 1, tzinfo=UTC),
            passed=True,
            metrics={
                "screener_trades": 60,
                "freqtrade_trades": 60,
                "matched": 60,
                "match_share": 1.0,
                "expectancy_screener_r": 0.2,
                "expectancy_freqtrade_r": 0.2,
                "expectancy_diff_r": 0.0,
                "pairs": ["BTC/USDT"],  # the full allowlist promotion is given below
            },
            report_path="/nowhere/parity.json",
            report_sha256="e" * 64,
        )
    )

    def rows(n: int, start: datetime, step_hours: float) -> list[dict[str, Any]]:
        return [
            {
                "pair": f"P{i % 8}/USDT",
                "closed": (start + timedelta(hours=step_hours * i)).isoformat(),
                "r": -1.0 if i % 3 == 2 else 2.0,
                "regime": "TREND_UP",
                "volatility": "LOW_VOLATILITY",
            }
            for i in range(n)
        ]

    base = rows(600, datetime(2023, 1, 2, 9, tzinfo=UTC), 40.0)
    report.write_text(
        json.dumps(
            {
                "schema": 3,
                "strategy": "trend-pullback",
                "version": row.version,
                "config_hash": cv.config_hash,
                "code_hash": row.code_hash,
                "in_sample": "20230102-20251001",
                "trades_r": {
                    "base": base,
                    "stressed": base,
                    "holdout_stressed": rows(80, datetime(2025, 10, 6, tzinfo=UTC), 48.0),
                },
                "missing_r_share": 0.0,
                "daily_r_path": str(tmp_path / "daily.csv"),
                "daily_r_sha256": "f" * 64,
                "perturbations": [
                    {"params": p, "bound": 0.3}
                    for p in perturbations(row.parameters["values"], 0.2)
                ],
                "one_slot": {"max_drawdown": 0.02, "typical_year_drawdown": 0.02, "trades": 600},
                "holdout": {
                    "label": "holdout (first use)",
                    "range": "20251001-20260401",
                    "metrics": {"expectancy_r": 0.2},
                    "evidence": [
                        {
                            "strategy_key": "trend-pullback",
                            "regime": "TREND_UP",
                            "expectancy_r": 0.2,
                            "trades": 30,
                        }
                    ],
                },
            }
        )
    )
    shipped = load_gate(ROOT / "config/intelligence/gate.yaml")
    risk = (Decimal("0.05"), Decimal("0.0025"))
    cfg = shipped.model_copy(
        update={
            "approved_sha256": shipped.thresholds_sha256(),
            "calibration_sha256": shipped.calibration_key(*risk),
        }
    )
    pr.promote(
        ledger,
        "trend-pullback",
        report,
        "test",
        cfg,
        *risk,
        t + timedelta(seconds=2),
        stamp=STAMP,
        allowlist=["BTC/USDT"],
        cell_params=CellParams(Decimal("0.95"), 30),
        min_reference_trades=30,
    )
    ev = src.current_evidence(t + timedelta(seconds=3))
    assert [e.strategy_key for e in ev.entries] == ["trend-pullback"]
    assert ev.basis == "regime-cells"
    assert ev.lookup("trend-pullback", RegimeLabel.TREND_UP).trades == 600  # type: ignore[union-attr]
    assert source(ledger, evidence=file_evidence).current_evidence(t) == file_evidence  # research
    # Status alone decides: a SUSPENDED strategy has no evidence (no entries).
    owner.demote(ledger, "trend-pullback", "SUSPENDED", "test", t + timedelta(seconds=4), STAMP)
    assert src.current_evidence(t + timedelta(seconds=5)).entries == ()


def test_float_noise_beyond_ledger_scale_is_rounded(ledger: Ledger) -> None:
    """Owner's Windows validation run, 2026-12-11: fee_close × price × amount gave
    0.0070465200000000006 (19 places); the ledger refused the exit fill, so the position
    stayed OPEN and blocked later entries. Such float noise is rounded to 18 places."""
    assert pl._d(0.0070465200000000006) == Decimal("0.007046520000000001")
    assert pl._d(1e-20) == Decimal(0)
    assert pl._d(0.012) == Decimal("0.012")  # unchanged when it already fits
    assert pl._d(123456.789) == Decimal("123456.789")
    with pytest.raises(ValueError, match="finite"):
        pl._d(float("nan"))

    row = first_selected("BTC/USDT")
    candle = row["date"].to_pydatetime()
    src = source(ledger, frames=lone("BTC/USDT"))
    d = src.decision_for("BTC/USDT", candle, candle + timedelta(hours=1))
    assert d is not None and d.outcome is RiskOutcome.APPROVED
    t1 = candle + timedelta(hours=1)
    src.record_entry(
        trade_id=1,
        order_id="o1",
        pair="BTC/USDT",
        tag=row[pl.COL_SELECTED],
        signal_candle=candle,
        price=float(row["close"]),
        amount=0.0002,
        fee=0.0070465200000000006,
        stop=float(row[pl.COL_STOP]),
        at=t1,
    )
    src.record_exit(
        trade_id=1,
        order_id="o2",
        pair="BTC/USDT",
        price=float(row["close"]) * 1.01,
        amount=0.0002,
        fee=0.0070465200000000006,
        realised_pnl=0.1 + 0.2,  # 0.30000000000000004: 17 places, fits unchanged
        at=t1 + timedelta(hours=3),
    )
    closed = ledger.latest(Position, freqtrade_trade_id=1)
    assert closed is not None and closed.status is PositionStatus.CLOSED


def test_exit_in_the_entry_candle_closes_the_position(ledger: Ledger) -> None:
    """Owner's validation run, 2026-12-12: a trade that opened and closed at the same
    timestamp left two position rows with equal recorded_at, and the newest was picked by
    random id; when the OPEN row won, the ledger kept the trade open for good and every
    later entry was refused. The CLOSED row must always be the newest."""
    row = first_selected("BTC/USDT")
    candle = row["date"].to_pydatetime()
    src = source(ledger, frames=lone("BTC/USDT"))
    d = src.decision_for("BTC/USDT", candle, candle + timedelta(hours=1))
    assert d is not None and d.outcome is RiskOutcome.APPROVED
    t1 = candle + timedelta(hours=1)
    for trade_id in range(1, 41):  # random ids: 40 tries all but guarantee a bad order
        src.record_entry(
            trade_id=trade_id,
            order_id=f"buy{trade_id}",
            pair="BTC/USDT",
            tag=row[pl.COL_SELECTED],
            signal_candle=candle,
            price=float(row["close"]),
            amount=0.0002,
            fee=0.01,
            stop=float(row[pl.COL_STOP]),
            at=t1,
        )
        src.record_exit(
            trade_id=trade_id,
            order_id=f"sell{trade_id}",
            pair="BTC/USDT",
            price=float(row["close"]) * 0.98,
            amount=0.0002,
            fee=0.01,
            realised_pnl=-0.3,
            at=t1,  # stop hit in the entry candle
        )
        current = ledger.latest(Position, freqtrade_trade_id=trade_id)
        assert current is not None and current.status is PositionStatus.CLOSED, trade_id
    assert ledger.open_trade_ids() == set()


def test_wallet_float_noise_does_not_stop_snapshots(ledger: Ledger) -> None:
    """Owner's validation run, 2026-12-12: Freqtrade's wallet, fee and mark values become
    Decimals with more than the ledger's 18 decimal places (a float repr such as
    1.2345678901234567e-05, or amount × price). The snapshot insert was refused, and
    because fees are a running total, every later snapshot and entry with it."""
    w = Wallet()
    w.cash_value = Decimal(repr(99.79999999999998)) - Decimal("1.2345678901234567e-05")
    w.positions = [
        MarkedPosition(
            pair="BTC/USDT",
            amount=Decimal("0.00033123456789012345"),
            avg_entry_price=Decimal("60000.123456789"),
            mark_price=Decimal("60100.987654321"),
            opened_at=datetime(2025, 2, 3, 8, tzinfo=UTC),
        )
    ]
    w.fees_paid = lambda: Decimal("0.0070465200000000006")  # type: ignore[method-assign]
    src = source(ledger, wallet=w)
    s = src.record_snapshot(datetime(2025, 2, 3, 9, 0, 5, tzinfo=UTC))
    for field in ("cash", "positions_value", "equity", "fees_paid", "unrealised_pnl"):
        exponent = getattr(s, field).as_tuple().exponent
        assert isinstance(exponent, int) and exponent >= -18, field
    assert s.fees_paid == Decimal("0.007046520000000001")
    assert abs(s.equity - (w.cash_value + w.positions[0].value)) < Decimal("1e-17")


def test_regime_record_carries_volatility(ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    ranked: list[Any] = []
    real = pl.rank

    def spy(candidates: Any, evidence: Evidence, research: bool) -> Any:
        ranked.extend(candidates)
        return real(ranked, evidence, research)

    monkeypatch.setattr(pl, "rank", spy)
    row = first_selected("BTC/USDT", "trend-pullback")
    src = source(ledger, frames=lone("BTC/USDT"))
    at = row["date"].to_pydatetime()
    assert src.decision_for("BTC/USDT", at, at + timedelta(hours=1, seconds=5)) is not None
    assert row["vol_label"] in ("LOW_VOLATILITY", "HIGH_VOLATILITY", "UNCERTAIN")
    regime = ledger.latest(RegimeClassification)
    assert regime is not None and regime.volatility is RegimeLabel(row["vol_label"])
    assert [c.volatility for c in ranked] == [RegimeLabel(row["vol_label"])]
