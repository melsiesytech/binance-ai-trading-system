"""Ledger API: exact round trips, idempotent proposals, no look-ahead, full lineage,
append-only behaviour on populated tables."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import DBAPIError

from trading_system.config.risk import load_risk_config
from trading_system.domain.decisions import (
    Opportunity,
    RiskCheckResult,
    RiskDecision,
    TradeProposal,
)
from trading_system.domain.enums import (
    DataQualityStatus,
    ModelStatus,
    OrderSide,
    OrderStatus,
    PositionStatus,
    RegimeLabel,
    RiskOutcome,
    StrategyStatus,
)
from trading_system.domain.events import SystemEvent
from trading_system.domain.execution import Fill, Order, Position, advance
from trading_system.domain.fundamentals import CATEGORIES, FundamentalAssessment, SourceRef
from trading_system.domain.governance import (
    GovernanceEvidence,
    StrategyTransition,
    trades_digest,
)
from trading_system.domain.intelligence import (
    FeatureSnapshot,
    RegimeClassification,
    StrategyDefinition,
    StrategyEvaluation,
    transition,
)
from trading_system.domain.market import MarketObservation
from trading_system.domain.models import (
    ModelAdoption,
    ModelArtefact,
    ModelTransition,
    folds_digest,
)
from trading_system.domain.portfolio import PerformanceRecord, PortfolioSnapshot
from trading_system.domain.research import (
    HoldoutAccess,
    HypothesisRecord,
    ParityCheck,
    ResearchTrial,
)
from trading_system.domain.types import Record
from trading_system.domain.versions import ConfigVersion, ModelVersion
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger, LineageBroken, LookAheadError, StaleState
from trading_system.persistence.models import LEDGER_TABLES

ROOT = Path(__file__).resolve().parents[2]
OPEN = datetime(2026, 1, 1, 11, tzinfo=UTC)  # candle open; closes at 12:00
T0 = datetime(2026, 1, 1, 12, 0, 5, tzinfo=UTC)


_TRADES = [{"pair": "BTC/USDT", "closed": "2026-01-01T11:30:00+00:00", "r": 0.1}]


_FOLDS = [
    {
        "fold": 1,
        "train_to": "2025-10-01T00:00:00+00:00",
        "test_from": "2025-11-01T00:00:00+00:00",
        "test_to": "2025-12-01T00:00:00+00:00",
        "trades": [
            {
                "pair": "BTC/USDT",
                "closed": "2025-11-02T00:00:00+00:00",
                "r": 0.1,
                "kept": {"linear": True},
            }
        ],
    }
]


@dataclass
class Chain:
    config: ConfigVersion
    model: ModelVersion
    observation: MarketObservation
    features: FeatureSnapshot
    regime: RegimeClassification
    strategy: StrategyDefinition
    evaluation: StrategyEvaluation
    opportunity: Opportunity
    proposal: TradeProposal
    decision: RiskDecision
    snapshot: PortfolioSnapshot
    order: Order
    fill: Fill
    position: Position
    performance: PerformanceRecord
    event: SystemEvent
    fundamentals: FundamentalAssessment
    trial: ResearchTrial
    holdout: HoldoutAccess
    parity: ParityCheck
    hypothesis: HypothesisRecord
    transition: StrategyTransition
    governance_evidence: GovernanceEvidence
    artefact: ModelArtefact
    adoption: ModelAdoption
    model_transition: ModelTransition

    def records(self) -> list[Record]:
        return list(vars(self).values())


def build_chain() -> Chain:
    config = ConfigVersion.for_risk(load_risk_config(ROOT / "config/risk/provisional.yaml"), T0)
    model = ModelVersion(
        recorded_at=T0, name="regime-rules", version="1.0.0", kind="ruleset", code_hash="b" * 64
    )
    obs = MarketObservation(
        recorded_at=T0,
        pair="BTC/USDT",
        timeframe="1h",
        candle_open_time=OPEN,
        quality=DataQualityStatus.OK,
        detail="ok",
        last_price="60000.12",
        spread_bps="1.5",
    )
    feats = FeatureSnapshot(
        recorded_at=T0,
        observation_id=obs.id,
        pair="BTC/USDT",
        timeframe="1h",
        as_of=OPEN + timedelta(hours=1),
        features={"rsi_14": "55.123456789012345678", "atr_14": "812.5"},
        feature_set_version="1.0.0",
    )
    regime = RegimeClassification(
        recorded_at=T0,
        feature_snapshot_id=feats.id,
        model_version_id=model.id,
        label=RegimeLabel.TREND_UP,
        confidence="0.72",
        supporting={"adx": "31.2"},
        valid_until=T0 + timedelta(hours=1),
    )
    strat = StrategyDefinition(
        recorded_at=T0,
        strategy_key="trend-ema",
        name="Trend EMA",
        version="1.0.0",
        category="trend_following",
        description="baseline",
        supported_regimes=[RegimeLabel.TREND_UP],
        timeframes=["1h"],
        parameters={"fast": 20, "slow": 50},
        code_hash="c" * 64,
        status=StrategyStatus.VALIDATED,
        enabled=True,
        config_version_id=config.id,
    )
    ev = StrategyEvaluation(
        recorded_at=T0,
        strategy_definition_id=strat.id,
        regime_id=regime.id,
        pair="BTC/USDT",
        eligible=True,
        score="0.81",
        reasons=["regime match"],
    )
    opp = Opportunity(
        recorded_at=T0, evaluation_id=ev.id, pair="BTC/USDT", rank=1, expected_edge_bps="14"
    )
    prop = TradeProposal(
        recorded_at=T0,
        opportunity_id=opp.id,
        strategy_definition_id=strat.id,
        pair="BTC/USDT",
        timeframe="1h",
        candle_open_time=OPEN,
        entry_price="60000",
        stop_price="58800",
        proposed_notional="20",
        idempotency_key=TradeProposal.key_for("trend-ema", "1.0.0", "BTC/USDT", "1h", OPEN),
    )
    dec = RiskDecision(
        recorded_at=T0,
        proposal_id=prop.id,
        config_version_id=config.id,
        engine_version="0.1.0",
        outcome=RiskOutcome.APPROVED,
        checks=[RiskCheckResult(code="MAX_POSITIONS", passed=True, measured="0", limit="1")],
        approved_notional="20",
        inputs={"equity": "100"},
    )
    snap = PortfolioSnapshot(
        recorded_at=T0,
        as_of=T0,
        cash="100",
        positions_value="0",
        equity="100",
        available_cash="100",
        realised_pnl="0",
        unrealised_pnl="0",
        fees_paid="0",
        peak_equity="100",
        day_start_equity="100",
        week_start_equity="100",
        open_positions=0,
        state_consistent=True,
    )
    order = Order(
        recorded_at=T0,
        proposal_id=prop.id,
        freqtrade_trade_id=1,
        freqtrade_order_id="dry_run_buy_1",
        pair="BTC/USDT",
        side=OrderSide.BUY,
        status=OrderStatus.OPEN,
        price="60000",
        amount="0.00033",
        filled="0",
    )
    fill = Fill(
        recorded_at=T0,
        order_id=order.id,
        price="60000",
        amount="0.00033",
        fee="0.0198",
        fee_currency="USDT",
        filled_at=T0,
    )
    pos = Position(
        recorded_at=T0,
        freqtrade_trade_id=1,
        pair="BTC/USDT",
        status=PositionStatus.OPEN,
        entry_order_id=order.id,
        amount="0.00033",
        avg_entry_price="60000",
        stop_price="58800",
    )
    perf = PerformanceRecord(
        recorded_at=T0,
        strategy_definition_id=strat.id,
        period_start=T0 - timedelta(days=7),
        period_end=T0,
        trades=0,
        net_pnl="0",
        fees="0",
        max_drawdown="0",
    )
    event = SystemEvent(recorded_at=T0, kind="startup", payload={"version": "0.1.0"})
    return Chain(
        config,
        model,
        obs,
        feats,
        regime,
        strat,
        ev,
        opp,
        prop,
        dec,
        snap,
        order,
        fill,
        pos,
        perf,
        event,
        FundamentalAssessment(
            recorded_at=T0,
            pair="BTC/USDT",
            as_of=T0,
            flags=dict.fromkeys(CATEGORIES, "CLEAR"),
            sources=[
                SourceRef(category="macro", name="macro.yaml", fetched_at=T0, sha256="e" * 64)
            ],
            valid_until=T0 + timedelta(hours=1),
            version="1.0.0",
        ),
        ResearchTrial(
            recorded_at=T0,
            spec_hash="a" * 64,
            strategy_key="s1",
            version="1.0.0",
            config_hash="a" * 64,
            family="s1",
            data_from=T0,
            data_to=T0,
            engine="freqtrade",
            selecting=True,
            metrics={"trades": 3},
        ),
        HoldoutAccess(
            recorded_at=T0,
            spec_hash="a" * 64,
            window_start=T0,
            window_end=T0,
            granted=True,
            reason="first access",
        ),
        ParityCheck(
            recorded_at=T0,
            spec_hash="a" * 64,
            strategy_key="s1",
            version="1.0.0",
            data_from=T0,
            data_to=T0,
            passed=False,
            metrics={"match_share": 0.5, "thresholds": {"min_trades": 30}},
            report_path="reports/parity/s1-1.0.0-20260101T120000Z.json",
            report_sha256="f" * 64,
        ),
        HypothesisRecord(
            recorded_at=T0,
            commit="c" * 40,
            path="hypotheses/2026-12-14-example",
            status="accepted",
            reasons=[],
            spec_hash="a" * 64,
            key="example",
            family="trigger=rsi_cross_up|filters=h4_uptrend",
            evidence_label="assumption",
            mechanism="why it works",
            market_state={"regimes": ["TREND_UP"], "conditions": []},
            sources=[{"title": "t", "citation": "c", "accessed": "2026-12-14"}],
        ),
        StrategyTransition(
            recorded_at=T0,
            strategy_key="trend-ema",
            version="1.0.0",
            spec_hash="a" * 64,
            definition_id=strat.id,
            previous_definition_id=strat.id,
            from_status=StrategyStatus.CONFIRMED,
            to_status=StrategyStatus.PAPER,
            trigger="rules",
            rule="promote.paper",
            reason="all signatures hold",
            rules_sha256="b" * 64,
            rules_signed=True,
            gate_thresholds_sha256=None,
            evidence={"trial_ids": [], "trials": 3},
        ),
        GovernanceEvidence(
            recorded_at=T0,
            kind="forward_test",
            spec_hash="a" * 64,
            strategy_key="trend-ema",
            version="1.0.0",
            data_from=OPEN,
            data_to=T0,
            costs={"fee": "0.001"},
            pairs=["BTC/USDT"],
            trades=_TRADES,
            trades_sha256=trades_digest(_TRADES),
            engine_version="1.0.0",
        ),
        ModelArtefact(
            recorded_at=T0,
            model_version_id=model.id,
            name="linear-filter-trend-ema",
            version="1.0.0",
            use="trade_filter",
            rung="linear",
            strategy_key="trend-ema",
            spec_hash="a" * 64,
            features=["rsi_14"],
            artefact_name="linear-filter-trend-ema-1.0.0.json",
            artefact_sha256="d" * 64,
            data_from=OPEN - timedelta(days=100),
            data_to=OPEN,
            embargo_hours=168,
            hyperparameters={"alpha": 10.0},
            engine_version="1.0.0",
            sample=[{"inputs": [55.0], "prediction": 0.1}],
        ),
        ModelAdoption(
            recorded_at=T0,
            ladder_id=uuid.uuid4(),
            strategy_key="trend-ema",
            spec_hash="a" * 64,
            use="trade_filter",
            data_from=datetime(2025, 1, 1, tzinfo=UTC),
            data_to=OPEN,
            embargo_hours=168,
            folds=_FOLDS,
            trades_sha256=folds_digest(_FOLDS),
            model_version_ids={"linear": str(model.id)},
        ),
        ModelTransition(
            recorded_at=T0,
            model_version_id=model.id,
            strategy_key="trend-ema",
            spec_hash="a" * 64,
            name="linear-filter-trend-ema",
            version="1.0.0",
            from_status=ModelStatus.RESEARCH,
            to_status=ModelStatus.CANDIDATE,
            trigger="rules",
            rule="model.adopt",
            reason="adopted on 3 of 4 folds",
            rules_sha256="b" * 64,
            rules_signed=True,
            evidence={"raised_folds": 3},
        ),
    )


@pytest.fixture
def engine(ledger_url: str) -> Iterator[Engine]:
    eng = make_engine(ledger_url)
    yield eng
    eng.dispose()


@pytest.fixture
def ledger(engine: Engine) -> Ledger:
    return Ledger(engine)


def test_every_record_type_round_trips(ledger: Ledger) -> None:
    chain = build_chain()
    records = chain.records()
    assert len({type(r) for r in records}) == len(LEDGER_TABLES)
    for r in records:
        ledger.record(r)
    for r in records:
        assert ledger.get(type(r), r.id) == r, type(r).__name__


def test_update_and_delete_refused_on_every_populated_table(ledger: Ledger, engine: Engine) -> None:
    for r in build_chain().records():
        ledger.record(r)
    for table in LEDGER_TABLES:
        for stmt in (f"UPDATE {table} SET id = id", f"DELETE FROM {table}"):  # noqa: S608
            with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
                conn.execute(text(stmt))
    with engine.connect() as conn:
        for table in LEDGER_TABLES:
            assert conn.execute(text(f"SELECT count(*) FROM {table}")).scalar() == 1  # noqa: S608


def _record_until_proposal(ledger: Ledger, chain: Chain) -> None:
    for r in chain.records()[:9]:
        ledger.record(r)


def test_retried_proposal_is_recorded_once(ledger: Ledger, engine: Engine) -> None:
    chain = build_chain()
    _record_until_proposal(ledger, chain)
    retry = chain.proposal.model_copy(update={"id": __import__("uuid").uuid4()})
    stored = ledger.record(retry)
    assert stored == chain.proposal
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM trade_proposals")).scalar() == 1


def test_feature_snapshot_cannot_look_ahead(ledger: Ledger) -> None:
    chain = build_chain()
    ledger.record(chain.observation)
    for as_of in (OPEN + timedelta(hours=2), OPEN):
        bad = chain.features.model_copy(update={"as_of": as_of})
        with pytest.raises(LookAheadError):
            ledger.record(bad)
    assert ledger.get(FeatureSnapshot, chain.features.id) is None


def test_lineage_complete(ledger: Ledger) -> None:
    chain = build_chain()
    for r in chain.records():
        ledger.record(r)
    lin = ledger.lineage(chain.decision.id)
    assert lin.decision == chain.decision
    assert lin.proposal == chain.proposal
    assert lin.opportunity == chain.opportunity
    assert lin.evaluation == chain.evaluation
    assert lin.strategy == chain.strategy
    assert lin.regime == chain.regime
    assert lin.model_version == chain.model
    assert lin.features == chain.features
    assert lin.observation == chain.observation
    assert lin.config == chain.config


def test_lineage_unknown_decision(ledger: Ledger) -> None:
    with pytest.raises(LineageBroken, match="risk_decisions"):
        ledger.lineage(__import__("uuid").uuid4())


def test_lineage_reports_missing_link(tmp_path: Path) -> None:
    # Foreign keys make this impossible in a normal ledger; a database restored without
    # constraints must still never yield a partial lineage.
    url = f"sqlite:///{tmp_path / 'nofk.db'}"
    run_migrations(url)
    raw = create_engine(url)  # no PRAGMA foreign_keys
    chain = build_chain()
    led = Ledger(raw)
    for r in chain.records():
        if r is not chain.model:
            led.record(r)
    with pytest.raises(LineageBroken, match="model_versions"):
        led.lineage(chain.decision.id)
    raw.dispose()


def test_latest_returns_newest_state(ledger: Ledger) -> None:
    chain = build_chain()
    _record_until_proposal(ledger, chain)
    ledger.record(chain.order)
    filled = advance(chain.order, OrderStatus.FILLED, "0.00033", T0 + timedelta(seconds=30))
    ledger.record(filled)
    assert ledger.latest(Order, freqtrade_order_id="dry_run_buy_1") == filled
    suspended = transition(chain.strategy, StrategyStatus.SUSPENDED, T0 + timedelta(hours=1))
    ledger.record(suspended)
    assert ledger.latest(StrategyDefinition, strategy_key="trend-ema") == suspended
    assert ledger.latest(Order, freqtrade_order_id="nope") is None


def test_record_refuses_unknown_type(ledger: Ledger) -> None:
    class Other(Record):
        pass

    with pytest.raises(TypeError):
        ledger.record(Other(recorded_at=T0))


# --- final-review fixes -------------------------------------------------------------


def test_sqlite_replace_cannot_rewrite_or_drop_rows(tmp_path: Path) -> None:
    # REPLACE is SQLite syntax (PostgreSQL has no equivalent), so this runs on SQLite only.
    url = f"sqlite:///{tmp_path / 'replace.db'}"
    run_migrations(url)
    engine = make_engine(url)
    ledger = Ledger(engine)
    chain = build_chain()
    for r in chain.records():
        ledger.record(r)
    statements = [
        # primary-key conflict
        "REPLACE INTO config_versions (id, recorded_at, kind, config_hash, content) "
        "SELECT id, recorded_at, 'strategy', config_hash, content FROM config_versions",
        "INSERT OR REPLACE INTO system_events (id, occurred_at, kind, payload) "
        "SELECT id, occurred_at, 'tampered', payload FROM system_events",
        # unique idempotency-key conflict with a new id
        "INSERT OR REPLACE INTO trade_proposals SELECT 'ffffffffffffffffffffffffffffffff', "
        "recorded_at, opportunity_id, strategy_definition_id, pair, timeframe, side, "
        "candle_open_time, '1', '0.5', '999', idempotency_key FROM trade_proposals",
        # (kind, config_hash) and (name, version) unique keys
        "INSERT OR REPLACE INTO config_versions SELECT 'eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee', "
        "recorded_at, kind, config_hash, content FROM config_versions",
        "INSERT OR REPLACE INTO model_versions SELECT 'dddddddddddddddddddddddddddddddd', "
        "recorded_at, name, version, kind, code_hash, trained_until, metrics FROM model_versions",
    ]
    for stmt in statements:
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(text(stmt))
    assert ledger.get(TradeProposal, chain.proposal.id) == chain.proposal
    assert ledger.get(ConfigVersion, chain.config.id) == chain.config
    engine.dispose()


def test_record_revalidates_tampered_copies(ledger: Ledger) -> None:
    from pydantic import ValidationError

    chain = build_chain()
    for r in chain.records()[:9]:
        ledger.record(r)
    rejected = RiskDecision(
        recorded_at=T0,
        proposal_id=chain.proposal.id,
        config_version_id=chain.config.id,
        engine_version="0.1.0",
        outcome=RiskOutcome.REJECTED,
        checks=[RiskCheckResult(code="DAILY_LOSS", passed=False)],
    )
    forged = rejected.model_copy(update={"outcome": RiskOutcome.APPROVED})
    with pytest.raises(ValidationError):
        ledger.record(forged)
    assert ledger.get(RiskDecision, forged.id) is None


def test_proposal_key_must_match_its_content(ledger: Ledger) -> None:
    chain = build_chain()
    for r in chain.records()[:8]:
        ledger.record(r)
    wrong = chain.proposal.model_copy(update={"idempotency_key": "0" * 64})
    with pytest.raises(ValueError, match="idempotency_key"):
        ledger.record(wrong)
    assert ledger.get(TradeProposal, wrong.id) is None


def test_open_trade_ids_follow_the_newest_position_row(ledger: Ledger) -> None:
    chain = build_chain()
    _record_until_proposal(ledger, chain)
    ledger.record(chain.order)
    assert ledger.open_trade_ids() == set()
    assert ledger.current_positions() == []
    ledger.record(chain.position)
    second = chain.position.model_copy(
        update={
            "id": uuid.uuid4(),
            "freqtrade_trade_id": 2,
            "recorded_at": T0 + timedelta(minutes=5),
        }
    )
    ledger.record(second)
    assert ledger.open_trade_ids() == {1, 2}
    closed = chain.position.model_copy(
        update={
            "id": uuid.uuid4(),
            "recorded_at": T0 + timedelta(hours=1),
            "status": PositionStatus.CLOSED,
            "exit_price": Decimal("61000"),
            "realised_pnl": Decimal("0.31"),
        }
    )
    ledger.record(closed)
    assert ledger.open_trade_ids() == {2}
    current = ledger.current_positions()
    assert {p.freqtrade_trade_id: p for p in current} == {1: closed, 2: second}
    assert ledger.open_trade_ids() == {
        p.freqtrade_trade_id for p in current if p.status is PositionStatus.OPEN
    }


def test_scratch_engine_skips_disk_sync_only_when_asked(tmp_path: Path) -> None:
    durable = make_engine(f"sqlite:///{tmp_path / 'durable.sqlite'}")
    scratch = make_engine(f"sqlite:///{tmp_path / 'scratch.sqlite'}", durable=False)
    with durable.connect() as conn:
        assert conn.execute(text("PRAGMA synchronous")).scalar() != 0
    with scratch.connect() as conn:
        assert conn.execute(text("PRAGMA synchronous")).scalar() == 0
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "memory"
    durable.dispose()
    scratch.dispose()


def test_regime_classification_volatility_round_trip(ledger: Ledger, engine: Engine) -> None:
    chain = build_chain()
    ledger.record(chain.config)
    ledger.record(chain.model)
    ledger.record(chain.observation)
    ledger.record(chain.features)
    labelled = chain.regime.model_copy(
        update={"id": uuid.uuid4(), "volatility": RegimeLabel.HIGH_VOLATILITY}
    )
    ledger.record(labelled)
    ledger.record(chain.regime)  # no volatility, as every row before 0009
    assert ledger.get(RegimeClassification, labelled.id) == labelled
    old = ledger.get(RegimeClassification, chain.regime.id)
    assert old is not None and old.volatility is None


def _model_step(chain: Chain, at: datetime) -> ModelTransition:
    ledger_id = uuid.uuid4()
    return chain.model_transition.model_copy(update={"id": ledger_id, "recorded_at": at})


def test_newest_check_none_allows_first_row(ledger: Ledger) -> None:
    chain = build_chain()
    ledger.record(chain.config)
    ledger.record(chain.model)
    check = (ModelTransition, {"strategy_key": "trend-ema"}, None)
    ledger.record_all([chain.model_transition], newest_check=check)
    assert ledger.latest(ModelTransition, strategy_key="trend-ema") == chain.model_transition


def test_newest_check_none_refuses_when_row_exists(ledger: Ledger) -> None:
    chain = build_chain()
    ledger.record(chain.config)
    ledger.record(chain.model)
    ledger.record(chain.model_transition)
    late = _model_step(chain, T0 + timedelta(hours=1))
    check = (ModelTransition, {"strategy_key": "trend-ema"}, None)
    with pytest.raises(StaleState, match="status changed meanwhile"):
        ledger.record_all([late], newest_check=check)
    assert ledger.get(ModelTransition, late.id) is None
    # another strategy's rows do not count
    other = late.model_copy(update={"strategy_key": "other"})
    ledger.record_all([other], newest_check=(ModelTransition, {"strategy_key": "other"}, None))
