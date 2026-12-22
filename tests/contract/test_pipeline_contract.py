"""Contract tests: the Phase 5 pipeline inside the real Freqtrade 2026.11 backtester.

Synthetic data: a steady uptrend with 48-hour pullbacks, so the trend and breakout
baselines fire. The research ledger each run writes is read back to prove that every
trade traces to an APPROVED decision."""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("freqtrade")

from freqtrade.enums import RunMode  # noqa: E402
from freqtrade.optimize.backtesting import Backtesting  # noqa: E402
from freqtrade.resolvers import StrategyResolver  # noqa: E402
from freqtrade.strategy import IStrategy  # noqa: E402

from trading_system.domain.decisions import RiskDecision, TradeProposal  # noqa: E402
from trading_system.domain.enums import PositionStatus, RiskOutcome, StrategyStatus  # noqa: E402
from trading_system.domain.execution import Position  # noqa: E402
from trading_system.domain.fundamentals import FundamentalAssessment  # noqa: E402
from trading_system.domain.intelligence import StrategyDefinition  # noqa: E402
from trading_system.domain.portfolio import PortfolioSnapshot  # noqa: E402
from trading_system.governance import owner  # noqa: E402
from trading_system.governance.states import RuleStamp, apply_transition  # noqa: E402
from trading_system.integrations.freqtrade.guard import research_allowed  # noqa: E402
from trading_system.integrations.freqtrade.pipeline import SyntheticBook  # noqa: E402
from trading_system.intelligence.fundamentals import (  # noqa: E402
    FundamentalsView,
    assess,
    load_policy,
)
from trading_system.persistence.db import make_engine, run_migrations  # noqa: E402
from trading_system.persistence.ledger import Ledger  # noqa: E402
from trading_system.risk import controls  # noqa: E402
from trading_system.strategies.promotion import PROMOTED  # noqa: E402
from trading_system.strategies.registry import load_registry  # noqa: E402

from .conftest import PAIRS, ROOT  # noqa: E402
from .test_conductor_contract import _instance  # noqa: E402

pytestmark = pytest.mark.contract

SHOCK_EVERY = 13  # hours; not a divisor of the 48 h cycle, so shocks hit every phase
STARTS = {"BTC/USDT": 60000.0, "ETH/USDT": 3000.0}
EXITS = {
    "target",
    "trend_break",
    "time_stop",
    "middle_band",
    "donchian_exit",
    "stop_loss",
    "trailing_stop_loss",
    "time_stop_fallback",
}


def _uptrend(pair: str, n: int = 1700, shocks: int = 0, same_phase: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(7 + len(pair))
    t = np.arange(n)
    phase = 0.0 if pair.startswith("BTC") or same_phase else 1.0
    log = 0.0008 * t + 0.02 * np.sin(2 * np.pi * t / 48 + phase) + rng.normal(0, 0.0005, n)
    if shocks:  # a −1% candle three hours running, every `shocks` hours: gap-free stop-outs
        step = np.zeros(n)
        for start in range(1081, n, shocks):
            step[start : start + 3] = -0.01
        log = log + np.cumsum(step)
    close = STARTS[pair] * np.exp(log)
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


@pytest.fixture
def research_config(offline_backtest_config: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(offline_backtest_config)
    for pair in PAIRS:
        _uptrend(pair).to_feather(Path(cfg["datadir"]) / f"{pair.replace('/', '_')}-1h.feather")
    cfg["fee"] = 0.001
    return cfg


@pytest.fixture
def shock_config(research_config: dict[str, Any]) -> dict[str, Any]:
    for pair in PAIRS:
        _uptrend(pair, shocks=SHOCK_EVERY).to_feather(
            Path(research_config["datadir"]) / f"{pair.replace('/', '_')}-1h.feather"
        )
    return research_config


def _conductor(config: dict[str, Any]) -> type[IStrategy]:
    return type(StrategyResolver.load_strategy(copy.deepcopy(config)))


def _run(
    config: dict[str, Any], cls: type[IStrategy], monkeypatch: pytest.MonkeyPatch
) -> tuple[list[dict[str, Any]], Any]:
    cfg = copy.deepcopy(config)
    cfg["strategy"] = cls.__name__
    monkeypatch.setattr(
        StrategyResolver,
        "_load_strategy",
        staticmethod(lambda strategy_name, config, extra_dir=None: _instance(cls, config)),
    )
    bt = Backtesting(cfg)
    bt.start()
    return list(bt.results["strategy"][cls.__name__]["trades"]), bt.strategylist[0]


def _decision_for(ledger: Ledger, trade: dict[str, Any]) -> RiskDecision:
    opened = pd.Timestamp(trade["open_date"]).to_pydatetime()
    key = TradeProposal.key_for(
        trade["enter_tag"], "1.0.0", trade["pair"], "1h", opened - timedelta(hours=1)
    )
    proposal = ledger.latest(TradeProposal, idempotency_key=key)
    assert proposal is not None, trade
    decision = ledger.latest(RiskDecision, proposal_id=proposal.id)
    assert decision is not None
    return decision


def test_research_backtest_trades_only_on_approved_decisions(
    research_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    trades, strat = _run(research_config, _conductor(research_config), monkeypatch)
    assert strat.research is True
    assert len(trades) >= 1
    ledger = strat.ledger
    for t in trades:
        assert t["enter_tag"] in strat.registry
        d = _decision_for(ledger, t)
        assert d.outcome is RiskOutcome.APPROVED
        lineage = ledger.lineage(d.id)  # raises if any link is missing
        assert lineage.strategy.strategy_key == t["enter_tag"]
        assert lineage.observation.pair == t["pair"]
        # the stop is respected: a loss never exceeds the 0.25% risk budget plus costs
        assert t["profit_abs"] >= -0.30, t
    closed = [p for p in ledger.current_positions() if p.status is PositionStatus.CLOSED]
    assert len(closed) == len(trades)  # every fill mirrored, entry and exit
    assert Path(strat.ledger_url.removeprefix("sqlite:///")).parent.name == "research"
    snaps = ledger.recorded_since(PortfolioSnapshot, pd.Timestamp("2025-01-01", tz="UTC"))
    assert len(snaps) >= 14 * 24 - 1  # one per candle over the 14-day backtest


def test_stops_cap_each_loss_at_the_risk_budget(
    shock_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    trades, _ = _run(shock_config, _conductor(shock_config), monkeypatch)
    stopped = [t for t in trades if t["exit_reason"] in {"stop_loss", "trailing_stop_loss"}]
    assert stopped, [t["exit_reason"] for t in trades]
    for t in stopped:
        # 0.25% of ~100 USDT equity; sizing already includes the round-trip fee
        assert -0.30 <= t["profit_abs"] < 0, t


def test_dry_run_mode_is_strict_and_makes_no_trades(
    research_config: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = copy.deepcopy(research_config) | {"runmode": RunMode.DRY_RUN}
    assert research_allowed(cfg) is False
    url = f"sqlite:///{tmp_path / 'dry.sqlite'}"
    run_migrations(url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", url)
    trades, strat = _run(cfg, _conductor(cfg), monkeypatch)
    assert strat.research is False and strat.ledger_url == url
    assert trades == []  # DRAFT strategies are never selected outside research


def test_emergency_stop_in_the_research_ledger_blocks_every_entry(
    research_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _conductor(research_config)
    asked: list[int] = []

    class Stopped(base):  # type: ignore[valid-type,misc]
        def _start_pipeline(self) -> None:
            super()._start_pipeline()
            first = pd.Timestamp("2025-01-01", tz="UTC").to_pydatetime()
            controls.set_emergency_stop(self.ledger, True, "contract test", first)

        def _decide_stake(self, **kw: Any) -> float:
            asked.append(1)
            return super()._decide_stake(**kw)  # type: ignore[no-any-return]

    trades, strat = _run(research_config, Stopped, monkeypatch)
    assert trades == [] and asked
    decisions = [
        d
        for d in strat.ledger.recorded_since(
            RiskDecision, pd.Timestamp("2025-01-01", tz="UTC").to_pydatetime()
        )
    ]
    assert decisions and all(d.outcome is not RiskOutcome.APPROVED for d in decisions)


def test_kill_switch_mid_candle_blocks_next_entry(
    research_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner stops inside candle t, after the stake was approved and decided: that
    approval is refused at confirmation and nothing is approved afterwards."""
    base = _conductor(research_config)
    stopped: list[tuple[str, datetime]] = []
    filled: list[int] = []

    class Stopping(base):  # type: ignore[valid-type,misc]
        def order_filled(
            self, pair: str, trade: Any, order: Any, current_time: Any, **kw: Any
        ) -> None:
            super().order_filled(pair, trade, order, current_time, **kw)
            if order.ft_order_side == trade.entry_side:
                filled.append(1)

        def _decide_stake(self, **kw: Any) -> float:
            stake: float = super()._decide_stake(**kw)
            if filled and stake > 0 and not stopped:  # one trade got through before
                at = pd.Timestamp(kw["current_time"]).to_pydatetime()
                owner.kill_switch(self.ledger, True, "contract test", at)
                stopped.append((kw["pair"], at))
            return stake

    trades, strat = _run(research_config, Stopping, monkeypatch)
    assert stopped
    pair, at = stopped[0]
    assert len(trades) == 1  # only the one before the stop
    opened = [pd.Timestamp(t["open_date"]) for t in trades]
    assert all(o < at for o in opened), (opened, at)
    assert not [t for t in trades if t["pair"] == pair and pd.Timestamp(t["open_date"]) >= at]
    decisions = strat.ledger.recorded_since(RiskDecision, at)
    approved = [d for d in decisions if d.outcome is RiskOutcome.APPROVED]
    # the one approval at or after the stop time is the one decided just before the stop
    assert len(approved) == 1 and approved[0].recorded_at == at
    after = [d for d in decisions if d.id != approved[0].id]
    assert any(d.proposal_id == approved[0].proposal_id for d in after)  # it was revoked
    assert all(
        d.outcome is not RiskOutcome.APPROVED
        and any(c.code == "EMERGENCY_STOP" and not c.passed for c in d.checks)
        for d in after
    )


def test_exits_fire_when_the_ledger_is_unreadable(
    research_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = _conductor(research_config)

    class Broken(base):  # type: ignore[valid-type,misc]
        def order_filled(
            self, pair: str, trade: Any, order: Any, current_time: Any, **kw: Any
        ) -> None:
            super().order_filled(pair, trade, order, current_time, **kw)
            if order.ft_order_side == trade.entry_side:  # break it right after the entry
                broken = Ledger(make_engine(f"sqlite:///{tmp_path / 'gone' / 'x.sqlite'}"))
                self.ledger = broken
                self.source._ledger = broken

    trades, _ = _run(research_config, Broken, monkeypatch)
    assert len(trades) == 1  # the gate fails closed afterwards: no second entry
    assert trades[0]["exit_reason"] in EXITS  # closed by its own rule, not at backtest end


def test_position_mirror_matches_freqtrade(
    research_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    trades, strat = _run(research_config, _conductor(research_config), monkeypatch)
    positions = strat.ledger.current_positions()
    assert len({p.freqtrade_trade_id for p in positions}) == len(trades) >= 1
    for p in positions:
        latest = strat.ledger.latest(Position, freqtrade_trade_id=p.freqtrade_trade_id)
        assert latest is not None and latest.status is PositionStatus.CLOSED


def test_research_section_restricts_only_research_runs(
    research_config: dict[str, Any],
) -> None:
    section = {"strategy": "vol-breakout", "params": {"donchian": 24.0}}
    strat = _conductor(research_config)(research_config | {"trading_system_research": section})
    assert set(strat.registry) == {"vol-breakout"}
    assert strat.registry["vol-breakout"].params["donchian"] == 24.0
    dry = research_config | {"runmode": RunMode.DRY_RUN, "trading_system_research": section}
    assert set(_conductor(research_config)(dry).registry) == {
        "trend-pullback",
        "range-reversion",
        "vol-breakout",
    }
    with pytest.raises(ValueError):
        _conductor(research_config)(
            research_config | {"trading_system_research": {"strategy": "grid-x"}}
        )


def test_ranking_in_backtests_sees_every_pair(
    research_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both pairs signal on the same candles; the trade must go to the top-ranked pair,
    not to whichever pair Freqtrade happens to process first."""
    from trading_system.integrations.freqtrade import pipeline as pl
    from trading_system.intelligence.selection import Candidate, Evidence, rank, top

    for pair in PAIRS:
        df = _uptrend(pair, same_phase=True)
        if pair == "BTC/USDT":  # thin BTC: 24h quote volume ≈ 7M, liquidity factor ≈ 0.7
            df["volume"] = 7e6 / 24 / df["close"] * np.linspace(0.95, 1.05, len(df))
        df.to_feather(Path(research_config["datadir"]) / f"{pair.replace('/', '_')}-1h.feather")
    trades, strat = _run(research_config, _conductor(research_config), monkeypatch)
    frames = {p: strat.analysed[p] for p in PAIRS}
    shared, winners = 0, set()
    for t in trades:
        candle = pd.Timestamp(t["open_date"]) - pd.Timedelta(hours=1)
        rows = {p: f[f["date"] == candle].iloc[0] for p, f in frames.items()}
        chosen = [p for p, r in rows.items() if r[pl.COL_SELECTED]]
        if len(chosen) < 2:
            continue
        shared += 1
        cands = [
            Candidate(
                pair=p,
                strategy_key=rows[p][pl.COL_SELECTED],
                regime=rows[p]["regime_label"],
                regime_confidence=float(rows[p]["regime_confidence"]),
                quote_vol_24h=float(rows[p]["quote_vol_24h"]),
                entry_price=float(rows[p]["close"]),
                stop=float(rows[p][pl.COL_STOP]),
                min_quote_volume_24h=5e6,
            )
            for p in chosen
        ]
        best = top(rank(cands, Evidence(), research=True), research=True)
        assert best is not None and t["pair"] == best.candidate.pair, (t, cands)
        winners.add(t["pair"])
    assert shared >= 1
    assert "ETH/USDT" in winners  # processed second, yet it wins when it ranks higher


def _paper_ledger(url: str) -> Ledger:
    """A ledger in which the owner promoted trend-pullback to PAPER, with holdout evidence."""
    ledger = Ledger(make_engine(url))
    item = load_registry(ROOT / "config" / "strategies")["trend-pullback"]
    at = datetime(2024, 1, 1, tzinfo=UTC)
    cv = ledger.record(item.config_version.model_copy(update={"recorded_at": at}))
    row = ledger.record(
        item.definition.model_copy(update={"recorded_at": at, "config_version_id": cv.id})
    )
    stamp = RuleStamp(rules_sha256=None, rules_signed=False, gate_thresholds_sha256=None)
    cells = [
        {
            "trend": regime,
            "volatility": volatility,
            "mean_r": 2.0,
            "trades": 100,
            "lower_bound_r": 2.0,
        }
        for regime in ("TREND_UP", "BREAKOUT")
        for volatility in ("LOW_VOLATILITY", "HIGH_VOLATILITY")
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
            reason="contract test",
            evidence={},
            stamp=stamp,
            event_kind=PROMOTED if promoted else "strategy.advanced",
            event_payload={"cells": cells} if promoted else None,
            now=at + timedelta(seconds=step),
        )
    return ledger


def test_paper_strategy_trades_in_dry_run_path(
    research_config: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = copy.deepcopy(research_config) | {"runmode": RunMode.DRY_RUN}
    url = f"sqlite:///{tmp_path / 'dry.sqlite'}"
    run_migrations(url)
    _paper_ledger(url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", url)
    base = _conductor(cfg)
    policy = load_policy(ROOT / "config/fundamentals/policy.yaml")

    class Clear(FundamentalsView):
        def assess(self, pair: str, at: datetime) -> FundamentalAssessment:
            return assess(pair, at, [], policy, research=True)

    class Offline(base):  # type: ignore[valid-type,misc]
        def _start_pipeline(self) -> None:
            # a backtest has no live ticker and no reviewed fundamentals files
            self.fundamentals = Clear(lambda: [], policy, research=False)
            super()._start_pipeline()
            self.source._market = SyntheticBook(
                self.dp.market, self.settings.half_spread, self.settings.est_slippage
            )
            # the data provider slices frames to the simulated time only in a backtest runmode;
            # without this every candle would read the last one
            self.dp._config = dict(self.dp._config) | {"runmode": RunMode.BACKTEST}

    trades, strat = _run(cfg, Offline, monkeypatch)
    assert strat.research is False and strat.ledger_url == url
    assert len(trades) >= 1
    assert {t["enter_tag"] for t in trades} == {"trend-pullback"}
    for t in trades:
        d = _decision_for(strat.ledger, t)
        assert d.outcome is RiskOutcome.APPROVED
        lineage = strat.ledger.lineage(d.id)
        assert lineage.strategy.status is StrategyStatus.PAPER


def test_suspension_stops_entries_next_candle(
    research_config: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The governance job moves the ledger row to SUSPENDED between two candles: from the
    next candle on there is no entry decision for that strategy; its open trade still exits
    by its own rule."""
    cfg = copy.deepcopy(research_config) | {"runmode": RunMode.DRY_RUN}
    url = f"sqlite:///{tmp_path / 'dry.sqlite'}"
    run_migrations(url)
    _paper_ledger(url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", url)
    base = _conductor(cfg)
    policy = load_policy(ROOT / "config/fundamentals/policy.yaml")
    suspended: list[datetime] = []

    class Clear(FundamentalsView):
        def assess(self, pair: str, at: datetime) -> FundamentalAssessment:
            return assess(pair, at, [], policy, research=True)

    class Suspending(base):  # type: ignore[valid-type,misc]
        def _start_pipeline(self) -> None:
            self.fundamentals = Clear(lambda: [], policy, research=False)
            super()._start_pipeline()
            self.source._market = SyntheticBook(
                self.dp.market, self.settings.half_spread, self.settings.est_slippage
            )
            self.dp._config = dict(self.dp._config) | {"runmode": RunMode.BACKTEST}

        def order_filled(
            self, pair: str, trade: Any, order: Any, current_time: Any, **kw: Any
        ) -> None:
            super().order_filled(pair, trade, order, current_time, **kw)
            if order.ft_order_side == trade.entry_side and not suspended:
                at = pd.Timestamp(current_time).to_pydatetime()
                row = self.ledger.latest(StrategyDefinition, strategy_key="trend-pullback")
                apply_transition(
                    self.ledger,
                    row,
                    StrategyStatus.SUSPENDED,
                    trigger="rules",
                    rule="suspend.expectancy",
                    reason="contract test",
                    evidence={},
                    stamp=RuleStamp(None, False, None),
                    event_kind="strategy.suspended",
                    now=at,
                )
                suspended.append(at)

    trades, strat = _run(cfg, Suspending, monkeypatch)
    assert suspended and len(trades) == 1
    assert trades[0]["enter_tag"] == "trend-pullback"
    assert trades[0]["exit_reason"] in EXITS  # its own exit, not the end of the backtest
    later = [
        p
        for p in strat.ledger.recorded_since(TradeProposal, suspended[0])
        if p.candle_open_time >= suspended[0]
    ]
    assert later == []  # no entry decision once the row is SUSPENDED


def _activate(ledger: Ledger, models_dir: Path, intercept: float) -> None:
    """An ACTIVE trade filter for trend-pullback whose prediction is ``intercept``."""
    import hashlib

    from trading_system.domain.enums import ModelStatus
    from trading_system.domain.models import ModelArtefact, ModelTransition
    from trading_system.domain.versions import ModelVersion
    from trading_system.governance.states import identity
    from trading_system.models.artefact import ArtefactDoc, canonical_bytes, predict

    row = ledger.latest(StrategyDefinition, strategy_key="trend-pullback")
    assert row is not None
    spec = identity(ledger, row)
    doc = ArtefactDoc.model_validate(
        {
            "format": "ts-model/1",
            "kind": "linear",
            "use": "trade_filter",
            "features": ["rsi14"],
            "linear": {"intercept": intercept, "coef": [0.0], "mean": [50.0], "scale": [1.0]},
        }
    )
    data = canonical_bytes(doc)
    sha = hashlib.sha256(data).hexdigest()
    at = datetime(2024, 1, 1, 1, tzinfo=UTC)
    model = ModelVersion(
        recorded_at=at,
        name="linear-filter-trend-pullback",
        version="1.0.0",
        kind="ml",
        code_hash="c" * 64,
    )
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / f"m-{sha[:8]}.json").write_bytes(data)
    art = ModelArtefact(
        recorded_at=at,
        model_version_id=model.id,
        name=model.name,
        version=model.version,
        use="trade_filter",
        rung="linear",
        strategy_key="trend-pullback",
        spec_hash=spec,
        features=["rsi14"],
        artefact_name=f"m-{sha[:8]}.json",
        artefact_sha256=sha,
        data_from=at - timedelta(days=100),
        data_to=at,
        embargo_hours=168,
        hyperparameters={},
        engine_version="test",
        sample=[{"inputs": [55.0], "prediction": predict(doc, [55.0])}],
    )
    ledger.record_all([model, art])
    S = ModelStatus
    path = (S.RESEARCH, S.CANDIDATE, S.VALIDATED, S.ACTIVE)
    for step, (frm, to) in enumerate(zip(path, path[1:], strict=False), start=1):
        ledger.record(
            ModelTransition(
                recorded_at=at + timedelta(minutes=step),
                model_version_id=model.id,
                strategy_key="trend-pullback",
                spec_hash=spec,
                name=model.name,
                version=model.version,
                from_status=frm,
                to_status=to,
                trigger="owner",
                rule="model.test",
                reason="contract test",
                rules_sha256=None,
                rules_signed=False,
                evidence={},
            )
        )


@pytest.mark.parametrize(
    ("intercept", "emergency"), [(5.0, False), (-5.0, False), (5.0, True)], ids=str
)
def test_active_filter_in_dry_run_pipeline(
    research_config: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    intercept: float,
    emergency: bool,
) -> None:
    """Dry-run with an ACTIVE filter read from ``TRADING_SYSTEM_MODELS_DIR``: a kept candidate
    still goes to the RiskEngine and trades only on its approval; a veto means no entry, and
    a kept candidate the engine refuses (emergency stop) does not trade either."""
    from trading_system.domain.events import SystemEvent
    from trading_system.integrations.freqtrade.pipeline import FILTER_EVENT
    from trading_system.models.artefact import MODELS_DIR_ENV

    cfg = copy.deepcopy(research_config) | {"runmode": RunMode.DRY_RUN}
    url = f"sqlite:///{tmp_path / 'dry.sqlite'}"
    run_migrations(url)
    ledger = _paper_ledger(url)
    _activate(ledger, tmp_path / "models", intercept)
    if emergency:
        controls.set_emergency_stop(ledger, True, "contract test", datetime(2024, 1, 2, tzinfo=UTC))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv(MODELS_DIR_ENV, str(tmp_path / "models"))
    base = _conductor(cfg)
    policy = load_policy(ROOT / "config/fundamentals/policy.yaml")

    class Clear(FundamentalsView):
        def assess(self, pair: str, at: datetime) -> FundamentalAssessment:
            return assess(pair, at, [], policy, research=True)

    class Offline(base):  # type: ignore[valid-type,misc]
        def _start_pipeline(self) -> None:
            self.fundamentals = Clear(lambda: [], policy, research=False)
            super()._start_pipeline()
            self.source._market = SyntheticBook(
                self.dp.market, self.settings.half_spread, self.settings.est_slippage
            )
            self.dp._config = dict(self.dp._config) | {"runmode": RunMode.BACKTEST}

    trades, strat = _run(cfg, Offline, monkeypatch)
    assert strat.research is False and strat.source._models_dir == tmp_path / "models"
    applied = strat.ledger.recorded_since(
        SystemEvent, datetime(2024, 1, 1, tzinfo=UTC), kind=FILTER_EVENT
    )
    assert applied, "the ACTIVE filter was never applied"
    marks = [(e.payload["strategy"], e.payload["pair"], e.payload["candle_open"]) for e in applied]
    assert len(marks) == len(set(marks))  # once per strategy, pair and candle
    assert {e.payload["kept"] for e in applied} == {intercept > 0}
    assert {e.payload["fallback"] for e in applied} == {None}
    if intercept < 0:
        assert trades == []
        assert strat.ledger.latest(TradeProposal) is None  # vetoed before any proposal
        return
    decisions = strat.ledger.recorded_since(RiskDecision, datetime(2024, 1, 1, tzinfo=UTC))
    assert decisions  # every kept candidate went to the risk engine
    if emergency:
        assert trades == []
        assert all(d.outcome is not RiskOutcome.APPROVED for d in decisions)
        return
    assert len(trades) >= 1
    kept = {(e.payload["pair"], e.payload["candle_open"]) for e in applied}
    for t in trades:
        d = _decision_for(strat.ledger, t)
        assert d.outcome is RiskOutcome.APPROVED
        signal = pd.Timestamp(t["open_date"]).to_pydatetime() - timedelta(hours=1)
        assert (t["pair"], signal.isoformat()) in kept
