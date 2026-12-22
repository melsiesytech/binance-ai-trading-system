"""ConductorStrategy — the single Freqtrade strategy of this project (ADR-0001).

A thin adapter: all decisions belong to the ``trading_system`` package.
  * populate_indicators runs the research pipeline (features → regime → strategy signals →
    selection) on closed candles; populate_entry_trend signals where a strategy was
    selected, with ``enter_tag`` = the strategy key,
  * custom_stake_amount returns the risk engine's approved notional for this pair and
    signal candle, else 0 (Freqtrade then skips the trade): the proposal goes through
    ``RiskGate.assess`` on every call,
  * in dry-run an ACTIVE trade-filter model (read-only, from ``default_models_dir()``) may
    veto the top candidate before the gate; it never adds, sizes or approves a trade,
  * confirm_trade_entry re-checks the final amount × rate against that approval,
  * custom_stoploss / custom_exit use the opening strategy's stop and exit rules from the
    trade and the analysed candles only, never the ledger or the gate,
  * order_filled mirrors fills into the ledger.

Research mode (DRAFT strategies may trade) only in a dry-run backtest
(``guard.research_allowed``), with a fresh ledger at ``user_data/research/<run-id>.sqlite``.
Dry-run uses ``DATABASE_URL`` and PAPER (legacy VALIDATED) strategies only. Every call into
decision code is wrapped fail-closed. The constructor refuses to run with an unsafe merged
Freqtrade configuration.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import structlog
from freqtrade.persistence import Order, Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute
from pandas import DataFrame

from trading_system.config.risk import load_risk_config
from trading_system.config.settings import load_app_settings
from trading_system.domain.events import SystemEvent
from trading_system.integrations.freqtrade import pipeline as pl
from trading_system.integrations.freqtrade.fail_closed import fail_closed
from trading_system.integrations.freqtrade.guard import (
    load_allowlist,
    research_allowed,
    validate_freqtrade_config,
)
from trading_system.integrations.freqtrade.risk_bridge import NoProposals, RiskBridge
from trading_system.integrations.freqtrade.views import FreqtradeWallet
from trading_system.intelligence.fundamentals import FundamentalsView, file_loader, load_policy
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.selection import load_evidence
from trading_system.models.artefact import default_models_dir
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.risk.service import RiskGate
from trading_system.strategies.grammar.compile import registry_item
from trading_system.strategies.grammar.model import GrammarSpec
from trading_system.strategies.registry import load_registry, with_params

# <root>/user_data/strategies/ConductorStrategy.py -> <root>/config
CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
REFERENCE_PAIR = "BTC/USDT"
_log = structlog.get_logger(__name__)


class ConductorStrategy(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1h"
    can_short = False
    minimal_roi: dict[str, float] = {}
    # Backstop only: the strategy's own stop (≤ 4.5% below entry) is set by custom_stoploss
    # right after the entry fills. If that ever fails, Freqtrade's stop still caps the loss.
    stoploss = -0.05
    use_custom_stoploss = True
    process_only_new_candles = True
    startup_candle_count = 1000  # 4h EMA200 needs 800 1h candles
    use_exit_signal = True

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.risk_config = load_risk_config(CONFIG_DIR / "risk" / "provisional.yaml")
        self.allowlist = load_allowlist(CONFIG_DIR / "freqtrade" / "pairs.json")
        validate_freqtrade_config(config, self.risk_config, self.allowlist)
        self.research = research_allowed(config)
        self.registry = self._research_registry(load_registry(CONFIG_DIR / "strategies"))
        self.regime_config = load_regime_config(CONFIG_DIR / "intelligence" / "regime.yaml")
        self.settings = pl.load_research_settings(CONFIG_DIR / "intelligence" / "research.yaml")
        evidence_file = self.settings.evidence_file
        self.evidence = load_evidence(
            None if evidence_file is None else (CONFIG_DIR.parent / evidence_file)
        )
        # block-only fundamentals; research loads them now, so a bad file stops the backtest
        self.fundamentals = FundamentalsView(
            file_loader(
                CONFIG_DIR / "fundamentals", Path(config["user_data_dir"]) / "fundamentals"
            ),
            load_policy(CONFIG_DIR / "fundamentals" / "policy.yaml"),
            research=self.research,
        )
        self.ledger: Ledger | None = None
        # research: each pair's full analysed frame, so ranking at candle t sees every pair
        # (Freqtrade's backtest slices other pairs' frames only when it reaches them)
        self.analysed: dict[str, DataFrame] = {}
        self.ledger_url: str | None = None
        self.source: Any = NoProposals()
        self.risk_bridge = RiskBridge(self.source, self.timeframe)

    def _research_registry(self, registry: dict[str, Any]) -> dict[str, Any]:
        """``validate`` restricts a research run to one strategy and may vary its parameters
        (config section ``trading_system_research``). The section may carry ``grammar``, a
        rule-block spec as JSON data: the registry is then that one spec (parsed by pydantic,
        never imported or executed); a non-confirmable or invalid spec raises, so the backtest
        does not start. Ignored outside research mode."""
        section = self.config.get("trading_system_research")
        if not self.research or not section:
            return registry
        params = dict(section.get("params") or {})
        grammar = section.get("grammar")
        if grammar is not None:
            doc = GrammarSpec.model_validate_json(json.dumps(grammar))
            requested = section.get("strategy")
            if requested is not None and requested != doc.key:
                raise ValueError(f"strategy {requested!r} does not match grammar key {doc.key!r}")
            item = registry_item(doc, params)
            if not getattr(item.spec, "confirmable", False):
                raise ValueError(f"grammar spec {doc.key!r} reads research-only features")
            return {doc.key: item}
        key = section["strategy"]
        if key not in registry:
            raise ValueError(f"unknown strategy {key!r} in trading_system_research")
        return {key: with_params(registry[key], params)}

    # --- start-up ------------------------------------------------------------------------
    RETRY_EVERY = timedelta(minutes=1)

    def bot_start(self, **kwargs: Any) -> None:
        self._start_attempts = 0
        self._last_attempt: datetime | None = None
        self._try_start(None)

    def _try_start(self, now: datetime | None) -> bool:
        self._start_attempts += 1
        self._last_attempt = now
        try:
            self._start_pipeline()
            return True
        except Exception as exc:  # fail closed: no pipeline, no proposals, no entries
            _log.error("pipeline_start_failed", error=f"{type(exc).__name__}: {exc}"[:500])
            self.source = NoProposals()
            self.risk_bridge = RiskBridge(self.source, self.timeframe)
            return False

    def _ensure_pipeline(self, now: datetime) -> None:
        """Dry-run only: after a failed start (for example the database came up after the
        bot on a reboot), retry at most once a minute. Until it connects there are no
        proposals, so no entries. Research runs never retry."""
        if self.research or not isinstance(self.source, NoProposals):
            return
        if not hasattr(self, "_start_attempts"):
            return  # bot_start has not run
        if self._last_attempt is not None and now - self._last_attempt < self.RETRY_EVERY:
            return
        if self._try_start(now) and getattr(self, "ledger", None) is not None:
            fail_closed(None)(self.ledger.record)(
                SystemEvent(
                    recorded_at=now,
                    kind="ops.pipeline_connected",
                    payload={"attempts": self._start_attempts},
                )
            )

    def _ledger_url(self) -> str | None:
        if self.research:
            run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
            folder = Path(self.config["user_data_dir"]) / "research"
            folder.mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{folder / f'{run_id}.sqlite'}"
            run_migrations(url)
            return url
        if (
            self.config.get("runmode") is not None
            and str(getattr(self.config["runmode"], "value", self.config["runmode"])) == "dry_run"
        ):
            return load_app_settings().database_url.get_secret_value()
        return None  # hyperopt, plotting, ...: no proposals

    def _start_pipeline(self) -> None:
        url = self._ledger_url()
        if url is None:
            return
        self.ledger_url = url
        # a research run's own SQLite ledger is scratch: no disk sync per commit
        self.ledger = Ledger(make_engine(url, durable=not self.research))
        gate = RiskGate(
            self.ledger,
            self.risk_config,
            self.allowlist,
            trading_mode="paper",
            research=self.research,
        )
        market: pl.MarketView
        if self.research:
            market = pl.SyntheticBook(
                self.dp.market, self.settings.half_spread, self.settings.est_slippage
            )
        else:
            market = pl.TickerBook(self.dp.market, self.dp.ticker, self.settings.est_slippage)
        self.source = pl.PipelineProposalSource(
            self.ledger,
            gate,
            self.registry,
            self._ranking_frame,
            FreqtradeWallet(self.wallets, self.config["stake_currency"], self._frame),
            market,
            self.config["exchange"]["pair_whitelist"],
            timeframe=self.timeframe,
            evidence=self.evidence,
            min_quote_volume_24h=self.regime_config.min_quote_volume_24h,
            fundamentals=self.fundamentals,
            # dry-run only: an ACTIVE model may veto a candidate; never in research runs
            models_dir=None if self.research else default_models_dir(),
        )
        self.risk_bridge = RiskBridge(self.source, self.timeframe)

    def _ranking_frame(self, pair: str) -> DataFrame | None:
        """Research: the cached full frame (the pipeline reads only rows up to the signal
        candle, and analysis is causal). Dry-run: Freqtrade's latest analysed frame."""
        if self.research:
            return self.analysed.get(pair)
        return self._frame(pair)

    def bot_loop_start(self, current_time: datetime, **kwargs: Any) -> None:
        """Measure the portfolio once per candle, independent of proposals. A failure is
        logged; the next proposal then measures it, or the gate fails closed."""
        self._ensure_pipeline(current_time)
        if isinstance(self.source, pl.PipelineProposalSource):
            fail_closed(None)(self.source.record_snapshot)(current_time)

    def _frame(self, pair: str) -> DataFrame | None:
        frame, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        return frame if isinstance(frame, DataFrame) and not frame.empty else None

    # --- signals (vectorised) -------------------------------------------------------
    def _analyse(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        reference = None
        if metadata["pair"] != REFERENCE_PAIR and self.dp is not None:
            whitelist = self.config["exchange"]["pair_whitelist"]
            if REFERENCE_PAIR in whitelist:
                reference = self.dp.get_pair_dataframe(REFERENCE_PAIR, self.timeframe)
        registry, evidence = self.registry, self.evidence
        if not self.research and isinstance(self.source, pl.PipelineProposalSource):
            # dry-run: eligibility and evidence come from the ledger (owner promotions)
            now = datetime.now(UTC)
            registry = self.source.current_registry(now)
            evidence = self.source.current_evidence(now)
        return pl.analyse(
            dataframe,
            registry,
            self.regime_config,
            research=self.research,
            evidence=evidence,
            reference_1h=reference,
        )

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        try:
            result = self._analyse(dataframe, metadata)
            if self.research:
                self.analysed[metadata["pair"]] = result
            return result
        except Exception as exc:  # fail closed: no selection on any candle
            _log.error("analyse_failed", pair=metadata.get("pair"), error=str(exc)[:500])
            dataframe[pl.COL_SELECTED] = ""
            return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = None
        if pl.COL_SELECTED in dataframe:
            chosen = dataframe[pl.COL_SELECTED].fillna("") != ""
            dataframe.loc[chosen, "enter_long"] = 1
            dataframe.loc[chosen, "enter_tag"] = dataframe.loc[chosen, pl.COL_SELECTED]
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        return dataframe

    # --- decision points (per entry attempt) ---------------------------------------
    def _decide_stake(self, **kw: Any) -> float:
        return self.risk_bridge.stake(
            kw["pair"], kw["current_time"], kw["proposed_stake"], kw["min_stake"], kw["max_stake"]
        )

    def _decide_entry(self, **kw: Any) -> bool:
        return self.risk_bridge.confirm(kw["pair"], kw["amount"], kw["rate"], kw["current_time"])

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: float | None,
        max_stake: float,
        leverage: float,
        entry_tag: str | None,
        side: str,
        **kwargs: Any,
    ) -> float:
        return fail_closed(0.0)(self._decide_stake)(
            pair=pair,
            current_time=current_time,
            current_rate=current_rate,
            proposed_stake=proposed_stake,
            min_stake=min_stake,
            max_stake=max_stake,
            entry_tag=entry_tag,
            side=side,
        )

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: str | None,
        side: str,
        **kwargs: Any,
    ) -> bool:
        return fail_closed(False)(self._decide_entry)(
            pair=pair,
            order_type=order_type,
            amount=amount,
            rate=rate,
            time_in_force=time_in_force,
            current_time=current_time,
            entry_tag=entry_tag,
            side=side,
        )

    # --- exits: trade + analysed candles only (no ledger, no gate) --------------------
    def _view(self, trade: Trade, now: datetime) -> Any:
        stop = trade.get_custom_data("ts_stop")
        if stop is None:
            stop = trade.open_rate * (1 + self.stoploss)
        return pl.trade_view(
            trade.open_rate,
            float(stop),
            trade.get_custom_data("ts_target"),
            trade.open_date_utc,
            now,
            self._frame(trade.pair),
        )

    def _last_row(self, pair: str) -> dict[str, Any] | None:
        frame = self._frame(pair)
        return None if frame is None else frame.iloc[-1].to_dict()

    def _stop_level(
        self, trade: Trade, current_time: datetime, current_rate: float
    ) -> float | None:
        if trade.get_custom_data("ts_stop") is None:
            return None  # keep Freqtrade's backstop
        view = self._view(trade, current_time)
        item = self.registry.get(trade.enter_tag or "")
        row = self._last_row(trade.pair)
        level = view.stop if item is None or row is None else pl.stop_for(item, view, row)
        return float(stoploss_from_absolute(level, current_rate))

    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs: Any,
    ) -> float | None:
        return fail_closed(cast(float | None, None))(self._stop_level)(
            trade, current_time, current_rate
        )

    def _exit_reason(self, trade: Trade, current_time: datetime) -> str | None:
        item = self.registry.get(trade.enter_tag or "")
        view = self._view(trade, current_time)
        row = self._last_row(trade.pair)
        if item is None or row is None:
            return pl.fallback_exit(item, view.hours_open)
        return pl.exit_for(item, view, row)

    def _fallback_exit(self, trade: Trade, current_time: datetime) -> str | None:
        hours = (current_time - trade.open_date_utc).total_seconds() / 3600
        return pl.fallback_exit(self.registry.get(trade.enter_tag or ""), hours)

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs: Any,
    ) -> str | None:
        try:
            return self._exit_reason(trade, current_time)
        except Exception as exc:  # the strategy's rule failed: never hold forever
            _log.error("custom_exit_failed", pair=pair, error=str(exc)[:500])
            return fail_closed(cast(str | None, None))(self._fallback_exit)(trade, current_time)

    # --- fills: remember the stop on the trade, mirror into the ledger ----------------
    def order_filled(
        self, pair: str, trade: Trade, order: Order, current_time: datetime, **kwargs: Any
    ) -> None:
        if order.ft_order_side == trade.entry_side:
            fail_closed(None)(self._remember_levels)(trade)
            fail_closed(None)(self._record_entry)(trade, order, current_time)
        elif order.ft_order_side == trade.exit_side:
            fail_closed(None)(self._record_exit)(trade, order, current_time)

    def _signal_row(self, trade: Trade) -> dict[str, Any]:
        frame = self._frame(trade.pair)
        signal = self.risk_bridge.signal_candle(trade.open_date_utc)
        if frame is None:
            raise LookupError(f"no analysed candles for {trade.pair}")
        hit = frame[frame["date"] == signal]
        if hit.empty:
            raise LookupError(f"no signal candle {signal.isoformat()} for {trade.pair}")
        return dict(hit.iloc[-1].to_dict())

    def _remember_levels(self, trade: Trade) -> None:
        row = self._signal_row(trade)
        trade.set_custom_data("ts_stop", float(row[pl.COL_STOP]))
        target = float(row[pl.COL_TARGET])
        trade.set_custom_data("ts_target", target if target == target else None)

    def _record_entry(self, trade: Trade, order: Order, now: datetime) -> None:
        if not isinstance(self.source, pl.PipelineProposalSource):
            return
        price, amount = order.safe_price, order.safe_filled
        self.source.record_entry(
            trade_id=int(trade.id),
            order_id=str(order.order_id or f"{trade.id}-entry"),
            pair=trade.pair,
            tag=str(trade.enter_tag),
            signal_candle=self.risk_bridge.signal_candle(trade.open_date_utc),
            price=price,
            amount=amount,
            fee=(trade.fee_open or 0.0) * price * amount,
            stop=float(trade.get_custom_data("ts_stop") or trade.stop_loss),
            at=now,
        )

    def _record_exit(self, trade: Trade, order: Order, now: datetime) -> None:
        if not isinstance(self.source, pl.PipelineProposalSource):
            return
        price, amount = order.safe_price, order.safe_filled
        self.source.record_exit(
            trade_id=int(trade.id),
            order_id=str(order.order_id or f"{trade.id}-exit"),
            pair=trade.pair,
            price=price,
            amount=amount,
            fee=(trade.fee_close or 0.0) * price * amount,
            realised_pnl=trade.calc_profit(price, amount),
            at=now,
        )
