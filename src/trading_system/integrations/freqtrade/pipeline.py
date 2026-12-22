"""The Phase 5 research pipeline behind ConductorStrategy (ARCHITECTURE.md, ADR-0001).

    closed 1h candles → features → regime → strategy signals → selection (``analyse``)
    → ranking across pairs → ACTIVE model veto → lineage records → ``RiskGate.assess``
    (``PipelineProposalSource``)

This module does not import Freqtrade. ConductorStrategy hands it plain callables and
values (analysed frames, wallet numbers, market metadata), so everything here runs in
unit and integration tests. The risk gate is called on every ``decision_for``: there is
no other path from a signal to a stake.

Outside research mode an ACTIVE trade-filter model (Phase 12) may only remove the top
candidate: it never adds one, and never changes a stop, a size or a score. With no ACTIVE
model the rules decide; an ACTIVE model that cannot be applied means no new entry (D-95).

Exit helpers (``stop_for``, ``exit_for``) use only the trade and the analysed row: never
the ledger or the gate, so exits keep working when those fail.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from trading_system.data import quality
from trading_system.domain.decisions import Opportunity, RiskDecision, TradeProposal
from trading_system.domain.enums import (
    DataQualityStatus,
    OrderSide,
    OrderStatus,
    PositionStatus,
    RegimeLabel,
)
from trading_system.domain.events import SystemEvent
from trading_system.domain.execution import Fill, Order, Position
from trading_system.domain.fundamentals import FundamentalAssessment
from trading_system.domain.intelligence import (
    FeatureSnapshot,
    RegimeClassification,
    StrategyDefinition,
    StrategyEvaluation,
)
from trading_system.domain.market import MarketObservation, TradingPair
from trading_system.domain.models import FILTER_EVENT
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.domain.risk_inputs import MarketSnapshot
from trading_system.domain.types import fit_scale
from trading_system.domain.versions import ConfigVersion, ModelVersion
from trading_system.features.pipeline import (
    FEATURE_COLUMNS,
    FEATURE_SET_VERSION,
    build_features,
    resample_4h,
)
from trading_system.features.state import build_state
from trading_system.governance.states import identity
from trading_system.intelligence.fundamentals import FundamentalsView
from trading_system.intelligence.regime.rules import RULESET, RegimeConfig, classify, evidence_for
from trading_system.intelligence.selection import Candidate, Evidence, Ranked, rank, select, top
from trading_system.intelligence.settings import (  # noqa: F401
    ResearchSettings,
    load_research_settings,
)
from trading_system.models.artefact import load_artefact, predict
from trading_system.models.inputs import model_inputs
from trading_system.models.registry import active_filter
from trading_system.persistence.ledger import Ledger
from trading_system.portfolio.correlation import pair_correlations
from trading_system.portfolio.snapshot import ClosedTrade, MarkedPosition, build_snapshot
from trading_system.risk import controls
from trading_system.risk.service import RiskGate
from trading_system.strategies.base import TradeView
from trading_system.strategies.promotion import evidence_for as promotion_evidence
from trading_system.strategies.registry import RegistryItem

COL_SELECTED = "ts_selected"
COL_STOP = "ts_stop"
COL_TARGET = "ts_target"
_SIGNAL_COLUMNS = ("entry", "stop", "target")
_log = logging.getLogger(__name__)
_FILTER_MEMORY = timedelta(days=2)  # how long a candle's recorded filter result is kept


def sig_col(key: str, column: str) -> str:
    return f"{key}__{column}"


def _d(value: float) -> Decimal:
    """A Freqtrade float as the Decimal the ledger stores. Products of floats (a fee is
    fee rate × price × amount) can print with more than the ledger's 18 decimal places,
    e.g. 0.0070465200000000006, which the ledger refuses; that float noise is rounded
    half-even to 18 places. Values with 18 places or fewer are returned unchanged."""
    if not math.isfinite(value):
        raise ValueError(f"not a finite number: {value!r}")
    return fit_scale(Decimal(repr(float(value))))


# --- analysis (vectorised, causal) -----------------------------------------------------


def analyse(
    df_1h: pd.DataFrame,
    registry: Mapping[str, RegistryItem],
    regime_cfg: RegimeConfig,
    *,
    research: bool,
    evidence: Evidence,
    reference_1h: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Features, regime, every strategy's signal columns (``<key>__<column>``) and the
    selected strategy per closed candle (``ts_selected``, '' when none)."""
    out = classify(build_features(df_1h, resample_4h(df_1h), reference_1h), regime_cfg)
    out = _with_state(out, df_1h, registry, reference_1h)
    for key, item in registry.items():
        sig = item.spec.signals(out, item.params)
        for column in sig.columns:
            out[sig_col(key, column)] = sig[column].to_numpy()
    out[COL_SELECTED] = ""
    out[COL_STOP] = math.nan
    out[COL_TARGET] = math.nan
    entries = out[[sig_col(k, "entry") for k in registry]].any(axis=1)
    for i in out.index[entries]:
        row = out.loc[i]
        chosen = select(row, _signals(row, registry), registry, research, evidence).strategy_key
        if chosen is not None:
            out.loc[i, COL_SELECTED] = chosen
            out.loc[i, COL_STOP] = row[sig_col(chosen, "stop")]
            out.loc[i, COL_TARGET] = row[sig_col(chosen, "target")]
    return out


def _with_state(
    out: pd.DataFrame,
    df_1h: pd.DataFrame,
    registry: Mapping[str, RegistryItem],
    reference_1h: pd.DataFrame | None,
) -> pd.DataFrame:
    """Add the ``st_*`` columns the registry's specs read (grammar specs), merged on
    ``date``. A research-only column makes ``build_state`` raise ``ValueError``: the caller
    selects nothing (fail closed). Specs that read no state column change nothing."""
    wanted: set[str] = set()
    for item in registry.values():
        features = getattr(item.spec, "features", None) or ()
        wanted |= {c for c in features if str(c).startswith("st_")}
    wanted -= set(out.columns)
    if not wanted:
        return out
    state = build_state(df_1h, reference_1h=reference_1h, columns=sorted(wanted))
    merged = out.merge(state[["date", *sorted(wanted)]], on="date", how="left", validate="1:1")
    merged.index = out.index
    return merged


def _signals(row: Mapping[str, Any], registry: Iterable[str]) -> dict[str, dict[str, Any]]:
    return {
        k: {
            "entry": bool(row[sig_col(k, "entry")]),
            "stop": row[sig_col(k, "stop")],
            "target": row[sig_col(k, "target")],
        }
        for k in registry
    }


def _row_at(frame: pd.DataFrame | None, candle_open: datetime) -> pd.Series | None:
    if frame is None or frame.empty:
        return None
    hit = frame[frame["date"] == pd.Timestamp(candle_open)]
    return None if hit.empty else hit.iloc[-1]


# --- exits (no ledger, no gate) --------------------------------------------------------


def strategy_row(row: Mapping[str, Any], key: str) -> dict[str, Any]:
    """The analysed row as the strategy sees it: its own ``<key>__`` columns unprefixed."""
    prefix = f"{key}__"
    out = dict(row)
    for name, value in row.items():
        if isinstance(name, str) and name.startswith(prefix):
            out[name[len(prefix) :]] = value
    return out


def stop_for(item: RegistryItem, trade: TradeView, row: Mapping[str, Any]) -> float:
    trail = item.spec.trailing_stop(trade, strategy_row(row, item.spec.key), item.params)
    if trail is None or not math.isfinite(trail):
        return trade.stop
    return max(trade.stop, trail)


def exit_for(item: RegistryItem, trade: TradeView, row: Mapping[str, Any]) -> str | None:
    return item.spec.exit_reason(trade, strategy_row(row, item.spec.key), item.params)


FALLBACK_MAX_HOURS = 168.0
"""If the opening strategy is unknown (no tag, registry changed), a trade still closes
after a week: longer than any baseline's own time stop."""


def trade_view(
    open_rate: float,
    stop: float,
    target: float | None,
    opened_at: datetime,
    now: datetime,
    frame: pd.DataFrame | None,
) -> TradeView:
    """What a strategy may know about its open trade: closed candles since entry only."""
    highest = open_rate
    if frame is not None and not frame.empty:
        held = frame[
            (frame["date"] >= pd.Timestamp(opened_at))
            & (frame["date"] + pd.Timedelta(hours=1) <= pd.Timestamp(now))
        ]
        if not held.empty:
            highest = max(open_rate, float(held["close"].max()))
    return TradeView(
        entry_price=open_rate,
        stop=stop,
        target=target if target is not None and math.isfinite(target) else None,
        hours_open=(now - opened_at).total_seconds() / 3600,
        highest_close=highest,
    )


def fallback_exit(item: RegistryItem | None, hours_open: float) -> str | None:
    """Used when the strategy's own exit cannot be evaluated: its time stop, else a week."""
    if item is not None and hours_open >= item.params["max_hours"]:
        return "time_stop"
    if hours_open >= FALLBACK_MAX_HOURS:
        return "time_stop_fallback"
    return None


# --- market and wallet views ----------------------------------------------------------

MarketInfo = Callable[[str], Mapping[str, Any]]


def trading_pair(market: Mapping[str, Any]) -> TradingPair:
    """From a ccxt market (Binance: TICK_SIZE precision, so precision values are steps)."""
    return TradingPair(
        pair=market["symbol"],
        base=market["base"],
        quote=market["quote"],
        price_step=_d(market["precision"]["price"]),
        amount_step=_d(market["precision"]["amount"]),
        min_notional=_d(market["limits"]["cost"]["min"]),
    )


class MarketView(Protocol):
    def snapshot(
        self, pair: str, candle_open: datetime, close: float, status: DataQualityStatus
    ) -> MarketSnapshot: ...


@dataclass(frozen=True)
class SyntheticBook:
    """Backtests have no order book: bid/ask = close ∓ an assumed half-spread."""

    market_info: MarketInfo
    half_spread: float
    est_slippage: float

    def snapshot(
        self, pair: str, candle_open: datetime, close: float, status: DataQualityStatus
    ) -> MarketSnapshot:
        c, h = _d(close), _d(self.half_spread)
        return MarketSnapshot(
            pair=trading_pair(self.market_info(pair)),
            timeframe="1h",
            quality=status,
            last_closed_candle_open=candle_open,
            bid=c * (1 - h),
            ask=c * (1 + h),
            est_slippage=_d(self.est_slippage),
            fundamental_flags={},
        )


@dataclass(frozen=True)
class TickerBook:
    """Dry-run: bid/ask from Freqtrade's (public) ticker."""

    market_info: MarketInfo
    ticker: Callable[[str], Mapping[str, Any]]
    est_slippage: float

    def snapshot(
        self, pair: str, candle_open: datetime, close: float, status: DataQualityStatus
    ) -> MarketSnapshot:
        t = self.ticker(pair)
        bid, ask = t.get("bid"), t.get("ask")
        if not isinstance(bid, int | float) or not isinstance(ask, int | float):
            raise ValueError(f"no bid/ask for {pair}")
        return MarketSnapshot(
            pair=trading_pair(self.market_info(pair)),
            timeframe="1h",
            quality=status,
            last_closed_candle_open=candle_open,
            bid=_d(bid),
            ask=_d(ask),
            est_slippage=_d(self.est_slippage),
            fundamental_flags={},
        )


class WalletView(Protocol):
    def cash(self) -> Decimal: ...
    def open_positions(self, now: datetime) -> list[MarkedPosition]: ...
    def closed_trades(self) -> list[ClosedTrade]: ...
    def fees_paid(self) -> Decimal: ...
    def open_trade_ids(self) -> set[int]: ...


FrameProvider = Callable[[str], pd.DataFrame | None]


# --- the proposal source -----------------------------------------------------------------


class PipelineProposalSource:
    """``ProposalSource`` for the RiskBridge: the selected, top-ranked candidate of a closed
    candle becomes a ``TradeProposal`` with its full lineage, then goes to the gate."""

    def __init__(
        self,
        ledger: Ledger,
        gate: RiskGate,
        registry: Mapping[str, RegistryItem],
        frames: FrameProvider,
        wallet: WalletView,
        market: MarketView,
        pairs: Iterable[str],
        *,
        timeframe: str = "1h",
        evidence: Evidence | None = None,
        min_quote_volume_24h: float = 5_000_000.0,
        fundamentals: FundamentalsView,
        models_dir: Path | None = None,
    ) -> None:
        self._ledger = ledger
        self._gate = gate
        self._registry = dict(registry)
        self._frames = frames
        self._wallet = wallet
        self._market = market
        self._pairs = tuple(pairs)
        self._tf = timeframe
        self._candle = quality.timeframe_delta(timeframe).to_pytimedelta()
        self._evidence = evidence or Evidence()
        self._research = gate.research
        self._min_quote_volume = min_quote_volume_24h
        self._fundamentals = fundamentals
        if fundamentals.research != self._research:
            raise ValueError("fundamentals and gate disagree on research mode")
        self._definitions: dict[str, StrategyDefinition] | None = None
        self._model: ModelVersion | None = None
        self._models_dir = models_dir
        # (strategy, pair, candle_open) → kept, for candles whose model.filter is recorded
        self._filtered: dict[tuple[str, str, datetime], bool] = {}

    # -- the bridge's entry point ------------------------------------------------------

    def decision_for(self, pair: str, candle_open: datetime, now: datetime) -> RiskDecision | None:
        frame = self._frames(pair)
        row = _row_at(frame, candle_open)
        if frame is None or row is None or not row[COL_SELECTED]:
            return None
        best = self._top(candle_open, now)
        if best is None or best.candidate.pair != pair:
            return None  # one open trade at a time: only the best candidate is proposed
        key = str(row[COL_SELECTED])
        version = self._strategies(now)[key].version
        idem = TradeProposal.key_for(key, version, pair, self._tf, candle_open)
        report = quality.assess(
            frame.loc[frame["date"] <= pd.Timestamp(candle_open), list(quality.REQUIRED_COLUMNS)],
            pair,
            self._tf,
            now,
        )
        status = DataQualityStatus(report.status.value)
        market = self._market.snapshot(pair, candle_open, float(row["close"]), status)
        market = market.model_copy(
            update={"fundamental_flags": dict(self._assessment(pair, now).flags)}
        )
        proposal = self._ledger.latest(TradeProposal, idempotency_key=idem)
        if proposal is None:
            proposal = self._lineage(
                pair, row, candle_open, now, idem, report.detail, best, market.pair.price_step
            )
        others = [p for p in self._pairs if p != pair]
        correlations = pair_correlations(self._frames, pair, others, candle_open)
        return self._gate.assess(
            proposal, self._portfolio(now), market, now, correlations=correlations
        )

    def _assessment(self, pair: str, now: datetime) -> FundamentalAssessment:
        """Block-only fundamentals at decision time, recorded once per pair and time."""
        assessment = self._fundamentals.assess(pair, now)
        last = self._ledger.latest(FundamentalAssessment, pair=pair)
        if last is not None and last.as_of == assessment.as_of and last.flags == assessment.flags:
            return last
        return self._ledger.record(assessment)

    def _top(self, candle_open: datetime, now: datetime | None = None) -> Ranked | None:
        """The one candidate of this candle that may become a proposal, or None (NO_TRADE).
        The model filter applies to the rules' winner only: a veto gives NO_TRADE, never the
        runner-up, and a tie stays NO_TRADE (a veto never turns NO_TRADE into a trade)."""
        candidates = []
        rows: dict[str, pd.Series] = {}
        for p in self._pairs:
            r = _row_at(self._frames(p), candle_open)
            if r is None or not r[COL_SELECTED]:
                continue
            rows[p] = r
            candidates.append(
                Candidate(
                    pair=p,
                    strategy_key=str(r[COL_SELECTED]),
                    regime=RegimeLabel(r["regime_label"]),
                    volatility=RegimeLabel(r["vol_label"]),
                    regime_confidence=float(r["regime_confidence"]),
                    quote_vol_24h=float(r["quote_vol_24h"]),
                    entry_price=float(r["close"]),
                    stop=float(r[COL_STOP]),
                    min_quote_volume_24h=self._min_quote_volume,
                )
            )
        closed = candle_open + self._candle
        ranked = rank(candidates, self.current_evidence(closed), self._research)
        best = top(ranked, self._research)
        if best is None:
            return None
        c = best.candidate
        if not self._filter(c.pair, rows[c.pair], c.strategy_key, candle_open, now or closed):
            return None
        return best

    def _filter(
        self, pair: str, row: pd.Series, key: str, candle_open: datetime, now: datetime
    ) -> bool:
        """Whether the strategy's ACTIVE trade filter keeps this candidate. True in research
        mode, without a models directory, or when the strategy has no ACTIVE filter (the
        rules decide). The artefact is read and its hash checked on every call. Anything
        that goes wrong with an ACTIVE model (or with finding out whether there is one),
        a missing input, or a prediction ≤ 0 drops the candidate (D-95). Each application
        is recorded once per strategy, pair and candle (``FILTER_EVENT``); if that record
        cannot be written, the candidate is dropped. A recorded veto stands for the candle."""
        if self._research or self._models_dir is None:
            return True
        mark = (key, pair, candle_open)
        if self._filtered.get(mark) is False:
            return False
        payload: dict[str, Any] = {
            "pair": pair,
            "candle_open": candle_open.isoformat(),
            "strategy": key,
            "spec_hash": None,
            "model": None,
            "version": None,
            "artefact_sha256": None,
            "prediction": None,
            "kept": False,
            "fallback": None,
        }
        try:
            spec = identity(self._ledger, self._strategies(now)[key])
            payload["spec_hash"] = spec
            active = active_filter(self._ledger, spec)
            if active is None:
                return True
            version, art = active
            payload.update(
                model=version.name, version=version.version, artefact_sha256=art.artefact_sha256
            )
            doc = load_artefact(self._models_dir, art)
            inputs = model_inputs(row, art.features)
            if inputs is None:
                payload["fallback"] = "inputs: a model input is missing or not finite"
            else:
                prediction = float(predict(doc, inputs))
                payload.update(prediction=prediction, kept=prediction > 0)
        except Exception as exc:  # fail closed: a model that cannot be applied means no entry
            payload.update(
                prediction=None, kept=False, fallback=f"{type(exc).__name__}: {exc}"[:500]
            )
        kept = bool(payload["kept"])
        if mark in self._filtered:
            return kept  # recorded for this candle already (R3)
        try:
            self._ledger.record(SystemEvent(recorded_at=now, kind=FILTER_EVENT, payload=payload))
        except Exception as exc:  # fail closed: an unrecorded application allows no entry
            _log.warning(
                "model filter record for %s %s at %s not written; candidate dropped: %s",
                key,
                pair,
                candle_open.isoformat(),
                type(exc).__name__,
            )
            return False
        self._filtered = {
            m: v for m, v in self._filtered.items() if m[2] >= candle_open - _FILTER_MEMORY
        }
        self._filtered[mark] = kept
        return kept

    def current_evidence(self, now: datetime) -> Evidence:
        """Research: the evidence file. Dry-run: only the regime cells stored with the
        promotion of each currently PAPER (legacy VALIDATED) strategy (never a file). Status
        alone decides: a SUSPENDED strategy has none, scores ≤ 0 and is never selected; its
        open trades keep their exits."""
        if self._research:
            return self._evidence
        return promotion_evidence(self._ledger, list(self._strategies(now).values()))

    # -- records --------------------------------------------------------------------------

    def sync_strategies(self, now: datetime) -> dict[str, StrategyDefinition]:
        """Make the ledger's current row for each registry strategy match the files. An
        unchanged strategy keeps its ledger row (and the owner's status on it); a changed
        config or code is recorded as a new row with the file's status (DRAFT/BACKTESTED):
        a changed strategy must be validated again."""
        rows: dict[str, StrategyDefinition] = {}
        for key, item in sorted(self._registry.items()):
            current = self._ledger.latest(StrategyDefinition, strategy_key=key)
            if current is not None and self._same(current, item):
                rows[key] = current
                continue
            cv = self._ledger.latest(
                ConfigVersion, kind="strategy", config_hash=item.config_version.config_hash
            ) or self._ledger.record(item.config_version.model_copy(update={"recorded_at": now}))
            at = now if current is None or now > current.recorded_at else current.recorded_at
            rows[key] = self._ledger.record(
                item.definition.model_copy(update={"recorded_at": at, "config_version_id": cv.id})
            )
        self._definitions = rows
        return rows

    def _same(self, current: StrategyDefinition, item: RegistryItem) -> bool:
        cv = self._ledger.get(ConfigVersion, current.config_version_id)
        return (
            cv is not None
            and current.code_hash == item.definition.code_hash
            and cv.config_hash == item.config_version.config_hash
        )

    def _strategies(self, now: datetime) -> dict[str, StrategyDefinition]:
        """The newest ledger row of each registry strategy: it carries any status change made
        since start-up. A newest row of another code or config than this process loaded
        (another writer recorded a changed strategy; D-86) is returned with ``enabled`` off,
        in memory only: it is not eligible, has no evidence and the risk engine refuses it."""
        definitions = self._definitions or self.sync_strategies(now)
        rows: dict[str, StrategyDefinition] = {}
        for k, d in definitions.items():
            row = self._ledger.latest(StrategyDefinition, strategy_key=k) or d
            if row.id != d.id and not self._same(row, self._registry[k]):
                row = row.model_copy(update={"enabled": False})
            rows[k] = row
        return rows

    def current_registry(self, now: datetime) -> dict[str, RegistryItem]:
        """The registry with each strategy's CURRENT ledger row: the status the owner set
        (e.g. PAPER) lives only in the ledger, never in the strategy files. Raises if
        the ledger cannot be read; the caller then selects nothing (fail closed)."""
        rows = self._strategies(now)
        return {
            k: dataclasses.replace(item, definition=rows[k])
            for k, item in self._registry.items()
            if k in rows
        }

    def _model_version(self) -> ModelVersion:
        if self._model is None:
            self._model = self._ledger.latest(
                ModelVersion, name=RULESET.name, code_hash=RULESET.code_hash
            ) or self._ledger.record(RULESET)
        return self._model

    def _lineage(
        self,
        pair: str,
        row: pd.Series,
        candle_open: datetime,
        now: datetime,
        idem: str,
        detail: str,
        best: Any,
        price_step: Decimal,
    ) -> TradeProposal:
        key = str(row[COL_SELECTED])
        strategy = self._strategies(now)[key]
        close, stop = float(row["close"]), float(row[COL_STOP])
        qv = float(row["quote_vol_24h"])
        obs = MarketObservation(
            recorded_at=now,
            pair=pair,
            timeframe=self._tf,
            candle_open_time=candle_open,
            quality=DataQualityStatus.OK,
            detail=detail[:500],
            last_price=_d(close),
            quote_volume_24h=_d(qv) if math.isfinite(qv) and qv >= 0 else None,
        )
        features = FeatureSnapshot(
            recorded_at=now,
            observation_id=obs.id,
            pair=pair,
            timeframe=self._tf,
            as_of=candle_open + self._candle,
            features=_finite_values(row, FEATURE_COLUMNS),
            feature_set_version=FEATURE_SET_VERSION,
        )
        regime = RegimeClassification(
            recorded_at=now,
            feature_snapshot_id=features.id,
            model_version_id=self._model_version().id,
            label=RegimeLabel(row["regime_label"]),
            volatility=RegimeLabel(row["vol_label"]),
            confidence=_d(round(float(row["regime_confidence"]), 6)),
            supporting=_finite_values(evidence_for(row), list(evidence_for(row))),
            valid_until=candle_open + 2 * self._candle,
        )
        selection = select(
            row,
            _signals(row, self._registry),
            self._registry,
            self._research,
            self.current_evidence(now),
        )
        evaluation = StrategyEvaluation(
            recorded_at=now,
            strategy_definition_id=strategy.id,
            regime_id=regime.id,
            pair=pair,
            eligible=True,
            score=_d(round(best.score, 8)),
            reasons=[f"{k}: {v}" for k, v in selection.reasons.items()],
        )
        edge_r = best.components["expected_edge"]
        opportunity = Opportunity(
            recorded_at=now,
            evaluation_id=evaluation.id,
            pair=pair,
            rank=1,
            expected_edge_bps=_d(round(edge_r * (close - stop) / close * 10_000, 4)),
            reasons=[f"score {best.score:.6f} ({best.basis})"]
            + [f"{k} {v:.6f}" for k, v in best.components.items()],
        )
        for record in (obs, features, regime, evaluation, opportunity):
            self._ledger.record(record)
        return TradeProposal(
            recorded_at=now,
            opportunity_id=opportunity.id,
            strategy_definition_id=strategy.id,
            pair=pair,
            timeframe=self._tf,
            candle_open_time=candle_open,
            # on the exchange's price grid; the stop rounds down (wider), so sizing only shrinks
            entry_price=_d(close).quantize(price_step, rounding=ROUND_HALF_EVEN),
            stop_price=(_d(stop) / price_step).to_integral_value(ROUND_FLOOR) * price_step,
            proposed_notional=self._wallet.cash(),  # an upper bound; the engine sizes
            idempotency_key=idem,
        )

    def record_snapshot(self, now: datetime) -> PortfolioSnapshot:
        """At most one snapshot per candle. Called every candle (``bot_loop_start``) so
        day/week start equity and the peak are measured each candle, not only when a
        proposal exists; a proposal in the same candle reuses it."""
        return self._portfolio(now)

    def _portfolio(self, now: datetime) -> PortfolioSnapshot:
        previous = self._ledger.latest(PortfolioSnapshot)
        epoch = datetime(1970, 1, 1, tzinfo=now.tzinfo)
        candle_open = now - (now - epoch) % self._candle
        if previous is not None and previous.as_of >= candle_open:
            return previous  # this candle is already measured
        baseline = controls.peak_baseline_after(
            self._ledger, previous.recorded_at if previous else None
        )
        ledger_open = self._ledger.open_trade_ids()
        snapshot = build_snapshot(
            now,
            self._wallet.cash(),
            self._wallet.open_positions(now),
            self._wallet.closed_trades(),
            self._wallet.fees_paid(),
            previous,
            baseline,
            consistent=ledger_open == self._wallet.open_trade_ids(),
        )
        return self._ledger.record(snapshot)

    # -- fills (called from Freqtrade's order_filled) -----------------------------------

    def record_entry(
        self,
        *,
        trade_id: int,
        order_id: str,
        pair: str,
        tag: str,
        signal_candle: datetime,
        price: float,
        amount: float,
        fee: float,
        stop: float,
        at: datetime,
    ) -> Position:
        version = self._registry[tag].definition.version
        idem = TradeProposal.key_for(tag, version, pair, self._tf, signal_candle)
        proposal = self._ledger.latest(TradeProposal, idempotency_key=idem)
        if proposal is None:
            raise LookupError(f"no proposal for {pair} {tag} {signal_candle.isoformat()}")
        order = self._order(proposal.id, trade_id, order_id, pair, OrderSide.BUY, price, amount, at)
        self._fill(order, price, amount, fee, at)
        return self._ledger.record(
            Position(
                recorded_at=at,
                freqtrade_trade_id=trade_id,
                pair=pair,
                status=PositionStatus.OPEN,
                entry_order_id=order.id,
                amount=_d(amount),
                avg_entry_price=_d(price),
                stop_price=_d(stop),
            )
        )

    def record_exit(
        self,
        *,
        trade_id: int,
        order_id: str,
        pair: str,
        price: float,
        amount: float,
        fee: float,
        realised_pnl: float,
        at: datetime,
    ) -> Position:
        current = self._ledger.latest(Position, freqtrade_trade_id=trade_id)
        if current is None or current.status is not PositionStatus.OPEN:
            raise LookupError(f"no open position for Freqtrade trade {trade_id}")
        order = self._order(None, trade_id, order_id, pair, OrderSide.SELL, price, amount, at)
        self._fill(order, price, amount, fee, at)
        # The CLOSED row must be strictly newer than the OPEN row it replaces: with equal
        # times the ledger's newest row is decided by random id, and an exit in the entry
        # candle could leave the trade open for good.
        closed_at = max(at, current.recorded_at + timedelta(microseconds=1))
        return self._ledger.record(
            current.model_copy(
                update={
                    "id": uuid.uuid4(),
                    "recorded_at": closed_at,
                    "status": PositionStatus.CLOSED,
                    "exit_price": _d(price),
                    "realised_pnl": _d(realised_pnl),
                }
            )
        )

    def _order(
        self,
        proposal_id: Any,
        trade_id: int,
        order_id: str,
        pair: str,
        side: OrderSide,
        price: float,
        amount: float,
        at: datetime,
    ) -> Order:
        return self._ledger.record(
            Order(
                recorded_at=at,
                proposal_id=proposal_id,
                freqtrade_trade_id=trade_id,
                freqtrade_order_id=order_id,
                pair=pair,
                side=side,
                status=OrderStatus.FILLED,
                price=_d(price),
                amount=_d(amount),
                filled=_d(amount),
            )
        )

    def _fill(self, order: Order, price: float, amount: float, fee: float, at: datetime) -> None:
        self._ledger.record(
            Fill(
                recorded_at=at,
                order_id=order.id,
                price=_d(price),
                amount=_d(amount),
                fee=_d(fee),
                fee_currency="USDT",
                filled_at=at,
            )
        )


def _finite_values(row: Mapping[str, Any], columns: Iterable[str]) -> dict[str, Decimal]:
    out: dict[str, Decimal] = {}
    for c in columns:
        try:
            v = float(row[c])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(v):
            out[c] = _d(v)
    return out
