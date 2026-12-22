"""Screener engine: entry signals and the trade simulation (standalone view).

Rules (Phase 10 plan, Task 8; measured against Freqtrade by the parity job):

- An entry signal at closed candle i needs the strategy's ``entry``, the regime label at i in
  ``strategy.regimes``, ``0 < stop < close``, ``(close − stop) / close ≤ MAX_STOP_DISTANCE``,
  ``eligible[i]`` and, when a fundamentals view is given, no blocking flag at the candle close
  (as ``select`` and the pipeline do). It fills at the open of candle i+1 via ``costs.buy``;
  when candle i+1 is missing (or opens at or after ``end``) there is no trade. 1R per unit is
  ``close_i − stop``: the risk engine's proposal enters at the signal candle's close, and
  Freqtrade's research R divides by ``amount × (proposal entry − stop)`` (parity alignment,
  Task 11; the half-spread reaches R only through ``costs``). ``ref_half_spread`` is still
  validated: it is the research setting the run is recorded with.
- On every candle k ≥ i+1 (the entry candle included), stop first: if ``low_k ≤ stop`` the
  trade exits at ``costs.sell(min(open_k, stop))``, reason ``stop``. Otherwise the exit blocks
  are evaluated on candle k's close with ``hours_open = (open_k + 1 h − entry time) / 1 h``
  (clock hours, so missing candles count) and ``highest_close`` = max(entry fill, closes since
  entry); a hit exits at ``costs.sell`` of the next available candle's open with the block's
  reason. A trailing level computed at k's close is the stop from candle k+1 on, never lower
  than before. Missing candles are not evaluated and never invented.
- A trade still open at ``end`` (or whose exit fires on the last candle before ``end``) closes
  at the close of the last candle before ``end``, reason ``end_of_range``.
- ``R = (exit fill × (1 − fee) − entry fill × (1 + fee)) / risk_per_unit``.
- ``entry_at`` and ``exit_at`` are the open times of the candles in which the fills happen.

Exit evaluation: a ``GrammarStrategy`` is evaluated on numpy windows of the trade's candles
(the blocks' ``hit``/``trail`` with an array ``ExitContext``; the first hit is found with
``argmax``); any other ``StrategySpec`` (the baseline modules) runs its own scalar
``exit_reason``/``trailing_stop`` candle by candle, the code the Conductor runs. Both cost
time per candle held, not per candle of data.

``entry_signals`` lets ``MissingFeatureError`` (a ``ValueError``) from ``GrammarStrategy``
propagate: a base built without the columns a spec reads is a misconfigured run, and must not
be screened as "no trades".
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from trading_system.intelligence.fundamentals import FundamentalsView
from trading_system.research.screener.costs import CostModel
from trading_system.research.screener.data import PairBase
from trading_system.research.universe.select import pair_name
from trading_system.strategies.base import MAX_STOP_DISTANCE, StrategySpec, TradeView
from trading_system.strategies.blocks import BLOCKS, ExitContext, run_trail
from trading_system.strategies.grammar.compile import GrammarStrategy, resolve_args

_HOUR = 3_600_000_000_000  # ns
_FIRST_WINDOW = 64  # candles in the first exit window; doubled while the trade stays open


@dataclass(frozen=True)
class SimTrade:
    pair: str
    strategy_key: str
    regime: str
    volatility: str
    signal_at: datetime
    entry_at: datetime
    exit_at: datetime
    entry_price: float
    exit_price: float
    stop: float
    risk_per_unit: float
    r: float
    exit_reason: str


@dataclass
class EntrySignals:
    """``index``: row positions of the entry signals; ``stop``/``target`` at those rows
    (target NaN = none); ``columns``: full-length arrays of the base frame and the strategy's
    signal columns (``date`` as int64 ns open times) that exits read."""

    index: np.ndarray
    stop: np.ndarray
    target: np.ndarray
    columns: dict[str, np.ndarray]


def _pair(symbol: str) -> str:
    return symbol if "/" in symbol else pair_name(symbol)


def to_ns(moment: datetime) -> int:
    stamp = pd.Timestamp(moment)
    if stamp.tzinfo is None:
        raise ValueError(f"{moment} must be timezone-aware")
    return int(stamp.tz_convert("UTC").as_unit("ns").value)


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _dt(ns: int) -> datetime:
    return _EPOCH + timedelta(microseconds=int(ns) // 1000)


def check_half_spread(value: float) -> None:
    if not (math.isfinite(value) and 0.0 <= value < 0.1):
        raise ValueError(f"ref_half_spread {value} must be finite and in [0, 0.1)")


def entry_signals(
    base: PairBase,
    strategy: StrategySpec,
    params: Mapping[str, float],
    fundamentals: FundamentalsView | None,
) -> EntrySignals:
    f = base.frame
    sig = strategy.signals(f, params)  # MissingFeatureError propagates (see module doc)
    if len(sig) != len(f):
        raise ValueError(f"{strategy.key}: signals have {len(sig)} rows, frame {len(f)}")
    columns: dict[str, np.ndarray] = {c: f[c].to_numpy() for c in f.columns if c != "date"}
    columns["date"] = np.asarray(pd.DatetimeIndex(f["date"]).as_unit("ns").asi8)
    for c in sig.columns:
        if c != "entry":
            columns[str(c)] = sig[c].to_numpy()
    close = np.asarray(f["close"].to_numpy(dtype=float))
    stop = np.asarray(sig["stop"].to_numpy(dtype=float))
    entry = np.asarray(sig["entry"].to_numpy(dtype=bool))
    regime = np.isin(f["regime_label"].to_numpy(dtype=object), [r.value for r in strategy.regimes])
    with np.errstate(invalid="ignore", divide="ignore"):
        tradeable = (stop > 0) & (stop < close) & ((close - stop) / close <= MAX_STOP_DISTANCE)
    index = np.flatnonzero(entry & regime & tradeable & base.eligible)
    if fundamentals is not None and len(index):
        pair = _pair(base.symbol)
        dates = columns["date"]
        clear = [not fundamentals.assess(pair, _dt(dates[i] + _HOUR)).blocking for i in index]
        index = index[np.asarray(clear, dtype=bool)]
    target = np.asarray(sig["target"].to_numpy(dtype=float)) if "target" in sig else None
    return EntrySignals(
        index=index,
        stop=stop[index],
        target=target[index] if target is not None else np.full(len(index), np.nan),
        columns=columns,
    )


class _Window(Mapping[str, Any]):
    """The rows ``[a, b)`` of every column, as numpy views (the array ``ExitContext.row``)."""

    def __init__(self, columns: Mapping[str, np.ndarray], a: int, b: int) -> None:
        self._columns = columns
        self._a = a
        self._b = b

    def __getitem__(self, key: str) -> Any:
        return self._columns[key][self._a : self._b]

    def __iter__(self) -> Iterator[str]:
        return iter(self._columns)

    def __len__(self) -> int:
        return len(self._columns)


@dataclass(frozen=True)
class _Trade:
    """One open trade's fixed values, shared by the window evaluators."""

    columns: Mapping[str, np.ndarray]
    entry_ns: int
    entry_price: float
    target: float | None


@dataclass(frozen=True)
class _Step:
    """The result of evaluating candles ``[a, b)``: the stop in force on each candle, the
    first exit-block hit (position, -1 for none; its reason, '' for none) and the state
    carried to candle b."""

    stops: np.ndarray
    exit_pos: int
    reason: str
    stop_after: float
    highest_after: float


Evaluator = Callable[[_Trade, int, int, float, float], _Step]


def _vector_evaluator(strategy: GrammarStrategy, params: Mapping[str, float]) -> Evaluator:
    hits: list[tuple[Callable[..., Any], str, dict[str, float]]] = []
    trail: tuple[str, dict[str, float]] | None = None
    for ref in strategy.doc.exits:
        block = BLOCKS[ref.block]
        args = resolve_args(ref, params)
        if block.hit is not None:
            hits.append((block.hit, str(block.reason), args))
        if block.trail is not None and trail is None:
            trail = (ref.block, args)

    def evaluate(trade: _Trade, a: int, b: int, stop: float, highest: float) -> _Step:
        n = b - a
        cols = trade.columns
        close = np.asarray(cols["close"][a:b], dtype=float)
        hc = np.fmax(np.fmax.accumulate(close), highest)
        hours = (cols["date"][a:b] + _HOUR - trade.entry_ns) / _HOUR
        ctx = ExitContext(
            close=close,
            row=_Window(cols, a, b),
            entry_price=trade.entry_price,
            stop=stop,
            target=trade.target,
            highest_close=hc,
            hours_open=hours,
        )
        exit_pos, reason = n, ""
        for fires, why, args in hits:
            hit = np.broadcast_to(np.asarray(fires(ctx, **args), dtype=np.bool_), (n,))
            if hit.any():
                p = int(np.argmax(hit))
                if p < exit_pos:  # chain order breaks ties, as first_exit does
                    exit_pos, reason = p, why
        if trail is None:
            stops = np.full(n, stop)
            after = stop
        else:
            levels = np.fmax.accumulate(np.asarray(run_trail(trail[0], ctx, **trail[1]), float))
            stops = np.concatenate(([stop], levels[:-1]))
            after = float(levels[-1])
        return _Step(stops, exit_pos if reason else -1, reason, after, float(hc[-1]))

    return evaluate


def _scalar_evaluator(strategy: StrategySpec, params: Mapping[str, float]) -> Evaluator:
    """The strategy's own ``exit_reason``/``trailing_stop`` per candle (``stop_for`` rule:
    a finite trail only raises the stop). Stops at the first stop touch or exit."""

    def evaluate(trade: _Trade, a: int, b: int, stop: float, highest: float) -> _Step:
        cols = trade.columns
        stops = np.full(b - a, stop)
        low, close, dates = cols["low"], cols["close"], cols["date"]
        for p in range(b - a):
            k = a + p
            stops[p] = stop
            if low[k] <= stop:
                break
            highest = float(np.fmax(highest, close[k]))
            view = TradeView(
                entry_price=trade.entry_price,
                stop=stop,
                target=trade.target,
                hours_open=(dates[k] + _HOUR - trade.entry_ns) / _HOUR,
                highest_close=highest,
            )
            row = {c: v[k] for c, v in cols.items()}
            reason = strategy.exit_reason(view, row, params)
            if reason is not None:
                return _Step(stops, p, reason, stop, highest)
            trail = strategy.trailing_stop(view, row, params)
            if trail is not None and math.isfinite(trail):
                stop = max(stop, trail)
        return _Step(stops, -1, "", stop, highest)

    return evaluate


def _evaluator(strategy: StrategySpec, params: Mapping[str, float]) -> Evaluator:
    if isinstance(strategy, GrammarStrategy):
        return _vector_evaluator(strategy, params)
    return _scalar_evaluator(strategy, params)


def simulate_trade(
    base: PairBase,
    sig: EntrySignals,
    k: int,
    strategy: StrategySpec,
    params: Mapping[str, float],
    costs: CostModel,
    ref_half_spread: float,
    end: datetime,
) -> SimTrade | None:
    """The trade of signal ``k`` (a position in ``sig.index``), or None when it cannot fill
    (no next candle before ``end``)."""
    return _simulate(base, sig, k, strategy, params, costs, ref_half_spread, end, None)


def _simulate(
    base: PairBase,
    sig: EntrySignals,
    k: int,
    strategy: StrategySpec,
    params: Mapping[str, float],
    costs: CostModel,
    ref_half_spread: float,
    end: datetime,
    evaluate: Evaluator | None,
) -> SimTrade | None:
    check_half_spread(ref_half_spread)
    cols = sig.columns
    dates = cols["date"]
    i = int(sig.index[k])
    last = int(np.searchsorted(dates, to_ns(end), side="left"))  # rows [0, last) are in range
    j = i + 1
    if j >= last or dates[j] != dates[i] + _HOUR:
        return None
    open_, low, close = cols["open"], cols["low"], cols["close"]
    stop0 = float(sig.stop[k])
    target = float(sig.target[k])
    trade = _Trade(
        columns=cols,
        entry_ns=int(dates[j]),
        entry_price=costs.buy(float(open_[j])),
        target=target if math.isfinite(target) else None,
    )
    risk = float(close[i]) - stop0  # the proposal's entry price is the signal close
    evaluate = evaluate or _evaluator(strategy, params)

    def done(exit_row: int, price: float, reason: str) -> SimTrade:
        r = (price * (1 - costs.fee_per_side) - trade.entry_price * (1 + costs.fee_per_side)) / risk
        return SimTrade(
            pair=_pair(base.symbol),
            strategy_key=strategy.key,
            regime=str(cols["regime_label"][i]),
            volatility=str(cols["vol_label"][i]),
            signal_at=_dt(dates[i]),
            entry_at=_dt(trade.entry_ns),
            exit_at=_dt(dates[exit_row]),
            entry_price=trade.entry_price,
            exit_price=price,
            stop=stop0,
            risk_per_unit=risk,
            r=float(r),
            exit_reason=reason,
        )

    a, width = j, _FIRST_WINDOW
    stop, highest = stop0, trade.entry_price
    while a < last:
        b = min(last, a + width)
        step = evaluate(trade, a, b, stop, highest)
        touched = low[a:b] <= step.stops
        n = b - a
        ps = int(np.argmax(touched)) if touched.any() else n
        pe = step.exit_pos if step.exit_pos >= 0 else n
        if ps < n and ps <= pe:  # stop first when both happen on one candle
            row = a + ps
            return done(row, costs.sell(min(float(open_[row]), float(step.stops[ps]))), "stop")
        if pe < n:
            row = a + pe
            if row + 1 < last:
                return done(row + 1, costs.sell(float(open_[row + 1])), step.reason)
            return done(row, costs.sell(float(close[row])), "end_of_range")
        stop, highest = step.stop_after, step.highest_after
        a, width = b, width * 2
    return done(last - 1, costs.sell(float(close[last - 1])), "end_of_range")


def standalone(
    bases: Mapping[str, PairBase],
    strategy: StrategySpec,
    params: Mapping[str, float],
    costs: CostModel,
    start: datetime,
    end: datetime,
    ref_half_spread: float,
    fundamentals: FundamentalsView | None = None,
) -> list[SimTrade]:
    """Every signal with a candle in ``[start, end)``: one open trade per pair (a pair's
    signal while its trade is open is ignored), unlimited across pairs. Sorted by entry
    time, then pair."""
    check_half_spread(ref_half_spread)
    t0, t1 = to_ns(start), to_ns(end)
    evaluate = _evaluator(strategy, params)
    trades: list[SimTrade] = []
    for symbol in sorted(bases):
        base = bases[symbol]
        sig = entry_signals(base, strategy, params, fundamentals)
        at = sig.columns["date"][sig.index]
        free_from = t0
        for k in np.flatnonzero((at >= t0) & (at < t1)):
            if at[k] < free_from:
                continue
            trade = _simulate(
                base, sig, int(k), strategy, params, costs, ref_half_spread, end, evaluate
            )
            if trade is not None:
                trades.append(trade)
                free_from = to_ns(trade.exit_at)
    return sorted(trades, key=lambda t: (t.entry_at, t.pair))
