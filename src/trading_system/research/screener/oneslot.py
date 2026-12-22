"""The one-slot view: the system's one-open-trade-at-a-time behaviour (owner decision).

One chronological pass over every pair's raw entry signals. While the slot is free, the
signals at the earliest candle at or after the free time are ranked as the Conductor ranks
them in research mode (``rank(..., Evidence(), research=True)`` and ``top``:
``regime_confidence × liquidity_factor``, ties by pair) and the winner is simulated with
``simulate_trade``. Signals that lose, or arrive while a trade is open, are dropped.

The slot is free again from the candle after the exit candle, whatever the exit reason, for
every pair (parity alignment with Freqtrade 2026.11, Task 11): Freqtrade does not re-enter
the exiting pair within the candle, and for another pair the risk engine refuses the entry
(``MAX_POSITIONS``) because the portfolio snapshot taken at that candle's start still holds
the position. A winner that cannot fill (no next candle before ``end``) takes nothing and the
pass moves on to the next candle.

The one-slot view does not run the risk engine (D-60): its refusals in the Freqtrade run
(for example the consecutive-loss cooldown) are not modelled and show up as parity
mismatches.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta

import numpy as np

from trading_system.domain.enums import RegimeLabel
from trading_system.intelligence.fundamentals import FundamentalsView
from trading_system.intelligence.selection import Candidate, Evidence, rank, top
from trading_system.research.screener.costs import CostModel
from trading_system.research.screener.data import PairBase
from trading_system.research.screener.engine import (
    EntrySignals,
    SimTrade,
    check_half_spread,
    entry_signals,
    simulate_trade,
    to_ns,
)
from trading_system.research.universe.select import pair_name
from trading_system.strategies.base import StrategySpec

_HOUR_NS = 3_600_000_000_000
_HOUR = timedelta(hours=1)
_NEVER = np.iinfo(np.int64).max


def one_slot(
    bases: Mapping[str, PairBase],
    strategy: StrategySpec,
    params: Mapping[str, float],
    costs: CostModel,
    start: datetime,
    end: datetime,
    ref_half_spread: float,
    min_quote_volume_24h: float,
    fundamentals: FundamentalsView | None = None,
) -> list[SimTrade]:
    """The trades of one-trade-at-a-time over ``[start, end)`` (signal candles), in order."""
    check_half_spread(ref_half_spread)
    t0, t1 = to_ns(start), to_ns(end)
    names = {symbol: pair_name(symbol) if "/" not in symbol else symbol for symbol in bases}
    signals: dict[str, EntrySignals] = {}
    times: dict[str, np.ndarray] = {}  # per pair: signal candle times in range, and their k
    ks: dict[str, np.ndarray] = {}
    for symbol in sorted(bases):
        sig = entry_signals(bases[symbol], strategy, params, fundamentals)
        at = sig.columns["date"][sig.index]
        keep = np.flatnonzero((at >= t0) & (at < t1))
        signals[symbol], times[symbol], ks[symbol] = sig, at[keep], keep

    trades: list[SimTrade] = []
    earliest = t0  # signals before this time cannot fill: the slot is busy or already tried
    while True:
        first = _NEVER
        due: dict[str, int] = {}
        for symbol, at in times.items():
            p = int(np.searchsorted(at, earliest, side="left"))
            if p < len(at):
                due[symbol] = p
                first = min(first, int(at[p]))
        if first == _NEVER:
            return trades
        group = [s for s, p in due.items() if int(times[s][p]) == first]
        winner = top(
            rank(
                [
                    _candidate(
                        bases[s],
                        signals[s],
                        int(ks[s][due[s]]),
                        strategy,
                        names[s],
                        min_quote_volume_24h,
                    )
                    for s in group
                ],
                Evidence(),
                research=True,
            ),
            research=True,
        )
        trade = None
        if winner is not None:
            symbol = next(s for s in group if names[s] == winner.candidate.pair)
            trade = simulate_trade(
                bases[symbol],
                signals[symbol],
                int(ks[symbol][due[symbol]]),
                strategy,
                params,
                costs,
                ref_half_spread,
                end,
            )
        if trade is None:
            earliest = first + _HOUR_NS
            continue
        trades.append(trade)
        # the next fill is a candle after the exit candle: its signal candle is the exit candle
        earliest = max(first + _HOUR_NS, to_ns(trade.exit_at))


def _candidate(
    base: PairBase,
    sig: EntrySignals,
    k: int,
    strategy: StrategySpec,
    pair: str,
    min_quote_volume_24h: float,
) -> Candidate:
    i = int(sig.index[k])
    cols = sig.columns
    close = float(cols["close"][i])
    return Candidate(
        pair=pair,
        strategy_key=strategy.key,
        regime=RegimeLabel(str(cols["regime_label"][i])),
        regime_confidence=float(cols["regime_confidence"][i]),
        quote_vol_24h=float(cols["quote_vol_24h"][i]),
        entry_price=close,  # as the pipeline ranks: the signal close
        stop=float(sig.stop[k]),
        min_quote_volume_24h=min_quote_volume_24h,
    )
