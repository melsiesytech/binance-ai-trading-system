"""The adapter's link to the risk engine (ADR-0001, RISK_MANAGEMENT_SPECIFICATION.md
"Two-step use").

``custom_stake_amount`` asks ``stake`` for the approved notional of the stored decision
for this pair and signal candle; ``confirm_trade_entry`` asks ``confirm`` to re-check
the FINAL amount × rate, because Freqtrade may round the stake or bump it up to its
minimum. No APPROVED decision, or any doubt, means no entry. This module does not
import Freqtrade; ``ConductorStrategy`` wraps both calls in ``fail_closed``.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Protocol

from trading_system.data.quality import timeframe_delta
from trading_system.domain.decisions import RiskDecision
from trading_system.domain.enums import RiskOutcome

ROUNDING_TOLERANCE = Decimal("1.0001")
"""Final amount × rate may exceed the approved notional by at most 0.01% (price and
amount rounding); a larger stake, e.g. Freqtrade's bump to its minimum, is refused."""


class ProposalSource(Protocol):
    """Where the adapter gets the risk decision for a pair and signal candle.
    Phase 5 implements it: proposal → ``RiskGate.assess`` on EVERY call, never a cached
    decision, so an emergency stop or breaker trip revokes an earlier approval."""

    def decision_for(
        self, pair: str, candle_open: datetime, now: datetime
    ) -> RiskDecision | None: ...


class NoProposals:
    """Phase 4: nothing proposes trades yet, so nothing is ever approved."""

    def decision_for(self, pair: str, candle_open: datetime, now: datetime) -> RiskDecision | None:
        return None


def _decimal(value: float) -> Decimal | None:
    if not math.isfinite(value) or value <= 0:
        return None
    return Decimal(repr(value))


class RiskBridge:
    def __init__(self, source: ProposalSource, timeframe: str) -> None:
        self._source = source
        self._candle: timedelta = timeframe_delta(timeframe).to_pytimedelta()

    def signal_candle(self, now: datetime) -> datetime:
        """Open time of the last closed candle at ``now`` (the candle that signalled)."""
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("current_time must have a timezone")
        epoch = datetime(1970, 1, 1, tzinfo=now.tzinfo)
        current_open = now - (now - epoch) % self._candle
        return current_open - self._candle

    def _approved(self, pair: str, now: datetime) -> RiskDecision | None:
        decision = self._source.decision_for(pair, self.signal_candle(now), now)
        if decision is None or decision.outcome is not RiskOutcome.APPROVED:
            return None
        return decision

    def stake(
        self,
        pair: str,
        current_time: datetime,
        proposed_stake: float,
        min_stake: float | None,
        max_stake: float,
    ) -> float:
        decision = self._approved(pair, current_time)
        if decision is None or decision.approved_notional is None:
            return 0.0
        notional = decision.approved_notional
        # outside Freqtrade's bounds it would bump or cut the stake: refuse instead
        if min_stake is not None and notional < Decimal(repr(min_stake)):
            return 0.0
        if notional > Decimal(repr(max_stake)):
            return 0.0
        return float(notional)

    def confirm(self, pair: str, amount: float, rate: float, current_time: datetime) -> bool:
        decision = self._approved(pair, current_time)
        if decision is None or decision.approved_notional is None:
            return False
        exact_amount, exact_rate = _decimal(amount), _decimal(rate)
        if exact_amount is None or exact_rate is None:
            return False
        minimum = next(
            (c.limit for c in decision.checks if c.code == "MIN_NOTIONAL" and c.passed), None
        )
        entry = decision.inputs.get("entry_price")
        slippage = decision.inputs.get("slippage_limit")
        if minimum is None or entry is None or slippage is None:
            return False
        # a fill far above the sized entry widens the stop distance beyond the risk budget
        if exact_rate > Decimal(entry) * (1 + Decimal(slippage)):
            return False
        value = exact_amount * exact_rate
        return minimum <= value <= decision.approved_notional * ROUNDING_TOLERANCE
