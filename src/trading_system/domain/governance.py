"""Governance records (Phase 11): the evidence behind every status change, and the raw
research-computed trades the governance rules are recomputed from.

Both are append-only ledger rows. A ``StrategyTransition`` is written together with the
new ``StrategyDefinition`` row and a system event (``governance.states``). A
``GovernanceEvidence`` row holds per-trade R, never a statistic: whoever reads it
recomputes the statistic itself, and the trades must match their hash.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import Field, model_validator

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.types import Pair, Record, UtcDatetime
from trading_system.domain.versions import SemVer, Sha256Hex, Slug

if TYPE_CHECKING:
    from trading_system.evidence.stats import TradeR

_TRADE_KEYS = {"pair", "closed", "r"}
REFERENCE_ENGINE = "screener 10.1/governance 11.0"
"""The ``engine_version`` the research image records on ``GovernanceEvidence``: the version of
the screener and one-slot engine that computed the trades. The "governance 11.0" part is a
fixed label of the evidence format, not the governance code version
(``rules.GOVERNANCE_CODE_VERSION``): a rule change (such as 12.1, D-82) does not change how the
trades are computed, so it leaves this constant and every recorded reference valid. A one-slot
reference computed by another engine is not used for promotion or reinstatement (it still
bounds a suspension). Defined here so the trading path can check it without importing research
code; research uses this constant and a test ties it to ``SCREENER_VERSION``."""


class StrategyTransition(Record):
    """Why one status change happened: the rule that fired, the rule set and gate
    thresholds in force, and the evidence it looked at."""

    strategy_key: Slug
    version: SemVer
    spec_hash: Sha256Hex
    definition_id: uuid.UUID  # the new StrategyDefinition row
    previous_definition_id: uuid.UUID
    from_status: StrategyStatus
    to_status: StrategyStatus
    trigger: Literal["rules", "owner"]
    rule: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.]{0,63}$")]
    reason: Annotated[str, Field(min_length=1, max_length=500)]
    rules_sha256: Sha256Hex | None
    rules_signed: bool
    gate_thresholds_sha256: Sha256Hex | None
    evidence: dict[str, Any]

    @model_validator(mode="after")
    def _changes_status(self) -> StrategyTransition:
        if self.from_status == self.to_status:
            raise ValueError(f"from_status and to_status are both {self.to_status.value}")
        return self


def trades_digest(trades: Sequence[Mapping[str, Any]]) -> str:
    """sha256 of the trades as canonical JSON (sorted keys, no spaces)."""
    canonical = json.dumps(list(trades), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _closed_at(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"trade close time must be an ISO 8601 string, got {value!r}")
    closed = datetime.fromisoformat(value)
    if closed.utcoffset() != timedelta(0):
        raise ValueError(f"trade close time must be UTC: {value}")
    return closed


class GovernanceEvidence(Record):
    """Trades computed in the research image for the trading path to judge: the one-slot
    reference (suspension) or the post-suspension forward test (reinstatement).
    ``trades``: ``[{pair, closed (ISO 8601 UTC), r (float)}]``."""

    kind: Literal["one_slot_reference", "forward_test"]
    spec_hash: Sha256Hex
    strategy_key: Slug
    version: SemVer
    data_from: UtcDatetime
    data_to: UtcDatetime
    costs: dict[str, Any]
    pairs: list[Pair]
    trades: list[dict[str, Any]]
    trades_sha256: Sha256Hex
    engine_version: Annotated[str, Field(min_length=1)]

    @model_validator(mode="after")
    def _consistent(self) -> GovernanceEvidence:
        if not self.data_from < self.data_to:
            raise ValueError("data_from must be before data_to")
        for trade in self.trades:
            if set(trade) != _TRADE_KEYS:
                raise ValueError(f"a trade has exactly pair, closed and r: {trade}")
            pair, r = trade["pair"], trade["r"]
            if pair not in self.pairs:  # every entry of pairs is a spot BASE/USDT pair
                raise ValueError(f"trade pair {pair!r} is not in pairs")
            if not isinstance(r, float) or not math.isfinite(r):
                raise ValueError(f"trade R must be a finite float: {r!r}")
            if not self.data_from <= _closed_at(trade["closed"]) <= self.data_to:
                raise ValueError(f"trade closed outside the data range: {trade['closed']}")
        if self.trades_sha256 != trades_digest(self.trades):
            raise ValueError("trades_sha256 does not match the trades")
        return self

    def trade_rs(self) -> list[TradeR]:
        # imported here so that loading the domain records does not load numpy and pandas
        from trading_system.evidence.stats import TradeR

        return [TradeR(t["pair"], _closed_at(t["closed"]), t["r"]) for t in self.trades]
