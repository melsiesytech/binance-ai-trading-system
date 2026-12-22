"""Status vocabulary and the two governance ledger records (Phase 11)."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.governance import (
    GovernanceEvidence,
    StrategyTransition,
    trades_digest,
)
from trading_system.domain.intelligence import (
    ALLOWED_TRANSITIONS,
    FORWARD_STATUSES,
    LIVE_STATUSES,
    StrategyDefinition,
    transition,
)
from trading_system.evidence.stats import TradeR

S = StrategyStatus
T0 = datetime(2026, 1, 1, 12, tzinfo=UTC)
H = "a" * 64


def _strategy(status: StrategyStatus, *, enabled: bool = True) -> StrategyDefinition:
    return StrategyDefinition(
        recorded_at=T0,
        strategy_key="trend-ema",
        name="Trend EMA",
        version="1.0.0",
        category="trend_following",
        description="baseline",
        supported_regimes=[],
        timeframes=["1h"],
        parameters={},
        code_hash=H,
        status=status,
        enabled=enabled,
        config_version_id=uuid.uuid4(),
    )


def test_new_statuses_and_legacy_kept() -> None:
    assert [s.value for s in S] == [
        "DRAFT",
        "BACKTESTED",
        "VALIDATED",
        "SCREENED",
        "CONFIRMED",
        "PAPER",
        "SUSPENDED",
        "RETIRED",
    ]
    assert frozenset({S.PAPER, S.VALIDATED}) == LIVE_STATUSES
    assert frozenset({S.SCREENED, S.CONFIRMED, S.PAPER}) == FORWARD_STATUSES
    for status in S:
        assert _strategy(status).eligible is (status in LIVE_STATUSES), status
        assert not _strategy(status, enabled=False).eligible, status


@pytest.mark.parametrize(
    "frm, to",
    [
        (S.DRAFT, S.SCREENED),
        (S.BACKTESTED, S.SCREENED),
        (S.SCREENED, S.CONFIRMED),
        (S.CONFIRMED, S.PAPER),
        (S.PAPER, S.SUSPENDED),
        (S.SUSPENDED, S.PAPER),
        (S.SCREENED, S.RETIRED),
        (S.CONFIRMED, S.RETIRED),
        (S.PAPER, S.RETIRED),
    ],
)
def test_new_transitions_allowed(frm: StrategyStatus, to: StrategyStatus) -> None:
    assert (frm, to) in ALLOWED_TRANSITIONS
    assert transition(_strategy(frm), to, T0 + timedelta(minutes=1)).status is to


def test_live_is_not_a_status() -> None:
    assert "LIVE" not in StrategyStatus.__members__


def _transition(**kw: Any) -> StrategyTransition:
    base: dict[str, Any] = {
        "recorded_at": T0,
        "strategy_key": "trend-ema",
        "version": "1.0.0",
        "spec_hash": H,
        "definition_id": uuid.uuid4(),
        "previous_definition_id": uuid.uuid4(),
        "from_status": S.PAPER,
        "to_status": S.SUSPENDED,
        "trigger": "rules",
        "rule": "suspend.no_reference",
        "reason": "no reference",
        "rules_sha256": None,
        "rules_signed": False,
        "gate_thresholds_sha256": None,
        "evidence": {},
    }
    return StrategyTransition(**(base | kw))


def test_transition_record_validates_rule_pattern() -> None:
    assert _transition().rule == "suspend.no_reference"
    assert _transition(rule="a" * 64).rule == "a" * 64
    for bad in ("", "Suspend", "1rule", "has space", "a-b", "a" * 65):
        with pytest.raises(ValidationError):
            _transition(rule=bad)
    for reason in ("", "x" * 501):
        with pytest.raises(ValidationError):
            _transition(reason=reason)
    with pytest.raises(ValidationError):
        _transition(trigger="model")


def test_transition_record_refuses_no_change() -> None:
    for status in S:
        with pytest.raises(ValidationError, match="from_status"):
            _transition(from_status=status, to_status=status)


TRADES: list[dict[str, Any]] = [
    {"pair": "BTC/USDT", "closed": "2026-01-02T00:00:00+00:00", "r": 1.5},
    {"pair": "ETH/USDT", "closed": "2026-01-03T05:00:00Z", "r": -1.0},
]


def _evidence(trades: list[dict[str, Any]] | None = None, **kw: Any) -> GovernanceEvidence:
    rows = TRADES if trades is None else trades
    base: dict[str, Any] = {
        "recorded_at": T0,
        "kind": "one_slot_reference",
        "spec_hash": H,
        "strategy_key": "trend-ema",
        "version": "1.0.0",
        "data_from": datetime(2026, 1, 1, tzinfo=UTC),
        "data_to": datetime(2026, 2, 1, tzinfo=UTC),
        "costs": {"fee": "0.001"},
        "pairs": ["BTC/USDT", "ETH/USDT"],
        "trades": rows,
        "trades_sha256": trades_digest(rows),
        "engine_version": "1.0.0",
    }
    return GovernanceEvidence(**(base | kw))


def test_trades_digest_is_canonical_json_sha256() -> None:
    canonical = json.dumps(TRADES, sort_keys=True, separators=(",", ":"))
    assert trades_digest(TRADES) == hashlib.sha256(canonical.encode()).hexdigest()


def test_evidence_trades_hash_mismatch_refused() -> None:
    _evidence()
    with pytest.raises(ValidationError, match="trades_sha256"):
        _evidence(trades_sha256="0" * 64)
    with pytest.raises(ValidationError, match="trades_sha256"):
        _evidence(trades=[{**TRADES[0], "r": 9.0}], trades_sha256=trades_digest(TRADES))


def test_evidence_trade_outside_range_refused() -> None:
    for closed in ("2025-12-31T23:59:59+00:00", "2026-02-01T00:00:01+00:00"):
        with pytest.raises(ValidationError, match="outside"):
            _evidence([{**TRADES[0], "closed": closed}])
    for edge in ("2026-01-01T00:00:00+00:00", "2026-02-01T00:00:00+00:00"):
        _evidence([{**TRADES[0], "closed": edge}])
    with pytest.raises(ValidationError, match="data_from"):
        _evidence([], data_to=datetime(2026, 1, 1, tzinfo=UTC))


@pytest.mark.parametrize(
    "bad",
    [
        {"pair": "BTC/USDT", "closed": "2026-01-02T00:00:00+00:00"},
        {**TRADES[0], "extra": 1},
        {**TRADES[0], "pair": "BTC/EUR"},
        {**TRADES[0], "pair": 1},
        {**TRADES[0], "closed": "2026-01-02T00:00:00"},
        {**TRADES[0], "closed": "2026-01-02T02:00:00+02:00"},
        {**TRADES[0], "closed": "yesterday"},
        {**TRADES[0], "r": "1.5"},
        {**TRADES[0], "r": True},
        {**TRADES[0], "r": float("nan")},
        {**TRADES[0], "r": float("inf")},
    ],
)
def test_evidence_malformed_trade_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _evidence([bad])


@pytest.mark.parametrize("pair", ["BTC/EUR", "btc/usdt", "BTC/USDT:USDT", ""])
def test_evidence_pairs_are_spot_usdt(pair: str) -> None:
    with pytest.raises(ValidationError, match="spot"):
        _evidence(pairs=["BTC/USDT", "ETH/USDT", pair])


def test_evidence_trade_pair_must_be_listed() -> None:
    with pytest.raises(ValidationError, match="not in pairs"):
        _evidence(pairs=["BTC/USDT"])


def test_evidence_engine_version_not_empty() -> None:
    with pytest.raises(ValidationError, match="engine_version"):
        _evidence(engine_version="")


def test_evidence_trade_rs_round_trip() -> None:
    record = _evidence()
    again = GovernanceEvidence.model_validate(record.model_dump(mode="json"))
    assert again == record
    assert again.trade_rs() == [
        TradeR("BTC/USDT", datetime(2026, 1, 2, tzinfo=UTC), 1.5),
        TradeR("ETH/USDT", datetime(2026, 1, 3, 5, tzinfo=UTC), -1.0),
    ]
