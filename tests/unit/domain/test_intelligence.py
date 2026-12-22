import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from trading_system.domain.decisions import (
    Opportunity,
    RiskCheckResult,
    RiskDecision,
    TradeProposal,
)
from trading_system.domain.enums import RegimeLabel, RiskOutcome, StrategyStatus
from trading_system.domain.intelligence import (
    FeatureSnapshot,
    InvalidTransition,
    RegimeClassification,
    StrategyDefinition,
    StrategyEvaluation,
    revise,
    transition,
)

T0 = datetime(2026, 1, 1, 12, tzinfo=UTC)
ID = uuid.uuid4


def _regime(**kw: Any) -> RegimeClassification:
    base: dict[str, Any] = {
        "recorded_at": T0,
        "feature_snapshot_id": ID(),
        "model_version_id": ID(),
        "label": RegimeLabel.TREND_UP,
        "confidence": "0.7",
        "valid_until": T0 + timedelta(hours=1),
    }
    return RegimeClassification(**(base | kw))


def test_feature_snapshot_decimal_features() -> None:
    fs = FeatureSnapshot(
        recorded_at=T0,
        observation_id=ID(),
        pair="BTC/USDT",
        timeframe="1h",
        as_of=T0,
        features={"rsi_14": Decimal("55.1")},
        feature_set_version="1.0.0",
    )
    assert fs.features["rsi_14"] == Decimal("55.1")
    with pytest.raises(ValidationError):
        FeatureSnapshot(
            recorded_at=T0,
            observation_id=ID(),
            pair="BTC/USDT",
            timeframe="1h",
            as_of=T0,
            features={"rsi_14": 55.1},  # type: ignore[dict-item]
            feature_set_version="1.0.0",
        )


def test_regime_confidence_bounds_and_abstain() -> None:
    with pytest.raises(ValidationError):
        _regime(confidence="1.5")
    assert _regime(label=RegimeLabel.UNCERTAIN).abstained
    assert not _regime().abstained


def test_regime_validity_must_be_in_future() -> None:
    with pytest.raises(ValidationError):
        _regime(valid_until=T0)


def _strategy(**kw: Any) -> StrategyDefinition:
    base: dict[str, Any] = {
        "recorded_at": T0,
        "strategy_key": "trend-ema",
        "name": "Trend EMA",
        "version": "1.0.0",
        "category": "trend_following",
        "description": "baseline",
        "supported_regimes": [RegimeLabel.TREND_UP],
        "timeframes": ["1h"],
        "parameters": {"fast": 20},
        "code_hash": "a" * 64,
        "status": StrategyStatus.DRAFT,
        "enabled": True,
        "config_version_id": ID(),
    }
    return StrategyDefinition(**(base | kw))


S = StrategyStatus
ALLOWED = [
    (S.DRAFT, S.BACKTESTED),
    (S.BACKTESTED, S.VALIDATED),
    (S.VALIDATED, S.SUSPENDED),
    (S.SUSPENDED, S.VALIDATED),
    (S.DRAFT, S.RETIRED),
    (S.BACKTESTED, S.RETIRED),
    (S.VALIDATED, S.RETIRED),
    (S.SUSPENDED, S.RETIRED),
    (S.DRAFT, S.SCREENED),
    (S.BACKTESTED, S.SCREENED),
    (S.SCREENED, S.CONFIRMED),
    (S.CONFIRMED, S.PAPER),
    (S.PAPER, S.SUSPENDED),
    (S.SUSPENDED, S.PAPER),
    (S.SCREENED, S.RETIRED),
    (S.CONFIRMED, S.RETIRED),
    (S.PAPER, S.RETIRED),
]


@pytest.mark.parametrize("frm, to", ALLOWED)
def test_allowed_transitions(frm: StrategyStatus, to: StrategyStatus) -> None:
    cur = _strategy(status=frm)
    nxt = transition(cur, to, T0 + timedelta(minutes=1))
    assert nxt.status is to
    assert nxt.id != cur.id
    assert (nxt.strategy_key, nxt.version, nxt.code_hash) == (
        cur.strategy_key,
        cur.version,
        cur.code_hash,
    )


@pytest.mark.parametrize(
    "frm, to",
    [(f, t) for f in StrategyStatus for t in StrategyStatus if (f, t) not in ALLOWED],
)
def test_forbidden_transitions(frm: StrategyStatus, to: StrategyStatus) -> None:
    with pytest.raises(InvalidTransition):
        transition(_strategy(status=frm), to, T0 + timedelta(minutes=1))


def test_transition_time_must_not_go_backwards() -> None:
    with pytest.raises(InvalidTransition):
        transition(_strategy(), S.BACKTESTED, T0 - timedelta(minutes=1))


def test_revise_resets_to_draft() -> None:
    cur = _strategy(status=S.VALIDATED)
    new = revise(cur, T0 + timedelta(minutes=1), parameters={"fast": 21})
    assert new.status is S.DRAFT
    assert new.parameters == {"fast": 21}
    assert new.strategy_key == cur.strategy_key
    assert not new.eligible
    with pytest.raises(ValueError):
        revise(cur, T0 + timedelta(minutes=1))  # nothing changed


def test_eligibility() -> None:
    assert _strategy(status=S.VALIDATED).eligible
    assert _strategy(status=S.PAPER).eligible
    assert not _strategy(status=S.CONFIRMED).eligible
    assert not _strategy(status=S.VALIDATED, enabled=False).eligible
    assert not _strategy(status=S.DRAFT).eligible


def test_bad_strategy_fields() -> None:
    with pytest.raises(ValidationError):
        _strategy(version="1.0")
    with pytest.raises(ValidationError):
        _strategy(strategy_key="Trend EMA")
    with pytest.raises(ValidationError):
        _strategy(code_hash="x")


def test_evaluation_and_opportunity() -> None:
    ev = StrategyEvaluation(
        recorded_at=T0,
        strategy_definition_id=ID(),
        regime_id=ID(),
        pair="BTC/USDT",
        eligible=True,
        score="0.8",
        reasons=["regime match"],
    )
    Opportunity(
        recorded_at=T0, evaluation_id=ev.id, pair="BTC/USDT", rank=1, expected_edge_bps="12"
    )
    with pytest.raises(ValidationError):
        Opportunity(
            recorded_at=T0, evaluation_id=ev.id, pair="BTC/USDT", rank=0, expected_edge_bps="1"
        )


def _proposal(**kw: Any) -> TradeProposal:
    key = TradeProposal.key_for("trend-ema", "1.0.0", "BTC/USDT", "1h", T0)
    base: dict[str, Any] = {
        "recorded_at": T0,
        "opportunity_id": ID(),
        "strategy_definition_id": ID(),
        "pair": "BTC/USDT",
        "timeframe": "1h",
        "candle_open_time": T0,
        "entry_price": "100",
        "stop_price": "97",
        "proposed_notional": "20",
        "idempotency_key": key,
    }
    return TradeProposal(**(base | kw))


def test_proposal_long_only_with_stop_below_entry() -> None:
    p = _proposal()
    assert p.side.value == "BUY"
    with pytest.raises(ValidationError):
        _proposal(stop_price="100")
    with pytest.raises(ValidationError):
        _proposal(side="SELL")
    with pytest.raises(ValidationError):
        _proposal(proposed_notional="0")


def test_idempotency_key_deterministic() -> None:
    k = TradeProposal.key_for
    assert k("a", "1.0.0", "BTC/USDT", "1h", T0) == k("a", "1.0.0", "BTC/USDT", "1h", T0)
    assert k("a", "1.0.0", "BTC/USDT", "1h", T0) != k(
        "a", "1.0.0", "BTC/USDT", "1h", T0 + timedelta(hours=1)
    )
    assert k("a", "1.0.0", "BTC/USDT", "1h", T0) != k("a", "1.0.1", "BTC/USDT", "1h", T0)
    assert len(k("a", "1.0.0", "BTC/USDT", "1h", T0)) == 64


def _check(passed: bool) -> RiskCheckResult:
    return RiskCheckResult(code="MAX_POSITIONS", passed=passed, measured="1", limit="1")


def _decision(outcome: RiskOutcome, checks: list[RiskCheckResult], notional: str | None) -> Any:
    return RiskDecision(
        recorded_at=T0,
        proposal_id=ID(),
        config_version_id=ID(),
        engine_version="0.1.0",
        outcome=outcome,
        checks=checks,
        approved_notional=notional,
    )


def test_approved_needs_all_checks_passed_and_notional() -> None:
    assert _decision(RiskOutcome.APPROVED, [_check(True)], "20").approved_notional == Decimal("20")
    with pytest.raises(ValidationError):
        _decision(RiskOutcome.APPROVED, [_check(True), _check(False)], "20")
    with pytest.raises(ValidationError):
        _decision(RiskOutcome.APPROVED, [_check(True)], None)
    with pytest.raises(ValidationError):
        _decision(RiskOutcome.APPROVED, [], "20")


@pytest.mark.parametrize(
    "outcome", [RiskOutcome.REJECTED, RiskOutcome.DEFERRED, RiskOutcome.REQUIRES_REVIEW]
)
def test_non_approved_needs_a_failed_check_and_no_notional(outcome: RiskOutcome) -> None:
    _decision(outcome, [_check(False)], None)
    with pytest.raises(ValidationError):
        _decision(outcome, [_check(True)], None)
    with pytest.raises(ValidationError):
        _decision(outcome, [_check(False)], "20")


def test_idempotency_key_is_timezone_independent() -> None:
    from datetime import timezone

    k = TradeProposal.key_for
    cairo = T0.astimezone(timezone(timedelta(hours=2)))
    assert k("a", "1.0.0", "BTC/USDT", "1h", T0) == k("a", "1.0.0", "BTC/USDT", "1h", cairo)
    with pytest.raises(ValueError, match="timezone"):
        k("a", "1.0.0", "BTC/USDT", "1h", T0.replace(tzinfo=None))


def test_successor_must_be_strictly_later() -> None:
    with pytest.raises(InvalidTransition):
        transition(_strategy(), S.BACKTESTED, T0)
    with pytest.raises(InvalidTransition):
        revise(_strategy(), T0, parameters={"fast": 21})
