"""The transition writer: three rows or none, illegal and stale changes refused."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from trading_system.config.risk import load_risk_config
from trading_system.domain.decisions import TradeProposal
from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.governance import StrategyTransition
from trading_system.domain.intelligence import FeatureSnapshot, StrategyDefinition
from trading_system.domain.versions import ConfigVersion
from trading_system.evidence.trials import spec_hash
from trading_system.governance.states import (
    RuleStamp,
    TransitionRefused,
    apply_transition,
    ever_retired,
    identity,
)
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger, StaleState

ROOT = Path(__file__).resolve().parents[2]
S = StrategyStatus
T0 = datetime(2026, 1, 1, 12, tzinfo=UTC)
STAMP = RuleStamp(rules_sha256="b" * 64, rules_signed=True, gate_thresholds_sha256="c" * 64)
SECOND = timedelta(seconds=1)


@pytest.fixture
def engine(ledger_url: str) -> Iterator[Engine]:
    eng = make_engine(ledger_url)
    yield eng
    eng.dispose()


@pytest.fixture
def ledger(engine: Engine) -> Ledger:
    return Ledger(engine)


@pytest.fixture
def config(ledger: Ledger) -> ConfigVersion:
    risk = load_risk_config(ROOT / "config/risk/provisional.yaml")
    return ledger.record(ConfigVersion.for_risk(risk, T0))


def _row(
    ledger: Ledger, config: ConfigVersion, status: StrategyStatus, **kw: Any
) -> StrategyDefinition:
    base: dict[str, Any] = {
        "recorded_at": T0,
        "strategy_key": "trend-ema",
        "name": "Trend EMA",
        "version": "1.0.0",
        "category": "trend_following",
        "description": "baseline",
        "supported_regimes": [],
        "timeframes": ["1h"],
        "parameters": {},
        "code_hash": "a" * 64,
        "status": status,
        "enabled": True,
        "config_version_id": config.id,
    }
    return ledger.record(StrategyDefinition(**(base | kw)))


def _apply(
    ledger: Ledger,
    current: StrategyDefinition,
    to: StrategyStatus,
    *,
    now: datetime = T0 + SECOND,
    **kw: Any,
) -> tuple[StrategyDefinition, StrategyTransition]:
    args: dict[str, Any] = {
        "trigger": "rules",
        "rule": "test.rule",
        "reason": "because",
        "evidence": {"trials": 3},
        "stamp": STAMP,
        "event_kind": "strategy.screened",
        "now": now,
    }
    return apply_transition(ledger, current, to, **(args | kw))


def _counts(engine: Engine) -> tuple[int, int, int]:
    with engine.connect() as conn:
        a, b, c = (
            conn.execute(text(f"SELECT count(*) FROM {t}")).scalar_one()  # noqa: S608
            for t in ("strategy_definitions", "strategy_transitions", "system_events")
        )
    return int(a), int(b), int(c)


def test_identity_matches_validate_spec_hash(ledger: Ledger, config: ConfigVersion) -> None:
    row = _row(ledger, config, S.DRAFT)
    assert identity(ledger, row) == spec_hash("trend-ema", "1.0.0", config.config_hash, "a" * 64)
    orphan = row.model_copy(update={"config_version_id": uuid.uuid4()})
    with pytest.raises(TransitionRefused, match="config version"):
        identity(ledger, orphan)


def test_apply_transition_writes_the_three_rows(
    ledger: Ledger, engine: Engine, config: ConfigVersion
) -> None:
    current = _row(ledger, config, S.DRAFT)
    row, record = _apply(ledger, current, S.SCREENED, event_payload={"report": "r.json"})
    assert _counts(engine) == (2, 1, 1)
    assert ledger.latest(StrategyDefinition, strategy_key="trend-ema") == row
    assert ledger.get(StrategyTransition, record.id) == record
    assert row.status is S.SCREENED
    assert (record.definition_id, record.previous_definition_id) == (row.id, current.id)
    assert (record.from_status, record.to_status) == (S.DRAFT, S.SCREENED)
    assert record.spec_hash == identity(ledger, current)
    assert (record.rules_sha256, record.rules_signed) == ("b" * 64, True)
    assert record.gate_thresholds_sha256 == "c" * 64
    assert record.evidence == {"trials": 3}
    event = ledger.latest_event(["strategy.screened"])
    assert event is not None
    assert event.payload == {
        "strategy": "trend-ema",
        "version": "1.0.0",
        "from": "DRAFT",
        "to": "SCREENED",
        "definition_id": str(row.id),
        "transition_id": str(record.id),
        "rule": "test.rule",
        "reason": "because",
        "report": "r.json",
    }


@pytest.mark.parametrize(
    "bad, error",
    [
        ({"event_kind": "Not A Kind"}, ValidationError),
        ({"reason": ""}, ValidationError),
        ({"event_payload": {"x": object()}}, Exception),  # fails inside the transaction
    ],
)
def test_apply_transition_writes_three_rows_atomically(
    ledger: Ledger,
    engine: Engine,
    config: ConfigVersion,
    bad: dict[str, Any],
    error: type[Exception],
) -> None:
    current = _row(ledger, config, S.DRAFT)
    with pytest.raises(error):
        _apply(ledger, current, S.SCREENED, **bad)
    assert _counts(engine) == (1, 0, 0)


def test_record_all_rolls_back_every_row(
    ledger: Ledger, engine: Engine, config: ConfigVersion
) -> None:
    stored = ledger.record(SystemEvent(recorded_at=T0, kind="ops.test"))
    fresh = SystemEvent(recorded_at=T0, kind="ops.other")
    with pytest.raises(IntegrityError):
        ledger.record_all([fresh, stored])
    assert ledger.get(SystemEvent, fresh.id) is None
    assert ledger.record_all([fresh]) == [fresh]


def test_record_all_refuses_records_with_their_own_checks(ledger: Ledger) -> None:
    for model in (TradeProposal, FeatureSnapshot):
        with pytest.raises(TypeError):
            ledger.record_all([model.model_construct()])


def test_record_all_newest_check(ledger: Ledger, engine: Engine, config: ConfigVersion) -> None:
    _row(ledger, config, S.DRAFT)
    event = SystemEvent(recorded_at=T0, kind="ops.test")
    with pytest.raises(StaleState, match="status changed meanwhile"):
        ledger.record_all(
            [event],
            newest_check=(StrategyDefinition, {"strategy_key": "trend-ema"}, uuid.uuid4()),
        )
    assert _counts(engine) == (1, 0, 0)


@pytest.mark.parametrize("frm, to", [(S.DRAFT, S.PAPER), (S.SUSPENDED, S.CONFIRMED)])
def test_illegal_transition_refused(
    ledger: Ledger,
    engine: Engine,
    config: ConfigVersion,
    frm: StrategyStatus,
    to: StrategyStatus,
) -> None:
    current = _row(ledger, config, frm)
    with pytest.raises(TransitionRefused, match="not allowed") as refused:
        _apply(ledger, current, to)
    assert len(refused.value.reasons) == 1
    assert _counts(engine) == (1, 0, 0)


def test_retired_spec_hash_never_advances(
    ledger: Ledger, engine: Engine, config: ConfigVersion
) -> None:
    _row(ledger, config, S.RETIRED)
    # the code is reverted: registry sync records a DRAFT row with the retired hash
    draft = _row(ledger, config, S.DRAFT, recorded_at=T0 + SECOND)
    spec = identity(ledger, draft)
    assert ever_retired(ledger, spec)
    assert not ever_retired(ledger, "0" * 64)
    with pytest.raises(TransitionRefused) as refused:
        _apply(ledger, draft, S.SCREENED, now=T0 + 2 * SECOND)
    assert refused.value.reasons == [
        f"spec {spec[:8]} was retired: a retired spec is never re-promoted"
    ]
    assert _counts(engine) == (2, 0, 0)
    row, _ = _apply(ledger, draft, S.RETIRED, now=T0 + 2 * SECOND)  # less risk: allowed
    assert row.status is S.RETIRED


def test_concurrent_transition_refused(
    ledger: Ledger, engine: Engine, config: ConfigVersion
) -> None:
    current = _row(ledger, config, S.PAPER)
    _apply(ledger, current, S.SUSPENDED)
    with pytest.raises(TransitionRefused) as refused:
        _apply(ledger, current, S.RETIRED, now=T0 + 2 * SECOND)
    assert refused.value.reasons == ["status changed meanwhile"]
    assert _counts(engine) == (2, 1, 1)


def test_simultaneous_transitions_leave_one_winner(
    ledger: Ledger, engine: Engine, config: ConfigVersion
) -> None:
    current = _row(ledger, config, S.PAPER)
    barrier = threading.Barrier(2)
    outcomes: list[str] = []

    def change(to: StrategyStatus, at: datetime) -> None:
        barrier.wait()
        try:
            _apply(ledger, current, to, now=at)
        except TransitionRefused as exc:
            outcomes.append(exc.reasons[0])
        else:
            outcomes.append("won")

    threads = [
        threading.Thread(target=change, args=(S.SUSPENDED, T0 + SECOND)),
        threading.Thread(target=change, args=(S.RETIRED, T0 + 2 * SECOND)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert sorted(outcomes) == ["status changed meanwhile", "won"]
    assert _counts(engine) == (2, 1, 1)
