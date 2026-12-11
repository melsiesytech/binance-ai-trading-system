"""Fundamental assessments are stored append-only like every other ledger record."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from trading_system.domain.fundamentals import CATEGORIES, FundamentalAssessment, SourceRef
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger

T0 = datetime(2026, 1, 1, 12, tzinfo=UTC)


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    eng = make_engine(ledger_url)
    yield Ledger(eng)
    eng.dispose()


def _assessment() -> FundamentalAssessment:
    return FundamentalAssessment(
        recorded_at=T0,
        pair="ETH/USDT",
        as_of=T0,
        flags=dict.fromkeys(CATEGORIES, "CLEAR") | {"macro": "BLOCK"},
        reasons={"macro": "FOMC 19:00"},
        sources=[SourceRef(category="macro", name="macro.yaml", fetched_at=T0, sha256="c" * 64)],
        valid_until=T0 + timedelta(hours=1),
        version="1.0.0",
    )


def test_round_trip(ledger: Ledger) -> None:
    stored = ledger.record(_assessment())
    assert ledger.get(FundamentalAssessment, stored.id) == stored
    assert ledger.latest(FundamentalAssessment, pair="ETH/USDT") == stored


def test_append_only(ledger: Ledger) -> None:
    ledger.record(_assessment())
    with ledger._engine.begin() as conn, pytest.raises(DBAPIError):  # noqa: SLF001
        conn.execute(text("DELETE FROM fundamental_assessments"))
