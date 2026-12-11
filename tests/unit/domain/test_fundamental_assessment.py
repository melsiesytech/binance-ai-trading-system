"""FundamentalAssessment: block-only flags with the sources they came from."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from trading_system.domain.fundamentals import CATEGORIES, FundamentalAssessment, SourceRef

T0 = datetime(2026, 1, 1, 12, tzinfo=UTC)
H = "b" * 64


def make(**over: object) -> FundamentalAssessment:
    data: dict[str, object] = {
        "recorded_at": T0,
        "pair": "BTC/USDT",
        "as_of": T0,
        "flags": {"macro": "BLOCK", "token_unlocks": "CLEAR", "exchange_events": "UNKNOWN"},
        "reasons": {"macro": "US CPI 12:30", "exchange_events": "source stale"},
        "sources": [SourceRef(category="macro", name="macro.yaml", fetched_at=T0, sha256=H)],
        "valid_until": T0 + timedelta(hours=1),
        "version": "1.0.0",
    }
    data.update(over)
    return FundamentalAssessment.model_validate(data)


def test_valid_assessment_lists_blocking_categories() -> None:
    a = make()
    assert a.blocking == ["exchange_events", "macro"]


def test_every_category_must_be_assessed() -> None:
    with pytest.raises(ValidationError, match="every category"):
        make(flags={"macro": "CLEAR"})


def test_unknown_category_refused() -> None:
    flags = dict.fromkeys(CATEGORIES, "CLEAR") | {"weather": "CLEAR"}
    with pytest.raises(ValidationError):
        make(flags=flags)


def test_valid_until_after_as_of() -> None:
    with pytest.raises(ValidationError, match="valid_until"):
        make(valid_until=T0)


def test_flag_values_limited() -> None:
    with pytest.raises(ValidationError):
        make(flags=dict.fromkeys(CATEGORIES, "MAYBE"))
