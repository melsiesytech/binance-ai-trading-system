"""The committed macro calendar: valid, sorted, sourced, and in UTC across DST changes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from trading_system.intelligence.fundamentals import load_sources

ROOT = Path(__file__).resolve().parents[3]
(CAL,) = load_sources([ROOT / "config/fundamentals/macro.yaml"])


def test_shape() -> None:
    assert CAL.source == "macro-calendar" and CAL.category == "macro"
    starts = [o.starts_at for o in CAL.observations]
    assert starts == sorted(starts)
    assert len(set(zip(starts, [o.detail for o in CAL.observations], strict=True))) == len(starts)
    assert all(o.source.startswith("https://www.") for o in CAL.observations)
    assert all(o.asset is None for o in CAL.observations)
    assert all(o.starts_at - o.known_at == timedelta(days=30) for o in CAL.observations)
    assert all(CAL.covers(o.starts_at) for o in CAL.observations)


def test_counts_per_kind() -> None:
    kinds = [o.detail for o in CAL.observations]
    assert kinds.count("US CPI release") == 24
    assert kinds.count("US Employment Situation (NFP)") == 24
    assert kinds.count("FOMC statement") == 16


@pytest.mark.parametrize(
    ("detail", "utc"),
    [
        ("US CPI release", datetime(2026, 1, 13, 13, 30, tzinfo=UTC)),  # EST
        ("US CPI release", datetime(2026, 3, 11, 12, 30, tzinfo=UTC)),  # EDT from Mar 8
        ("US CPI release", datetime(2026, 11, 10, 13, 30, tzinfo=UTC)),  # EST from Nov 1
        ("FOMC statement", datetime(2026, 6, 17, 18, 0, tzinfo=UTC)),  # EDT
        ("FOMC statement", datetime(2026, 12, 9, 19, 0, tzinfo=UTC)),  # EST
        ("US Employment Situation (NFP)", datetime(2026, 2, 11, 13, 30, tzinfo=UTC)),
    ],
)
def test_spot_checked_dates(detail: str, utc: datetime) -> None:
    assert any(o.detail == detail and o.starts_at == utc for o in CAL.observations)


def test_committed_calendar_stays_usable_in_dry_run_until_its_coverage_ends() -> None:
    """The calendar declares its own coverage, so it must not go stale on a review date
    before that: a quiet day in mid-2027 is CLEAR, and the day after coverage is UNKNOWN."""
    from trading_system.intelligence.fundamentals import assess, load_policy

    policy = load_policy(ROOT / "config/fundamentals/policy.yaml")
    quiet = datetime(2027, 6, 1, 6, tzinfo=UTC)
    flags = assess("BTC/USDT", quiet, [CAL], policy, research=False).flags
    assert flags["macro"] == "CLEAR"
    after = assess("BTC/USDT", datetime(2028, 1, 2, tzinfo=UTC), [CAL], policy, research=False)
    assert after.flags["macro"] == "UNKNOWN"
