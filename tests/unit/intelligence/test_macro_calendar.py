"""The committed macro calendar: valid, sorted, sourced, and in UTC across DST changes."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from trading_system.intelligence.fundamentals import coverage, load_sources

ROOT = Path(__file__).resolve().parents[3]
(CAL,) = load_sources([ROOT / "config/fundamentals/macro.yaml"])
_spec = importlib.util.spec_from_file_location(
    "build_macro_calendar", ROOT / "scripts/build_macro_calendar.py"
)
assert _spec is not None and _spec.loader is not None
_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_script)
RESCHEDULED = _script.RESCHEDULED


def test_shape() -> None:
    assert CAL.source == "macro-calendar" and CAL.category == "macro"
    starts = [o.starts_at for o in CAL.observations]
    assert starts == sorted(starts)
    assert len(set(zip(starts, [o.detail for o in CAL.observations], strict=True))) == len(starts)
    assert all(o.source.startswith("https://www.") for o in CAL.observations)
    assert all(o.asset is None for o in CAL.observations)
    assert all(CAL.covers(o.starts_at) for o in CAL.observations)


def test_counts_per_kind() -> None:
    kinds = [o.detail for o in CAL.observations]
    assert kinds.count("US CPI release") == 59
    assert kinds.count("US Employment Situation (NFP)") == 59
    assert kinds.count("FOMC statement") == 40


def test_known_at_rule() -> None:
    et = ZoneInfo("America/New_York")
    moved = 0
    for o in CAL.observations:
        key = (o.detail, o.starts_at.astimezone(et).date())
        if key in RESCHEDULED:
            moved += 1
            assert o.starts_at - o.known_at == timedelta(hours=24)
        else:
            assert o.starts_at - o.known_at == timedelta(days=30)
    assert moved == len(RESCHEDULED) == 4


def test_backtests_from_2023_report_macro_covered() -> None:
    cover = coverage([CAL], datetime(2023, 1, 2, tzinfo=UTC), datetime(2026, 12, 1, tzinfo=UTC))
    assert cover["macro"] == "covered"


@pytest.mark.parametrize(
    ("detail", "utc"),
    [
        ("US CPI release", datetime(2026, 1, 13, 13, 30, tzinfo=UTC)),  # EST
        ("US CPI release", datetime(2026, 3, 11, 12, 30, tzinfo=UTC)),  # EDT from Mar 8
        ("US CPI release", datetime(2026, 11, 10, 13, 30, tzinfo=UTC)),  # EST from Nov 1
        ("FOMC statement", datetime(2026, 6, 17, 18, 0, tzinfo=UTC)),  # EDT
        ("FOMC statement", datetime(2026, 12, 9, 19, 0, tzinfo=UTC)),  # EST
        ("US Employment Situation (NFP)", datetime(2026, 2, 11, 13, 30, tzinfo=UTC)),
        ("FOMC statement", datetime(2023, 3, 22, 18, 0, tzinfo=UTC)),  # EDT
        ("US CPI release", datetime(2024, 1, 11, 13, 30, tzinfo=UTC)),
        ("US Employment Situation (NFP)", datetime(2025, 11, 20, 13, 30, tzinfo=UTC)),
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
