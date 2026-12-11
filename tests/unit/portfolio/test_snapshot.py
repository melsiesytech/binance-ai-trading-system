from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal as D

import pytest

from trading_system.portfolio.snapshot import (
    ClosedTrade,
    MarkedPosition,
    build_snapshot,
    day_start,
    week_start,
)

# Wednesday 2026-12-09 15:00 UTC
NOW = datetime(2026, 12, 9, 15, tzinfo=UTC)


def pos(
    amount: str = "0.001",
    entry: str = "60000",
    mark: str = "61000",
    opened: datetime = NOW - timedelta(days=3),
) -> MarkedPosition:
    return MarkedPosition(
        pair="BTC/USDT",
        amount=D(amount),
        avg_entry_price=D(entry),
        mark_price=D(mark),
        opened_at=opened,
    )


def test_boundaries() -> None:
    assert day_start(NOW) == datetime(2026, 12, 9, tzinfo=UTC)
    assert week_start(NOW) == datetime(2026, 12, 7, tzinfo=UTC)  # Monday
    monday = datetime(2026, 12, 7, 0, 0, tzinfo=UTC)
    assert week_start(monday) == monday and day_start(monday) == monday


def test_equity_and_pnl_arithmetic() -> None:
    s = build_snapshot(
        NOW,
        D("40"),
        [pos()],
        [ClosedTrade("ETH/USDT", NOW - timedelta(days=5), D("-1.5"))],
        D("0.12"),
        None,
        None,
        True,
    )
    assert s.positions_value == D("61.000")
    assert s.equity == D("101.000")
    assert s.unrealised_pnl == D("1.000")
    assert s.realised_pnl == D("-1.5")
    assert s.fees_paid == D("0.12")
    assert s.available_cash == D("40")
    assert s.open_positions == 1 and s.state_consistent
    assert s.as_of == NOW and s.recorded_at == NOW
    assert s.peak_equity == s.equity  # first snapshot


def test_first_snapshot_backs_out_todays_and_this_weeks_results() -> None:
    closed = [
        ClosedTrade("ETH/USDT", NOW - timedelta(hours=2), D("-2")),  # today
        ClosedTrade("SOL/USDT", NOW - timedelta(days=2), D("3")),  # this week (Monday)
        ClosedTrade("SOL/USDT", NOW - timedelta(days=9), D("5")),  # last week
    ]
    opened_today = pos(entry="60000", mark="59000", opened=NOW - timedelta(hours=1))
    s = build_snapshot(NOW, D("40"), [opened_today], closed, D("0"), None, None, True)
    assert s.equity == D("99.000")
    # day start = equity − today's realised − unrealised on positions opened today
    assert s.day_start_equity == D("99.000") - D("-2") - D("-1.000")
    assert s.week_start_equity == D("99.000") - D("1") - D("-1.000")


def test_carries_boundaries_within_period_and_rolls_over() -> None:
    first = build_snapshot(NOW, D("100"), [], [], D("0"), None, None, True)
    first = first.model_copy(
        update={
            "day_start_equity": D("103"),
            "week_start_equity": D("104"),
            "peak_equity": D("110"),
        }
    )
    later = build_snapshot(NOW + timedelta(hours=1), D("98"), [], [], D("0"), first, None, True)
    assert later.day_start_equity == D("103") and later.week_start_equity == D("104")
    tomorrow = build_snapshot(NOW + timedelta(hours=10), D("97"), [], [], D("0"), later, None, True)
    assert tomorrow.day_start_equity == later.equity  # last equity before midnight
    assert tomorrow.week_start_equity == D("104")
    next_week = build_snapshot(
        datetime(2026, 12, 14, 1, tzinfo=UTC), D("96"), [], [], D("0"), tomorrow, None, True
    )
    assert next_week.week_start_equity == tomorrow.equity
    assert next_week.day_start_equity == tomorrow.equity


def test_peak_is_monotonic_between_resets() -> None:
    s = build_snapshot(NOW, D("100"), [], [], D("0"), None, None, True)
    peaks = []
    for i, cash in enumerate(["105", "101", "108", "90"], start=1):
        s = build_snapshot(NOW + timedelta(minutes=i), D(cash), [], [], D("0"), s, None, True)
        peaks.append(s.peak_equity)
    assert peaks == [D("105"), D("105"), D("108"), D("108")]


def test_reset_baseline_replaces_the_old_peak() -> None:
    s = build_snapshot(NOW, D("110"), [], [], D("0"), None, None, True)
    s = build_snapshot(NOW + timedelta(minutes=1), D("100"), [], [], D("0"), s, None, True)
    assert s.peak_equity == D("110")
    after = build_snapshot(NOW + timedelta(minutes=2), D("99"), [], [], D("0"), s, D("100"), True)
    assert after.peak_equity == D("100")
    up = build_snapshot(NOW + timedelta(minutes=3), D("102"), [], [], D("0"), after, None, True)
    assert up.peak_equity == D("102")


def test_inconsistent_state_is_recorded() -> None:
    s = build_snapshot(NOW, D("100"), [], [], D("0"), None, None, False)
    assert s.state_consistent is False


def test_snapshot_must_move_forward() -> None:
    s = build_snapshot(NOW, D("100"), [], [], D("0"), None, None, True)
    with pytest.raises(ValueError):
        build_snapshot(NOW, D("100"), [], [], D("0"), s, None, True)
