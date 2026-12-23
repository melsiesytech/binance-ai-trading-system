from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from trading_system.research.data.quality import gap_report

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _opens(hours: list[int]) -> pd.Series:
    return pd.Series([T0 + timedelta(hours=h) for h in hours])


def _without(total: int, missing: range) -> list[int]:
    return [h for h in range(total) if h not in missing]


def test_six_hour_gap_passes_seven_fails() -> None:
    six = gap_report(_opens(_without(48, range(10, 16))), "1h", T0, T0 + timedelta(hours=48))
    seven = gap_report(_opens(_without(48, range(10, 17))), "1h", T0, T0 + timedelta(hours=48))
    assert six.max_gap_hours == 6.0 and seven.max_gap_hours == 7.0


def test_missing_share_boundary() -> None:
    end = T0 + timedelta(hours=8760)
    eight = gap_report(_opens(_without(8760, range(0, 16, 2))), "1h", T0, end)
    nine = gap_report(_opens(_without(8760, range(0, 18, 2))), "1h", T0, end)
    assert (eight.missing, round(eight.missing_share, 6)) == (8, 0.000913)
    assert (nine.missing, round(nine.missing_share, 6)) == (9, 0.001027)
    assert eight.expected == 8760


def test_gaps_listed_with_bounds() -> None:
    r = gap_report(_opens([0, 1, 4, 5, 8, 9]), "1h", T0, T0 + timedelta(hours=10))
    assert r.gaps == [
        (T0 + timedelta(hours=2), T0 + timedelta(hours=4)),
        (T0 + timedelta(hours=6), T0 + timedelta(hours=8)),
    ]
    assert r.missing == 4


def test_duplicates_counted() -> None:
    r = gap_report(_opens([0, 1, 1, 2, 2, 2]), "1h", T0, T0 + timedelta(hours=3))
    assert r.duplicates == 3 and r.missing == 0 and r.max_gap_hours == 0.0


def _stored(tmp_path, rows: int):  # type: ignore[no-untyped-def]
    from research.helpers import kline_zip
    from trading_system.research.data.archive import parse_klines
    from trading_system.research.data.store import ResearchStore

    store = ResearchStore(tmp_path)
    df, _ = parse_klines(
        kline_zip("BTCUSDT", "1h", "2024-03", rows, start=datetime(2024, 3, 1, tzinfo=UTC)), "1h"
    )
    store.write_klines("1h", "BTCUSDT", "2024-03", df)
    return store


def test_live_symbol_window_ends_at_last_complete_day(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from trading_system.research.data.quality import data_report

    store = _stored(tmp_path, 24 * 14)  # last candle 2024-03-14 23:00
    now = datetime(2024, 3, 15, 14, 30, tzinfo=UTC)  # mid-day: today's file not ingestable yet
    row = data_report(store, "1h", now)[0]
    assert row["delisted"] is False and row["stale"] is False
    assert row["history"]["missing"] == 0 and row["last_365d"]["max_gap_hours"] == 0.0


def test_live_symbol_behind_last_complete_day_is_stale(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from trading_system.research.data.quality import data_report

    store = _stored(tmp_path, 24 * 10)  # last candle 2024-03-10 23:00
    now = datetime(2024, 3, 15, 14, 30, tzinfo=UTC)
    row = data_report(store, "1h", now)[0]
    assert row["delisted"] is False and row["stale"] is True
    assert row["history"]["max_gap_hours"] == 96.0  # still reported as a gap too
