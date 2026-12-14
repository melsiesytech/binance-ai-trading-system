"""Write config/fundamentals/macro.yaml from official US release schedules.

Dates were read from the official pages on 2026-12-11 (BLS CPI and Employment Situation
schedules, including the 2025 lapse revisions; Federal Reserve FOMC calendar); the 2023-2025
dates were re-checked against the BLS yearly schedule pages and the FOMC calendar on
2026-12-14. Times are US Eastern and converted to UTC here, so daylight saving is handled by
``zoneinfo``. ``known_at`` is 30 days before each release: every one of these schedules was
public earlier than that, so a backtest never sees a date before it was knowable. Releases
moved at short notice (``RESCHEDULED``) carry an explicit ``known_at`` of 24 hours before.

Run: uv run python scripts/build_macro_calendar.py
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ET = ZoneInfo("America/New_York")
OUT = Path(__file__).resolve().parents[1] / "config/fundamentals/macro.yaml"
BLS_CPI = "https://www.bls.gov/schedule/news_release/cpi.htm"
BLS_2023 = "https://www.bls.gov/schedule/2023/home.htm"
BLS_2024 = "https://www.bls.gov/schedule/2024/home.htm"
BLS_2025 = "https://www.bls.gov/schedule/2025/home.htm"
BLS_2026 = "https://www.bls.gov/schedule/2026/home.htm"
BLS_EMP = "https://www.bls.gov/schedule/news_release/empSit.htm"
BLS_CPS = "https://www.bls.gov/cps/publications/release-calendar.htm"
FED = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"

CPI_KIND = "US CPI release"
NFP_KIND = "US Employment Situation (NFP)"
# Releases moved at short notice (2025 lapse in appropriations): explicit known_at, 24 h before.
RESCHEDULED: dict[tuple[str, date], datetime] = {
    (CPI_KIND, date(2025, 10, 24)): datetime(2025, 10, 23, 12, 30, tzinfo=UTC),
    (CPI_KIND, date(2025, 12, 18)): datetime(2025, 12, 17, 13, 30, tzinfo=UTC),
    (NFP_KIND, date(2025, 11, 20)): datetime(2025, 11, 19, 13, 30, tzinfo=UTC),
    (NFP_KIND, date(2025, 12, 16)): datetime(2025, 12, 15, 13, 30, tzinfo=UTC),
}


def _days(year: int, pairs: list[tuple[int, int]], source: str) -> list[tuple[date, str]]:
    return [(date(year, m, d), source) for m, d in pairs]


CPI = [  # 08:30 ET
    *_days(
        2023,
        [
            (1, 12),
            (2, 14),
            (3, 14),
            (4, 12),
            (5, 10),
            (6, 13),
            (7, 12),
            (8, 10),
            (9, 13),
            (10, 12),
            (11, 14),
            (12, 12),
        ],
        BLS_2023,
    ),
    *_days(
        2024,
        [
            (1, 11),
            (2, 13),
            (3, 12),
            (4, 10),
            (5, 15),
            (6, 12),
            (7, 11),
            (8, 14),
            (9, 11),
            (10, 10),
            (11, 13),
            (12, 11),
        ],
        BLS_2024,
    ),
    *_days(
        2025,
        [
            (1, 15),
            (2, 12),
            (3, 12),
            (4, 10),
            (5, 13),
            (6, 11),
            (7, 15),
            (8, 12),
            (9, 11),
            (10, 24),
            (12, 18),
        ],
        BLS_2025,
    ),
    *[
        (date(2026, m, d), BLS_2026)
        for m, d in [
            (1, 13),
            (2, 13),
            (3, 11),
            (4, 10),
            (5, 12),
            (6, 10),
            (7, 14),
            (8, 12),
            (9, 11),
            (10, 14),
            (11, 10),
            (12, 10),
        ]
    ],
    *[
        (date(2027, m, d), BLS_CPI)
        for m, d in [
            (1, 13),
            (2, 11),
            (3, 10),
            (4, 13),
            (5, 12),
            (6, 10),
            (7, 14),
            (8, 11),
            (9, 14),
            (10, 14),
            (11, 10),
            (12, 10),
        ]
    ],
]
NFP = [  # Employment Situation, 08:30 ET
    *_days(
        2023,
        [
            (1, 6),
            (2, 3),
            (3, 10),
            (4, 7),
            (5, 5),
            (6, 2),
            (7, 7),
            (8, 4),
            (9, 1),
            (10, 6),
            (11, 3),
            (12, 8),
        ],
        BLS_2023,
    ),
    *_days(
        2024,
        [
            (1, 5),
            (2, 2),
            (3, 8),
            (4, 5),
            (5, 3),
            (6, 7),
            (7, 5),
            (8, 2),
            (9, 6),
            (10, 4),
            (11, 1),
            (12, 6),
        ],
        BLS_2024,
    ),
    *_days(
        2025,
        [
            (1, 10),
            (2, 7),
            (3, 7),
            (4, 4),
            (5, 2),
            (6, 6),
            (7, 3),
            (8, 1),
            (9, 5),
            (11, 20),
            (12, 16),
        ],
        BLS_2025,
    ),
    *[
        (date(2026, m, d), BLS_CPS)
        for m, d in [
            (1, 9),
            (2, 11),
            (3, 6),
            (4, 3),
            (5, 8),
            (6, 5),
            (7, 2),
            (8, 7),
            (9, 4),
            (10, 2),
            (11, 6),
            (12, 4),
        ]
    ],
    *[
        (date(2027, m, d), BLS_EMP)
        for m, d in [
            (1, 8),
            (2, 5),
            (3, 5),
            (4, 2),
            (5, 7),
            (6, 4),
            (7, 2),
            (8, 6),
            (9, 3),
            (10, 8),
            (11, 5),
            (12, 3),
        ]
    ],
]
FOMC = [  # statement on the last meeting day, 14:00 ET
    *[
        date(y, m, d)
        for y, m, d in [
            (2023, 2, 1),
            (2023, 3, 22),
            (2023, 5, 3),
            (2023, 6, 14),
            (2023, 7, 26),
            (2023, 9, 20),
            (2023, 11, 1),
            (2023, 12, 13),
            (2024, 1, 31),
            (2024, 3, 20),
            (2024, 5, 1),
            (2024, 6, 12),
            (2024, 7, 31),
            (2024, 9, 18),
            (2024, 11, 7),
            (2024, 12, 18),
            (2025, 1, 29),
            (2025, 3, 19),
            (2025, 5, 7),
            (2025, 6, 18),
            (2025, 7, 30),
            (2025, 9, 17),
            (2025, 10, 29),
            (2025, 12, 10),
        ]
    ],
    *[
        date(2026, m, d)
        for m, d in [(1, 28), (3, 18), (4, 29), (6, 17), (7, 29), (9, 16), (10, 28), (12, 9)]
    ],
    *[
        date(2027, m, d)
        for m, d in [(1, 27), (3, 17), (4, 28), (6, 9), (7, 28), (9, 15), (10, 27), (11, 17)]
    ],
]


def _utc(day: date, at: time) -> datetime:
    return datetime.combine(day, at, tzinfo=ET).astimezone(UTC)


def entries() -> list[dict[str, object]]:
    rows = [(_utc(d, time(8, 30)), CPI_KIND, s, d) for d, s in CPI]
    rows += [(_utc(d, time(8, 30)), NFP_KIND, s, d) for d, s in NFP]
    rows += [(_utc(d, time(14)), "FOMC statement", FED, d) for d in FOMC]
    return [
        {
            "known_at": RESCHEDULED.get((detail, day), t - timedelta(days=30))
            .isoformat()
            .replace("+00:00", "Z"),
            "starts_at": t.isoformat().replace("+00:00", "Z"),
            "detail": detail,
            "source": source,
        }
        for t, detail, source, day in sorted(rows)
    ]


def main() -> None:
    doc = {
        "source": "macro-calendar",
        "category": "macro",
        "reviewed_at": "2026-12-14T00:00:00Z",
        "covers_from": "2023-01-01T00:00:00Z",
        "covers_until": "2027-12-31T23:59:59Z",
        "observations": entries(),
    }
    header = (
        "# Generated by scripts/build_macro_calendar.py from official BLS and Federal Reserve\n"
        "# schedules (read 2026-12-11, 2023-2025 re-checked 2026-12-14). Edit the script, not\n"
        "# this file.\n"
    )
    OUT.write_text(header + yaml.safe_dump(doc, sort_keys=False))


if __name__ == "__main__":
    main()
