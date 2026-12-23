from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from research.helpers import kline_zip
from trading_system.research.data.archive import KLINE_COLUMNS, parse_klines
from trading_system.research.data.store import DATASETS, ResearchStore

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _frame(symbol: str = "BTCUSDT", interval: str = "1h", rows: int = 24, start=T0):
    return parse_klines(kline_zip(symbol, interval, "2024-01", rows, start=start), interval)[0]


def _macro(path: Path) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "source": "macro-calendar",
                "category": "macro",
                "reviewed_at": "2024-01-01T00:00:00Z",
                "observations": [
                    {
                        "known_at": "2024-01-02T00:00:00Z",
                        "starts_at": "2024-01-10T13:30:00Z",
                        "detail": "US CPI release",
                        "source": "https://example.test/cpi",
                    }
                ],
            }
        )
    )
    return path


def test_write_and_read_round_trip(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    df = _frame()
    path = store.write_klines("1h", "BTCUSDT", "2024-01", df)
    assert path == store.kline_path("1h", "BTCUSDT", "2024-01")
    assert path == tmp_path / "klines/interval=1h/symbol=BTCUSDT/month=2024-01/data.parquet"
    back = store.read_month("1h", "BTCUSDT", "2024-01")
    assert back is not None
    assert list(back.columns) == list(KLINE_COLUMNS)
    pd.testing.assert_frame_equal(back, df, check_dtype=False)
    assert store.read_month("1h", "ETHUSDT", "2024-01") is None
    assert store.symbols("1h") == ["BTCUSDT"]
    assert store.months("1h", "BTCUSDT") == ["2024-01"]


def test_write_sorts_and_dedupes(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    df = _frame(rows=5)
    shuffled = pd.concat([df.iloc[::-1], df.iloc[:2]], ignore_index=True)
    store.write_klines("1h", "BTCUSDT", "2024-01", shuffled)
    back = store.read_month("1h", "BTCUSDT", "2024-01")
    assert back is not None
    assert len(back) == 5
    assert back["open_time"].is_monotonic_increasing


def test_write_rejects_rows_outside_month(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    df = _frame(rows=24, start=datetime(2024, 1, 31, 12, tzinfo=UTC))  # spills into February
    with pytest.raises(ValueError, match="month"):
        store.write_klines("1h", "BTCUSDT", "2024-01", df)
    assert not store.kline_path("1h", "BTCUSDT", "2024-01").exists()


def test_rewrite_is_idempotent(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    df = _frame()
    p1 = store.write_klines("1h", "BTCUSDT", "2024-01", df)
    first = p1.read_bytes()
    p2 = store.write_klines("1h", "BTCUSDT", "2024-01", df)
    assert p1 == p2
    assert p2.read_bytes() == first
    assert len(list(tmp_path.rglob("*.parquet"))) == 1


def test_temp_files_invisible_to_views(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    store.write_klines("1h", "BTCUSDT", "2024-01", _frame(rows=3))
    d = store.kline_path("1h", "BTCUSDT", "2024-01").parent
    (d / ".tmp-abc.parquet").write_bytes(b"not parquet at all")
    con = store.connect(T0 + timedelta(days=30))
    assert con.execute("SELECT count(*) FROM klines_1h").fetchone() == (3,)


def test_naive_as_of_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timezone"):
        ResearchStore(tmp_path).connect(datetime(2024, 1, 2))


def test_candle_closing_after_as_of_is_hidden(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    store.write_klines("1h", "BTCUSDT", "2024-01", _frame(rows=24))
    as_of = datetime(2024, 1, 1, 10, 30, tzinfo=UTC)
    df = store.klines("1h", ["BTCUSDT"], T0, T0 + timedelta(days=1), as_of)
    opens = list(df["open_time"])
    assert pd.Timestamp("2024-01-01T09:00:00Z") in opens
    assert pd.Timestamp("2024-01-01T10:00:00Z") not in opens
    assert len(df) == 10


def test_klines_symbol_filter_and_range(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    store.write_klines("1h", "BTCUSDT", "2024-01", _frame("BTCUSDT"))
    store.write_klines("1h", "ETHUSDT", "2024-01", _frame("ETHUSDT"))
    as_of = T0 + timedelta(days=5)
    eth = store.klines("1h", ["ETHUSDT"], T0, T0 + timedelta(hours=4), as_of)
    assert set(eth["symbol"]) == {"ETHUSDT"}
    assert len(eth) == 4
    both = store.klines("1h", None, T0, T0 + timedelta(hours=4), as_of)
    assert set(both["symbol"]) == {"BTCUSDT", "ETHUSDT"}


def test_missing_dataset_has_no_view(tmp_path: Path) -> None:
    con = ResearchStore(tmp_path).connect(T0)
    with pytest.raises(duckdb.CatalogException):
        con.execute("SELECT * FROM capture_book").fetchall()


def _ts(offset_h: float) -> datetime:
    return T0 + timedelta(hours=offset_h)


def _fixture_store(root: Path, macro: Path) -> ResearchStore:
    store = ResearchStore(root, macro_path=macro)
    store.write_klines("1h", "BTCUSDT", "2024-01", _frame("BTCUSDT", "1h", 48))
    store.write_klines("1m", "BTCUSDT", "2024-01", _frame("BTCUSDT", "1m", 600))
    for name, rel in (
        ("universe", "universe/as_of=2024-01-01/data.parquet"),
        ("capture_book", "capture/book/date=2024-01-01/data.parquet"),
        ("capture_depth", "capture/depth/date=2024-01-01/data.parquet"),
        ("capture_minutes", "capture/minutes/date=2024-01-01/data.parquet"),
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        times = pd.to_datetime([_ts(h) for h in range(0, 72, 3)], utc=True)
        pd.DataFrame({"symbol": "BTCUSDT", "known_at": times, "v": range(len(times))}).to_parquet(
            path
        )
        assert name in DATASETS
    return store


@settings(max_examples=50, deadline=None)
@given(hours=st.floats(min_value=-10, max_value=100, allow_nan=False))
def test_no_view_returns_rows_known_after_as_of(hours: float) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        store = _fixture_store(root / "store", _macro(root / "macro.yaml"))
        as_of = _ts(hours)
        con = store.connect(as_of)
        views = [
            r[0]
            for r in con.execute(
                "SELECT view_name FROM duckdb_views() WHERE NOT internal"
            ).fetchall()
        ]
        assert {
            "klines_1h",
            "klines_1m",
            "universe",
            "capture_book",
            "capture_depth",
            "capture_minutes",
            "macro_events",
        } <= set(views)
        for view in views:
            row = con.execute(f"SELECT epoch(max(known_at)) FROM {view}").fetchone()  # noqa: S608
            assert row is not None
            latest = row[0]
            assert latest is None or latest <= as_of.timestamp(), view


def test_macro_events_view(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path / "s", macro_path=_macro(tmp_path / "macro.yaml"))
    early = store.connect(datetime(2024, 1, 1, 12, tzinfo=UTC))
    assert early.execute("SELECT count(*) FROM macro_events").fetchone() == (0,)
    late = store.connect(datetime(2024, 1, 3, tzinfo=UTC))
    row = late.execute("SELECT detail, source FROM macro_events").fetchone()
    assert row == ("US CPI release", "https://example.test/cpi")


def test_macro_view_hides_unannounced_releases(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    store = ResearchStore(tmp_path / "s", macro_path=root / "config/fundamentals/macro.yaml")
    con = store.connect(datetime(2023, 1, 20, tzinfo=UTC))
    rows = con.execute(
        "SELECT epoch(starts_at) FROM macro_events "
        "WHERE detail = 'FOMC statement' ORDER BY starts_at"
    ).fetchall()
    starts = [datetime.fromtimestamp(r[0], UTC) for r in rows]
    assert datetime(2023, 2, 1, 19, 0, tzinfo=UTC) in starts
    assert datetime(2023, 3, 22, 18, 0, tzinfo=UTC) not in starts


# --- final review: lazy views, per-symbol files, store lock ----------------------------------


def test_connect_creates_only_requested_views(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path, macro_path=_macro(tmp_path / "macro.yaml"))
    store.write_klines("1h", "BTCUSDT", "2024-01", _frame())
    store.write_klines("1m", "BTCUSDT", "2024-01", _frame(interval="1m", rows=60))
    at = T0 + timedelta(days=5)

    def views(con: duckdb.DuckDBPyConnection) -> set[str]:
        rows = con.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall()
        tables = con.execute("SELECT table_name FROM duckdb_tables()").fetchall()
        names = {str(v) for (v,) in rows} | {str(t) for (t,) in tables}
        return names | ({"macro_events"} if _has(con, "macro_events") else set())

    assert views(store.connect(at, ["klines_1h"])) == {"klines_1h"}
    assert views(store.connect(at, ["klines_1m", "macro_events"])) == {"klines_1m", "macro_events"}
    assert views(store.connect(at)) == {"klines_1h", "klines_1m", "macro_events"}
    with pytest.raises(ValueError, match="unknown dataset"):
        store.connect(at, ["klines_5m"])


def _has(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    try:
        con.execute(f"SELECT 1 FROM {name} LIMIT 0")  # noqa: S608 - test constant
    except duckdb.CatalogException:
        return False
    return True


def test_klines_for_symbols_reads_only_their_files(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    store.write_klines("1h", "BTCUSDT", "2024-01", _frame())
    other = store.write_klines("1h", "ETHUSDT", "2024-01", _frame("ETHUSDT"))
    other.write_bytes(b"not parquet")  # any read of ETHUSDT's file would fail
    at = T0 + timedelta(days=5)
    df = store.klines("1h", ["BTCUSDT"], T0, at, at)
    assert len(df) == 24 and set(df["symbol"]) == {"BTCUSDT"}
    with pytest.raises(duckdb.Error):
        store.klines("1h", None, T0, at, at)


def test_store_lock_is_exclusive(tmp_path: Path) -> None:
    from trading_system.research.data.store import StoreBusy

    store = ResearchStore(tmp_path / "md")
    with store.lock():
        assert (tmp_path / "md" / ".lock").is_file()
        with pytest.raises(StoreBusy, match="busy"), ResearchStore(tmp_path / "md").lock():
            pass
    with store.lock():  # released on exit
        pass
    store.write_klines("1h", "BTCUSDT", "2024-01", _frame())
    con = store.connect(T0 + timedelta(days=5))
    assert con.execute("SELECT count(*) FROM klines_1h").fetchone() == (24,)  # .lock ignored
