from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from research.helpers import ArchiveWorld, kline_zip
from trading_system.ops.disk import BudgetExceeded
from trading_system.research.data.quality import data_report
from trading_system.research.data.store import ResearchStore
from trading_system.research.data.sync import Manifest, sync_symbol, verify_period

NOW = datetime(2024, 3, 15, 12, tzinfo=UTC)


def _noroom(_: int) -> None:
    return None


def _sync(w: ArchiveWorld, tmp_path: Path, symbol: str = "BTCUSDT", room=_noroom):  # type: ignore[no-untyped-def]
    store, manifest = ResearchStore(tmp_path), Manifest(tmp_path)
    return store, manifest, sync_symbol(w, store, manifest, symbol, "1h", "2024-01", NOW, room)


def _month(w: ArchiveWorld, month: str, rows: int = 24, symbol: str = "BTCUSDT") -> str:
    start = datetime.fromisoformat(month + "-01").replace(tzinfo=UTC)
    return w.add(symbol, "1h", "monthly", month, kline_zip(symbol, "1h", month, rows, start=start))


def test_sync_downloads_listed_months_and_records_manifest(tmp_path: Path) -> None:
    w = ArchiveWorld()
    url = _month(w, "2024-01")
    _month(w, "2024-02")
    store, manifest, res = _sync(w, tmp_path)
    assert (res.downloaded, res.skipped, res.refused) == (2, 0, [])
    assert store.months("1h", "BTCUSDT") == ["2024-01", "2024-02"]
    e = manifest.ingested(url)
    assert e is not None and e.rows == 24 and e.status == "ingested" and e.zip_sha256
    assert e.first_open == datetime(2024, 1, 1, tzinfo=UTC)


def test_sync_is_idempotent(tmp_path: Path) -> None:
    w = ArchiveWorld()
    _month(w, "2024-01")
    store, manifest, _ = _sync(w, tmp_path)
    w.calls.clear()
    res = sync_symbol(w, store, manifest, "BTCUSDT", "1h", "2024-01", NOW, _noroom)
    assert (res.downloaded, res.skipped) == (0, 1)
    assert w.downloads() == [] and all("amazonaws" in c for c in w.calls)


def test_checksum_mismatch_month_not_written_and_reported(tmp_path: Path) -> None:
    w = ArchiveWorld()
    data = kline_zip("BTCUSDT", "1h", "2024-01", 24, start=datetime(2024, 1, 1, tzinfo=UTC))
    url = w.add("BTCUSDT", "1h", "monthly", "2024-01", data, checksum=b"0" * 64 + b"  x.zip\n")
    store, manifest, res = _sync(w, tmp_path)
    assert res.refused == [url] and res.downloaded == 0
    assert store.months("1h", "BTCUSDT") == []
    assert [e.status for e in manifest.entries()] == ["refused"]
    assert manifest.ingested(url) is None


def test_current_month_from_daily_files_then_replaced_by_monthly(tmp_path: Path) -> None:
    w = ArchiveWorld()
    for d in (1, 2):
        p = f"2024-03-{d:02d}"
        w.add(
            "BTCUSDT",
            "1h",
            "daily",
            p,
            kline_zip("BTCUSDT", "1h", p, 24, start=datetime(2024, 3, d, tzinfo=UTC)),
        )
    store, manifest, res = _sync(w, tmp_path)
    assert res.downloaded == 2
    assert len(store.read_month("1h", "BTCUSDT", "2024-03")) == 48  # type: ignore[arg-type]
    w.add(
        "BTCUSDT",
        "1h",
        "monthly",
        "2024-03",
        kline_zip("BTCUSDT", "1h", "2024-03", 72, start=datetime(2024, 3, 1, tzinfo=UTC)),
    )
    sync_symbol(w, store, manifest, "BTCUSDT", "1h", "2024-01", NOW, _noroom)
    assert len(store.read_month("1h", "BTCUSDT", "2024-03")) == 72  # type: ignore[arg-type]


def test_today_not_ingested(tmp_path: Path) -> None:
    w = ArchiveWorld()
    w.add(
        "BTCUSDT",
        "1h",
        "daily",
        "2024-03-14",
        kline_zip("BTCUSDT", "1h", "2024-03-14", 24, start=datetime(2024, 3, 14, tzinfo=UTC)),
    )
    today = w.add(
        "BTCUSDT",
        "1h",
        "daily",
        "2024-03-15",
        kline_zip("BTCUSDT", "1h", "2024-03-15", 12, start=datetime(2024, 3, 15, tzinfo=UTC)),
    )
    store, manifest, res = _sync(w, tmp_path)
    assert res.downloaded == 1
    assert today not in w.calls and manifest.ingested(today) is None
    assert len(store.read_month("1h", "BTCUSDT", "2024-03")) == 24  # type: ignore[arg-type]


def test_delisted_symbol_synced(tmp_path: Path) -> None:
    w = ArchiveWorld()
    _month(w, "2022-11", rows=48, symbol="SRMUSDT")
    store, manifest = ResearchStore(tmp_path), Manifest(tmp_path)
    sync_symbol(w, store, manifest, "SRMUSDT", "1h", "2022-01", NOW, _noroom)
    assert store.months("1h", "SRMUSDT") == ["2022-11"]
    rows = data_report(store, "1h", datetime(2024, 3, 15, tzinfo=UTC))
    assert rows[0]["symbol"] == "SRMUSDT" and rows[0]["delisted"] is True
    assert rows[0]["history"]["missing"] == 0


def test_verify_month_matches(tmp_path: Path) -> None:
    w = ArchiveWorld()
    _month(w, "2024-01")
    store, manifest, _ = _sync(w, tmp_path)
    r = verify_period(w, store, manifest, "BTCUSDT", "1h", "2024-01")
    assert r.match
    assert not verify_period(w, store, manifest, "BTCUSDT", "1h", "2024-02").match


def test_verify_detects_changed_archive(tmp_path: Path) -> None:
    w = ArchiveWorld()
    url = _month(w, "2024-01")
    store, manifest, _ = _sync(w, tmp_path)
    old = manifest.ingested(url).zip_sha256  # type: ignore[union-attr]
    w.add(
        "BTCUSDT",
        "1h",
        "monthly",
        "2024-01",
        kline_zip("BTCUSDT", "1h", "2024-01", 30, start=datetime(2024, 1, 1, tzinfo=UTC)),
    )
    r = verify_period(w, store, manifest, "BTCUSDT", "1h", "2024-01")
    new = r.detail.rsplit(" ", 1)[-1]
    assert not r.match and old in r.detail and len(new) == 64 and new != old


def test_budget_refusal_stops_sync(tmp_path: Path) -> None:
    w = ArchiveWorld()
    _month(w, "2024-01")

    def full(_: int) -> None:
        raise BudgetExceeded("full")

    store, manifest = ResearchStore(tmp_path), Manifest(tmp_path)
    with pytest.raises(BudgetExceeded):
        sync_symbol(w, store, manifest, "BTCUSDT", "1h", "2024-01", NOW, full)
    assert store.months("1h", "BTCUSDT") == [] and manifest.entries() == []
    assert not list(tmp_path.rglob("*.parquet"))


def _entry(i: int, status: str = "ingested"):  # type: ignore[no-untyped-def]
    from trading_system.research.data.sync import ManifestEntry

    return ManifestEntry(
        url=f"u{i}",
        symbol="BTCUSDT",
        interval="1h",
        kind="monthly",
        period="2024-01",
        status=status,  # type: ignore[arg-type]
        zip_sha256="a" * 64,
        rows=1,
        first_open=None,
        last_open=None,
        detail="",
        recorded_at=NOW,
    )


def test_manifest_lookups_use_an_index_and_are_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trading_system.research.data.sync import ManifestEntry

    first = Manifest(tmp_path)
    for i in range(500):
        first.append(_entry(i))
    second = Manifest(tmp_path)  # a fresh instance sees what the first appended
    assert second.ingested("u499") is not None and second.ingested("nope") is None
    parsed = 0
    real = ManifestEntry.from_json.__func__  # type: ignore[attr-defined]

    def counting(cls, line):  # type: ignore[no-untyped-def]
        nonlocal parsed
        parsed += 1
        return real(cls, line)

    monkeypatch.setattr(ManifestEntry, "from_json", classmethod(counting))
    for i in range(500):
        assert second.ingested(f"u{i}") is not None
    second.append(_entry(900))
    assert second.ingested("u900") is not None
    assert parsed == 0  # no re-parse of the file per lookup
    assert Manifest(tmp_path).ingested("u900") is not None  # and it was written to disk


def test_daily_file_ingested_twice_does_not_duplicate_rows(tmp_path: Path) -> None:
    w = ArchiveWorld()
    p = "2024-03-01"
    w.add(
        "BTCUSDT",
        "1h",
        "daily",
        p,
        kline_zip("BTCUSDT", "1h", p, 24, start=datetime(2024, 3, 1, tzinfo=UTC)),
    )
    store, _, _ = _sync(w, tmp_path)
    # a second run with a fresh manifest (bypass): the same file is merged again
    sync_symbol(w, store, Manifest(tmp_path / "other"), "BTCUSDT", "1h", "2024-01", NOW, _noroom)
    df = store.read_month("1h", "BTCUSDT", "2024-03")
    assert df is not None and len(df) == 24 and df["open_time"].is_unique


def test_verify_fetch_error_is_a_mismatch_not_a_traceback(tmp_path: Path) -> None:
    from trading_system.research.data.fetch import FetchError

    w = ArchiveWorld()
    _month(w, "2024-01")
    store, manifest, _ = _sync(w, tmp_path)

    def boom(url: str) -> bytes:
        raise FetchError("503")

    res = verify_period(boom, store, manifest, "BTCUSDT", "1h", "2024-01")
    assert res.match is False and "503" in res.detail


def test_sync_reports_bytes_written_net_of_replaced_files(tmp_path: Path) -> None:
    w = ArchiveWorld()
    _month(w, "2024-01")
    store, manifest = ResearchStore(tmp_path), Manifest(tmp_path)
    written: list[int] = []
    sync_symbol(w, store, manifest, "BTCUSDT", "1h", "2024-01", NOW, _noroom, written.append)
    path = store.kline_path("1h", "BTCUSDT", "2024-01")
    assert written == [path.stat().st_size]
    for d in (1, 2):  # daily files merged into March: each rewrite adds only its growth
        p = f"2024-03-{d:02d}"
        start = datetime(2024, 3, d, tzinfo=UTC)
        w.add("BTCUSDT", "1h", "daily", p, kline_zip("BTCUSDT", "1h", p, 24, start=start))
    sync_symbol(w, store, manifest, "BTCUSDT", "1h", "2024-01", NOW, _noroom, written.append)
    march = store.kline_path("1h", "BTCUSDT", "2024-03")
    assert sum(written[1:]) == march.stat().st_size and len(written) == 3


def test_month_with_an_outage_candle_is_stored_and_reported(tmp_path: Path) -> None:
    w = ArchiveWorld()
    start = datetime(2024, 1, 1, tzinfo=UTC)
    data = kline_zip("BTCUSDT", "1h", "2024-01", 48, start=start, odd_close={5: -1200, 9: 60})
    url = w.add("BTCUSDT", "1h", "monthly", "2024-01", data)
    store, manifest, res = _sync(w, tmp_path)
    assert (res.downloaded, res.refused) == (1, [])
    entry = manifest.ingested(url)
    note = "closed early, kept: 2024-01-01T05:00; closed late, left out: 2024-01-01T09:00"
    assert entry is not None and entry.rows == 47 and entry.detail == note
    [row] = data_report(store, "1h", datetime(2024, 1, 3, tzinfo=UTC))
    assert row["odd_candles"] == [{"period": "2024-01", "detail": note}]
    assert row["history"]["gaps"] == [["2024-01-01T09:00:00+00:00", "2024-01-01T10:00:00+00:00"]]


def test_report_names_a_months_odd_candles_once_after_the_monthly_file(tmp_path: Path) -> None:
    w = ArchiveWorld()
    start = datetime(2024, 3, 1, tzinfo=UTC)
    odd = {5: -1200}
    day = kline_zip("BTCUSDT", "1h", "2024-03-01", 24, start=start, odd_close=odd)
    w.add("BTCUSDT", "1h", "daily", "2024-03-01", day)
    store, manifest, _ = _sync(w, tmp_path)
    [row] = data_report(store, "1h", NOW)
    assert [o["period"] for o in row["odd_candles"]] == ["2024-03-01"]
    month = kline_zip("BTCUSDT", "1h", "2024-03", 48, start=start, odd_close=odd)
    w.add("BTCUSDT", "1h", "monthly", "2024-03", month)
    sync_symbol(w, store, manifest, "BTCUSDT", "1h", "2024-01", NOW, _noroom)
    [row] = data_report(store, "1h", NOW)
    assert [o["period"] for o in row["odd_candles"]] == ["2024-03"]
