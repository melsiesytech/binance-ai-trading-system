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
