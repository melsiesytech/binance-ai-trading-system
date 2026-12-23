from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from research.helpers import ArchiveWorld, kline_zip
from trading_system.ops.disk import BudgetExceeded
from trading_system.research.data.fetch import Fetch, FetchError
from trading_system.research.data.quality import data_report
from trading_system.research.data.store import ResearchStore
from trading_system.research.data.sync import (
    Manifest,
    ProgressLog,
    SyncResult,
    sync_symbols,
    verify_period,
)

NOW = datetime(2024, 3, 15, 12, tzinfo=UTC)


def _noroom(_: int) -> None:
    return None


def sync_symbol(
    fetch: Fetch,
    store: ResearchStore,
    manifest: Manifest,
    symbol: str,
    interval: str,
    since: str,
    now: datetime,
    room: Callable[[int], None],
    wrote: Callable[[int], None] | None = None,
) -> SyncResult:
    return sync_symbols(fetch, store, manifest, [symbol], interval, since, now, room, wrote)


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


# --- parallel downloads --------------------------------------------------------------------


class SlowWorld(ArchiveWorld):
    """Counts the requests in flight; ``meet`` makes that many zip downloads wait for each
    other, so a sync that fetches one file at a time never gets past the first."""

    def __init__(self, meet: int = 0, delay: float = 0.0) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._active = 0
        self.most = 0
        self._delay = delay
        self._barrier = threading.Barrier(meet, timeout=5) if meet else None

    def __call__(self, url: str) -> bytes:
        with self._lock:
            self._active += 1
            self.most = max(self.most, self._active)
        try:
            if self._barrier is not None and url.endswith(".zip"):
                self._barrier.wait()
            time.sleep(self._delay * (hash(url) % 4))
            return super().__call__(url)
        finally:
            with self._lock:
                self._active -= 1


def _run(
    w: ArchiveWorld,
    root: Path,
    symbols: list[str],
    room: Callable[[int], None] = _noroom,
    workers: int = 4,
    result: SyncResult | None = None,
) -> tuple[ResearchStore, Manifest, SyncResult]:
    store, manifest = ResearchStore(root), Manifest(root)
    res = sync_symbols(
        w, store, manifest, symbols, "1h", "2024-01", NOW, room, workers=workers, result=result
    )
    return store, manifest, res


def test_files_of_one_symbol_download_at_the_same_time(tmp_path: Path) -> None:
    w = SlowWorld(meet=2)
    _month(w, "2024-01")
    _month(w, "2024-02")
    _, _, res = _run(w, tmp_path, ["BTCUSDT"])
    assert res.downloaded == 2 and res.errors == {}


def test_files_of_different_symbols_download_at_the_same_time(tmp_path: Path) -> None:
    w = SlowWorld(meet=3)
    symbols = ["AAAUSDT", "BBBUSDT", "CCCUSDT"]
    for s in symbols:
        _month(w, "2024-01", symbol=s)
    store, _, res = _run(w, tmp_path, symbols)
    assert res.downloaded == 3 and store.symbols("1h") == symbols


@pytest.mark.parametrize("stalled", ["listing", "zip"])
def test_a_stalled_request_does_not_hold_up_the_other_workers(tmp_path: Path, stalled: str) -> None:
    """The first symbol's listing or zip answers only after ten later symbols were fetched."""
    symbols = [f"S{i:02d}USDT" for i in range(12)]
    later = threading.Semaphore(0)

    class Stall(ArchiveWorld):
        def __call__(self, url: str) -> bytes:
            listing = "prefix=" in url
            if "S00USDT" in url and (listing if stalled == "listing" else url.endswith(".zip")):
                if "daily" not in url:
                    for _ in range(10):
                        assert later.acquire(timeout=5), "the other workers waited"
            elif (listing and "monthly" in url) if stalled == "listing" else url.endswith(".zip"):
                later.release()
            return super().__call__(url)

    w = Stall()
    for s in symbols:
        _month(w, "2024-01", symbol=s)
    _, manifest, res = _run(w, tmp_path, symbols, workers=3)
    assert (res.downloaded, res.errors) == (12, {})
    assert [e.symbol for e in manifest.entries()] == symbols


def test_never_more_requests_at_once_than_workers(tmp_path: Path) -> None:
    w = SlowWorld(delay=0.002)
    symbols = [f"S{i}USDT" for i in range(8)]
    for s in symbols:
        _month(w, "2024-01", symbol=s)
        _month(w, "2024-02", symbol=s)
    _, _, res = _run(w, tmp_path, symbols, workers=3)
    assert res.downloaded == 16 and w.most == 3


def test_manifest_order_does_not_depend_on_which_download_finishes_first(tmp_path: Path) -> None:
    w = SlowWorld(delay=0.003)
    symbols = ["AAAUSDT", "BBBUSDT"]
    for s in symbols:
        _month(w, "2024-01", symbol=s)
        _month(w, "2024-02", symbol=s)
        for d in (1, 2, 3):
            p = f"2024-03-{d:02d}"
            start = datetime(2024, 3, d, tzinfo=UTC)
            w.add(s, "1h", "daily", p, kline_zip(s, "1h", p, 24, start=start))
    one, m1, _ = _run(w, tmp_path / "one", symbols, workers=1)
    many, m8, _ = _run(w, tmp_path / "many", symbols, workers=8)
    assert m1.path.read_bytes() == m8.path.read_bytes() and len(m1.entries()) == 10
    for s in symbols:
        a, b = one.read_month("1h", s, "2024-03"), many.read_month("1h", s, "2024-03")
        assert a is not None and b is not None and a.equals(b) and len(a) == 72


def test_failed_download_stops_that_symbol_only_and_is_retried_next_time(tmp_path: Path) -> None:
    w = ArchiveWorld()
    bad = _month(w, "2024-01", symbol="AAAUSDT")
    _month(w, "2024-02", symbol="AAAUSDT")
    _month(w, "2024-01", symbol="BBBUSDT")

    class Down(ArchiveWorld):
        def __call__(self, url: str) -> bytes:
            if url == bad:
                raise FetchError("503")
            return w(url)

    store, manifest, res = _run(Down(), tmp_path, ["AAAUSDT", "BBBUSDT"])
    assert list(res.errors) == ["AAAUSDT"] and "503" in res.errors["AAAUSDT"]
    assert res.downloaded == 1 and res.refused == []
    assert [e.symbol for e in manifest.entries()] == ["BBBUSDT"]
    _, _, again = _run(w, tmp_path, ["AAAUSDT", "BBBUSDT"])
    assert (again.downloaded, again.skipped, again.errors) == (2, 1, {})
    assert store.months("1h", "AAAUSDT") == ["2024-01", "2024-02"]


def test_budget_stop_keeps_what_was_stored_and_writes_nothing_more(tmp_path: Path) -> None:
    w = ArchiveWorld()
    symbols = ["AAAUSDT", "BBBUSDT", "CCCUSDT"]
    for s in symbols:
        _month(w, "2024-01", symbol=s)
    asked: list[int] = []

    def one_only(n: int) -> None:
        asked.append(n)
        if len(asked) > 1:
            raise BudgetExceeded("full")

    res = SyncResult()
    with pytest.raises(BudgetExceeded):
        _run(w, tmp_path, symbols, room=one_only, result=res)
    assert res.downloaded == 1 and len(asked) == 2
    assert ResearchStore(tmp_path).symbols("1h") == ["AAAUSDT"]
    assert [e.symbol for e in Manifest(tmp_path).entries()] == ["AAAUSDT"]


# --- progress ------------------------------------------------------------------------------


def test_progress_is_logged_at_the_start_then_once_per_interval_then_at_the_end() -> None:
    clock = {"t": 0.0}
    lines: list[tuple[str, dict[str, object]]] = []
    log = ProgressLog(
        "1h", 10, every=60, clock=lambda: clock["t"], emit=lambda e, **kw: lines.append((e, kw))
    )
    assert [e for e, _ in lines] == ["archive_sync_started"]
    res = SyncResult(downloaded=5)
    clock["t"] = 59
    log(1, res)
    assert len(lines) == 1
    clock["t"] = 60
    res.downloaded = 100
    log(2, res)
    log(2, res)
    assert [e for e, _ in lines[1:]] == ["archive_sync_progress"]
    assert lines[1][1] == {
        "interval": "1h",
        "symbols_done": 2,
        "symbols": 10,
        "downloaded": 100,
        "already_stored": 0,
        "refused": 0,
        "errors": 0,
        "files_per_minute": 100.0,
    }
    clock["t"] = 90
    log.finish(res)
    assert lines[-1][0] == "archive_sync_finished" and lines[-1][1]["symbols_done"] == 2


def test_sync_reports_progress_for_files_and_finished_symbols(tmp_path: Path) -> None:
    w = ArchiveWorld()
    _month(w, "2024-01", symbol="AAAUSDT")
    _month(w, "2024-01", symbol="BBBUSDT")
    seen: list[tuple[int, int]] = []
    sync_symbols(
        w,
        ResearchStore(tmp_path),
        Manifest(tmp_path),
        ["AAAUSDT", "BBBUSDT"],
        "1h",
        "2024-01",
        NOW,
        _noroom,
        progress=lambda done, r: seen.append((done, r.downloaded)),
    )
    assert seen == [(0, 1), (1, 1), (1, 2), (2, 2)]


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
