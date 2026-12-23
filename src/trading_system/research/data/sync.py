"""Archive sync into the research store, with an append-only manifest and re-verification.

``sync_symbols`` lists and downloads (checksum included) in a few threads, because a sync is
almost all waiting on requests. Everything else, parsing, the disk budget check, the Parquet
writes and the manifest, stays on the calling thread, one file at a time and in the same order
as a sync with one worker."""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
import structlog

from trading_system.research.data.archive import (
    ArchiveFile,
    ChecksumError,
    archive_files,
    download_verified,
    parse_klines,
)
from trading_system.research.data.fetch import Fetch, FetchError, NotFound
from trading_system.research.data.store import ResearchStore

_log = structlog.get_logger("research.archive")

DOWNLOAD_WORKERS = 8
"""Requests in flight at once."""
AHEAD = 4
"""Files (and listings) started ahead of the oldest unfinished one, per worker, so that one
stalled request does not leave the other workers idle. At most ``DOWNLOAD_WORKERS * AHEAD``
files wait in memory (a 1h month is well under 0.1 MB, a 1m month a few MB): the research
container shares a small Docker machine."""
PROGRESS_SECONDS = 60.0


@dataclass(frozen=True)
class ManifestEntry:
    url: str
    symbol: str
    interval: str
    kind: str
    period: str
    status: Literal["ingested", "refused"]
    zip_sha256: str | None
    rows: int
    first_open: datetime | None
    last_open: datetime | None
    detail: str
    recorded_at: datetime

    def to_json(self) -> str:
        raw = asdict(self)
        for key in ("first_open", "last_open", "recorded_at"):
            raw[key] = raw[key].isoformat() if raw[key] is not None else None
        return json.dumps(raw, sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> ManifestEntry:
        raw = json.loads(line)
        for key in ("first_open", "last_open", "recorded_at"):
            raw[key] = datetime.fromisoformat(raw[key]) if raw[key] is not None else None
        return cls(**raw)


class Manifest:
    """``manifest.jsonl`` under the store root: one line per file seen, never rewritten.

    The file is parsed once, on first use, into an in-memory index; ``append`` updates both."""

    def __init__(self, root: Path) -> None:
        self.path = Path(root) / "manifest.jsonl"
        self._entries: list[ManifestEntry] | None = None
        self._ingested: dict[str, ManifestEntry] = {}

    def _load(self) -> list[ManifestEntry]:
        if self._entries is None:
            loaded: list[ManifestEntry] = []
            if self.path.is_file():
                lines = self.path.read_text(encoding="utf-8").splitlines()
                loaded = [ManifestEntry.from_json(line) for line in lines if line.strip()]
            self._entries = loaded
            self._ingested = {e.url: e for e in loaded if e.status == "ingested"}
        return self._entries

    def append(self, entry: ManifestEntry) -> None:
        entries = self._load()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(entry.to_json() + "\n")
        entries.append(entry)
        if entry.status == "ingested":
            self._ingested[entry.url] = entry

    def entries(self) -> list[ManifestEntry]:
        return list(self._load())

    def odd_candles(self, symbol: str, interval: str) -> list[dict[str, str]]:
        """The notes on odd candles (``parse_klines``) of the symbol's ingested files, by
        period; a daily file's note is dropped once the month's monthly file is ingested."""
        self._load()
        entries = [
            e for e in self._ingested.values() if (e.symbol, e.interval) == (symbol, interval)
        ]
        months = {e.period for e in entries if e.kind == "monthly"}
        return [
            {"period": e.period, "detail": e.detail}
            for e in sorted(entries, key=lambda e: e.period)
            if e.detail and (e.kind == "monthly" or e.period[:7] not in months)
        ]

    def ingested(self, url: str) -> ManifestEntry | None:
        self._load()
        return self._ingested.get(url)


@dataclass
class SyncResult:
    downloaded: int = 0
    skipped: int = 0
    refused: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    """Symbols given up for this run (listing or download failed), with the reason."""


@dataclass
class VerifyResult:
    url: str
    match: bool
    detail: str


def _entry(
    f: ArchiveFile,
    status: Literal["ingested", "refused"],
    sha: str | None,
    df: pd.DataFrame | None,
    detail: str,
    now: datetime,
) -> ManifestEntry:
    first: datetime | None = None
    last: datetime | None = None
    if df is not None and len(df) > 0:
        first = pd.Timestamp(df["open_time"].min()).to_pydatetime()
        last = pd.Timestamp(df["open_time"].max()).to_pydatetime()
    return ManifestEntry(
        url=f.url,
        symbol=f.symbol,
        interval=f.interval,
        kind=f.kind,
        period=f.period,
        status=status,
        zip_sha256=sha,
        rows=len(df) if df is not None else 0,
        first_open=first,
        last_open=last,
        detail=detail,
        recorded_at=now,
    )


class ProgressLog:
    """Log lines for a sync that can run for hours: one at the start, one at most every
    ``every`` seconds while files or symbols are finished, one at the end (``finish``)."""

    def __init__(
        self,
        interval: str,
        symbols: int,
        *,
        every: float = PROGRESS_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        emit: Callable[..., object] | None = None,
    ) -> None:
        self._interval = interval
        self._symbols = symbols
        self._every = every
        self._clock = clock
        self._emit = emit if emit is not None else _log.info
        self._started = self._last = clock()
        self._done = 0
        self._emit("archive_sync_started", interval=interval, symbols=symbols)

    def __call__(self, symbols_done: int, result: SyncResult) -> None:
        self._done = symbols_done
        if self._clock() - self._last >= self._every:
            self._line("archive_sync_progress", result)

    def finish(self, result: SyncResult) -> None:
        self._line("archive_sync_finished", result)

    def _line(self, event: str, result: SyncResult) -> None:
        self._last = self._clock()
        minutes = (self._last - self._started) / 60
        self._emit(
            event,
            interval=self._interval,
            symbols_done=self._done,
            symbols=self._symbols,
            downloaded=result.downloaded,
            already_stored=result.skipped,
            refused=len(result.refused),
            errors=len(result.errors),
            files_per_minute=round(result.downloaded / minutes, 1) if minutes > 0 else 0.0,
        )


def _ahead[K, T, R](
    pool: ThreadPoolExecutor,
    fn: Callable[[T], R],
    items: Iterable[tuple[K, T | None]],
    window: int,
) -> Iterator[tuple[K, T, Future[R]] | tuple[K, None, None]]:
    """``(key, arg, future of fn(arg))`` in the order of ``items``, with at most ``window``
    calls started and not yet handed over; an item without an argument passes through in its
    place. ``items`` is read lazily, on the consumer's thread."""
    pending: deque[tuple[K, T, Future[R]] | tuple[K, None, None]] = deque()
    started = 0
    for key, arg in items:
        if arg is None:
            pending.append((key, None, None))
        else:
            pending.append((key, arg, pool.submit(fn, arg)))
            started += 1
        while pending and ((got := pending[0][2]) is None or got.done() or started >= window):
            started -= got is not None
            yield pending.popleft()
    yield from pending


def _wanted(files: Sequence[ArchiveFile], since: str, now: datetime) -> list[ArchiveFile]:
    """Monthly zips for finished months; daily zips of complete UTC days for months whose
    monthly zip is not listed yet. Monthly first, each by period (as ``archive_files``)."""
    files = [f for f in files if f.period[:7] >= since]
    listed_months = {f.period for f in files if f.kind == "monthly"}
    today = now.astimezone(UTC).date().isoformat()
    return [
        f
        for f in files
        if f.kind == "monthly" or (f.period[:7] not in listed_months and f.period < today)
    ]


def sync_symbols(
    fetch: Fetch,
    store: ResearchStore,
    manifest: Manifest,
    symbols: Sequence[str],
    interval: str,
    since: str,
    now: datetime,
    room: Callable[[int], None],
    wrote: Callable[[int], None] | None = None,
    *,
    workers: int = DOWNLOAD_WORKERS,
    result: SyncResult | None = None,
    progress: Callable[[int, SyncResult], None] | None = None,
) -> SyncResult:
    """Sync every wanted file of ``symbols`` that is not ingested yet (``_wanted``; a later
    monthly zip replaces the merged daily month). ``fetch`` is called from ``workers`` threads.

    A refused file (checksum or parse) is recorded and the symbol goes on; a failed listing or
    download, or rows outside their month, gives the symbol up for this run
    (``result.errors``) and the others go on. ``room`` raising (budget) propagates before
    anything is written; pass ``result`` to keep the counts up to that point. ``wrote`` is told
    the net bytes each write added (new file size minus the size of the file it replaced).
    ``progress`` gets the number of finished symbols, after every stored file and symbol."""
    result = result if result is not None else SyncResult()
    window = workers * AHEAD
    done = 0

    def report() -> None:
        if progress is not None:
            progress(done, result)

    def pending(pool: ThreadPoolExecutor) -> Iterator[tuple[str, ArchiveFile | None]]:
        """Files to download, symbol by symbol; ``(symbol, None)`` marks a symbol's end."""
        named = ((s, s) for s in symbols)
        for symbol, _, listing in _ahead(
            pool, lambda s: _wanted(archive_files(fetch, s, interval), since, now), named, window
        ):
            assert listing is not None  # noqa: S101 - every symbol has a listing
            try:
                files = listing.result()
            except (FetchError, ValueError) as exc:
                result.errors[symbol] = str(exc)
                files = []
            for f in files:
                if symbol in result.errors:
                    break
                if manifest.ingested(f.url) is not None:
                    result.skipped += 1
                else:
                    yield symbol, f
            yield symbol, None

    def store_file(f: ArchiveFile, got: Future[tuple[bytes, str]]) -> None:
        try:
            data, sha = got.result()
            df, note = parse_klines(data, f.interval)
        except (ChecksumError, NotFound, ValueError) as exc:
            manifest.append(_entry(f, "refused", None, None, str(exc), now))
            result.refused.append(f.url)
            return
        room(len(data) * 2)
        month, rows = f.period[:7], df
        if f.kind == "daily":
            existing = store.read_month(interval, f.symbol, month)
            if existing is not None:
                rows = pd.concat([existing, df], ignore_index=True)
                rows = rows.drop_duplicates(subset="open_time", keep="last")
        path = store.kline_path(interval, f.symbol, month)
        before = path.stat().st_size if path.is_file() else 0
        store.write_klines(interval, f.symbol, month, rows)
        if wrote is not None:
            wrote(path.stat().st_size - before)
        manifest.append(_entry(f, "ingested", sha, df, note, now))
        result.downloaded += 1

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="archive")
    try:
        for symbol, f, got in _ahead(
            pool, lambda f: download_verified(fetch, f), pending(pool), window
        ):
            if f is None or got is None:
                done += 1
            elif symbol in result.errors:
                continue  # started before the symbol failed: not stored, fetched next run
            else:
                try:
                    store_file(f, got)
                except (FetchError, ValueError) as exc:
                    result.errors[symbol] = str(exc)
                    continue
            report()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return result


def verify_period(
    fetch: Fetch,
    store: ResearchStore,
    manifest: Manifest,
    symbol: str,
    interval: str,
    period: str,
) -> VerifyResult:
    """Re-download one file and compare its archive sha256 with the one recorded at ingestion.

    This checks the archive against the manifest, not the stored Parquet. A failed download is a
    mismatch (``match`` False), never an exception."""
    kind: Literal["monthly", "daily"] = "monthly" if len(period) == 7 else "daily"
    f = ArchiveFile(symbol, interval, kind, period)
    recorded = manifest.ingested(f.url)
    if recorded is None or recorded.zip_sha256 is None:
        return VerifyResult(f.url, False, "not ingested; nothing to verify against")
    try:
        _, sha = download_verified(fetch, f)
    except (ChecksumError, FetchError) as exc:  # NotFound is a FetchError
        return VerifyResult(f.url, False, f"re-download refused: {exc}")
    if sha != recorded.zip_sha256:
        return VerifyResult(
            f.url, False, f"archive changed: ingested sha256 {recorded.zip_sha256}, now {sha}"
        )
    return VerifyResult(f.url, True, f"sha256 {sha} unchanged")
