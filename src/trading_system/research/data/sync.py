"""Archive sync into the research store, with an append-only manifest and re-verification."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd

from trading_system.research.data.archive import (
    ArchiveFile,
    ChecksumError,
    archive_files,
    download_verified,
    parse_klines,
)
from trading_system.research.data.fetch import Fetch, FetchError, NotFound
from trading_system.research.data.store import ResearchStore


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
    """Monthly zips for finished months; daily zips of complete UTC days for months whose
    monthly zip is not listed yet. A later monthly zip replaces the merged daily month.
    ``room`` raising (budget) propagates before anything is written; ``wrote`` is told the
    net bytes each write added (new file size minus the size of the file it replaced)."""
    result = SyncResult()

    def write(month: str, df: pd.DataFrame) -> None:
        path = store.kline_path(interval, symbol, month)
        before = path.stat().st_size if path.is_file() else 0
        store.write_klines(interval, symbol, month, df)
        if wrote is not None:
            wrote(path.stat().st_size - before)

    files = [f for f in archive_files(fetch, symbol, interval) if f.period[:7] >= since]
    monthly = [f for f in files if f.kind == "monthly"]
    listed_months = {f.period for f in monthly}
    today = now.astimezone(UTC).date().isoformat()
    daily = [
        f
        for f in files
        if f.kind == "daily" and f.period[:7] not in listed_months and f.period < today
    ]

    def fetch_one(f: ArchiveFile) -> tuple[str, pd.DataFrame, str] | None:
        if manifest.ingested(f.url) is not None:
            result.skipped += 1
            return None
        try:
            data, sha = download_verified(fetch, f)
            df, note = parse_klines(data, f.interval)
        except (ChecksumError, NotFound, ValueError) as exc:
            manifest.append(_entry(f, "refused", None, None, str(exc), now))
            result.refused.append(f.url)
            return None
        room(len(data) * 2)
        return sha, df, note

    for f in monthly:
        got = fetch_one(f)
        if got is None:
            continue
        sha, df, note = got
        write(f.period, df)
        manifest.append(_entry(f, "ingested", sha, df, note, now))
        result.downloaded += 1

    by_month: dict[str, list[ArchiveFile]] = defaultdict(list)
    for f in daily:
        by_month[f.period[:7]].append(f)
    for month, days in sorted(by_month.items()):
        for f in days:
            got = fetch_one(f)
            if got is None:
                continue
            sha, df, note = got
            existing = store.read_month(interval, symbol, month)
            merged = df if existing is None else pd.concat([existing, df], ignore_index=True)
            merged = merged.drop_duplicates(subset="open_time", keep="last")
            write(month, merged)
            manifest.append(_entry(f, "ingested", sha, df, note, now))
            result.downloaded += 1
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
