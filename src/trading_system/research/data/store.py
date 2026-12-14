"""Parquet + DuckDB research store. Every view is filtered by ``known_at <= as_of``.

Layout under ``root``: ``klines/interval=<iv>/symbol=<SYM>/month=<YYYY-MM>/data.parquet`` plus
the universe and capture datasets written by later tasks. Reads go through ``connect(as_of)``,
which exposes one view per dataset that has files; a dataset without files has no view, so a
query on it raises ``duckdb.CatalogException`` instead of silently returning zero rows.
Writes are atomic (dot-prefixed temp file, then ``os.replace``) and temp files are never read.

``connect(as_of, datasets)`` builds only the views asked for (all of them by default), and
``klines`` for given symbols lists only those symbols' files, so a read never walks the whole
store. ``lock()`` is an exclusive, non-blocking lock on ``<root>/.lock`` (dot-prefixed, so the
store ignores it) held by every writer that must not run twice at once: archive sync, live
universe selection and backfill.
"""

from __future__ import annotations

import fcntl
import os
import re
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd

from trading_system.intelligence.fundamentals.sources import load_sources
from trading_system.research.data.archive import KLINE_COLUMNS

DATASETS = {
    "klines_1h": "klines/interval=1h/**/*.parquet",
    "klines_1m": "klines/interval=1m/**/*.parquet",
    "universe": "universe/**/*.parquet",
    "capture_book": "capture/book/**/*.parquet",
    "capture_depth": "capture/depth/**/*.parquet",
    "capture_minutes": "capture/minutes/**/*.parquet",
}

MACRO_VIEW = "macro_events"
LOCK_NAME = ".lock"

_MONTH = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
_NAME = re.compile(r"^[A-Za-z0-9]+$")
_MACRO_COLUMNS = ("known_at", "starts_at", "detail", "source")


def _require_aware(as_of: datetime, name: str = "as_of") -> datetime:
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return as_of.astimezone(UTC)


def _month_bounds(month: str) -> tuple[datetime, datetime]:
    m = _MONTH.match(month)
    if not m:
        raise ValueError(f"month must look like YYYY-MM, got {month!r}")
    year, mon = int(m.group(1)), int(m.group(2))
    start = datetime(year, mon, 1, tzinfo=UTC)
    end = datetime(year + (mon == 12), mon % 12 + 1, 1, tzinfo=UTC)
    return start, end


def _check_name(kind: str, value: str) -> str:
    if not _NAME.match(value):
        raise ValueError(f"bad {kind}: {value!r}")
    return value


class StoreBusy(RuntimeError):
    """Another process holds the store lock (a sync, selection or backfill is running)."""


class ResearchStore:
    def __init__(self, root: Path, macro_path: Path | None = None) -> None:
        self.root = Path(root)
        self.macro_path = macro_path

    # ---- klines on disk -------------------------------------------------

    def kline_path(self, interval: str, symbol: str, month: str) -> Path:
        _month_bounds(month)
        return (
            self.root
            / "klines"
            / f"interval={_check_name('interval', interval)}"
            / f"symbol={_check_name('symbol', symbol)}"
            / f"month={month}"
            / "data.parquet"
        )

    def write_klines(self, interval: str, symbol: str, month: str, df: pd.DataFrame) -> Path:
        start, end = _month_bounds(month)
        path = self.kline_path(interval, symbol, month)
        out = (
            df[list(KLINE_COLUMNS)]
            .drop_duplicates(subset="open_time", keep="last")
            .sort_values("open_time")
            .reset_index(drop=True)
        )
        opens = pd.to_datetime(out["open_time"], utc=True)
        if ((opens < start) | (opens >= end)).any():
            raise ValueError(f"rows outside month {month} for {symbol} {interval}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".tmp-{os.getpid()}-{path.name}"
        try:
            out.to_parquet(tmp, index=False)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return path

    def read_month(self, interval: str, symbol: str, month: str) -> pd.DataFrame | None:
        path = self.kline_path(interval, symbol, month)
        if not path.exists():
            return None
        return pd.read_parquet(path)

    def symbols(self, interval: str) -> list[str]:
        base = self.root / "klines" / f"interval={_check_name('interval', interval)}"
        if not base.is_dir():
            return []
        return sorted(p.name.removeprefix("symbol=") for p in base.glob("symbol=*") if p.is_dir())

    def months(self, interval: str, symbol: str) -> list[str]:
        base = (
            self.root
            / "klines"
            / f"interval={_check_name('interval', interval)}"
            / f"symbol={_check_name('symbol', symbol)}"
        )
        if not base.is_dir():
            return []
        return sorted(
            p.name.removeprefix("month=")
            for p in base.glob("month=*")
            if (p / "data.parquet").is_file()
        )

    # ---- point-in-time reads -------------------------------------------

    def _files(self, pattern: str) -> list[str]:
        return sorted(
            str(p) for p in self.root.glob(pattern) if p.is_file() and not p.name.startswith(".")
        )

    def _macro_frame(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        if self.macro_path is not None:
            for source in load_sources([self.macro_path]):
                rows.extend(
                    {
                        "known_at": o.known_at,
                        "starts_at": o.starts_at,
                        "detail": o.detail,
                        "source": o.source,
                    }
                    for o in source.observations
                )
        df = pd.DataFrame(rows, columns=list(_MACRO_COLUMNS))
        for col in ("known_at", "starts_at"):
            df[col] = pd.to_datetime(df[col], utc=True).astype("datetime64[ns, UTC]")
        return df

    def connect(
        self, as_of: datetime, datasets: Collection[str] | None = None
    ) -> duckdb.DuckDBPyConnection:
        """Views filtered by ``known_at <= as_of`` for ``datasets`` (names from DATASETS or
        ``macro_events``; None = all). A dataset without files gets no view."""
        names = list(DATASETS) + [MACRO_VIEW] if datasets is None else list(datasets)
        unknown = sorted(set(names) - set(DATASETS) - {MACRO_VIEW})
        if unknown:
            raise ValueError(f"unknown dataset(s): {', '.join(unknown)}")
        files = {n: self._files(DATASETS[n]) for n in DATASETS if n in names}
        return self._open(as_of, files, MACRO_VIEW in names)

    def _open(
        self, as_of: datetime, files: dict[str, list[str]], macro: bool
    ) -> duckdb.DuckDBPyConnection:
        as_of_utc = _require_aware(as_of)
        literal = as_of_utc.isoformat()  # from a validated datetime, never user text
        con = duckdb.connect(":memory:")
        con.execute("SET TimeZone = 'UTC'")
        for name, paths in files.items():
            if not paths:
                continue
            listing = ", ".join("'" + f.replace("'", "''") + "'" for f in paths)
            con.execute(
                f"CREATE VIEW {name} AS SELECT * FROM read_parquet([{listing}], "  # noqa: S608
                f"hive_partitioning = true, union_by_name = true) "
                f"WHERE known_at <= TIMESTAMPTZ '{literal}'"
            )
        if macro and self.macro_path is not None:
            # filtered before registration so the unfiltered calendar is never queryable
            frame = self._macro_frame()
            con.register(MACRO_VIEW, frame[frame["known_at"] <= pd.Timestamp(as_of_utc)])
        return con

    def klines(
        self,
        interval: str,
        symbols: Sequence[str] | None,
        start: datetime,
        end: datetime,
        as_of: datetime,
    ) -> pd.DataFrame:
        """Candles of ``symbols`` (None = all) with ``start <= open_time < end`` known at
        ``as_of``. Only the named symbols' files are read."""
        start_utc = _require_aware(start, "start")
        end_utc = _require_aware(end, "end")
        view = f"klines_{_check_name('interval', interval)}"
        if symbols is None:
            files = self._files(f"klines/interval={interval}/**/*.parquet")
        else:
            files = sorted(
                f
                for s in symbols
                for f in self._files(
                    f"klines/interval={interval}/symbol={_check_name('symbol', s)}/**/*.parquet"
                )
            )
        con = self._open(as_of, {view: files}, macro=False)
        try:
            sql = f"SELECT * FROM {view} WHERE open_time >= ? AND open_time < ?"  # noqa: S608
            params: list[object] = [start_utc, end_utc]
            if symbols is not None:
                sql += " AND symbol IN (SELECT unnest(?))"
                params.append(list(symbols))
            sql += " ORDER BY symbol, open_time"
            df: pd.DataFrame = con.execute(sql, params).to_arrow_table().to_pandas()
        finally:
            con.close()
        return df

    # ---- writer lock -----------------------------------------------------

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Hold ``<root>/.lock`` exclusively for the block; raise ``StoreBusy`` at once if
        another process (or another open of the lock) holds it."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / LOCK_NAME
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise StoreBusy(
                    f"busy: another research command holds {path} (archive sync, universe "
                    "selection or backfill); retry when it has finished"
                ) from exc
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
