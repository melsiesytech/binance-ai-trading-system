"""Parquet + DuckDB research store. Every view is filtered by ``known_at <= as_of``.

Layout under ``root``: ``klines/interval=<iv>/symbol=<SYM>/month=<YYYY-MM>/data.parquet`` plus
the universe and capture datasets written by later tasks. Reads go through ``connect(as_of)``,
which exposes one view per dataset that has files; a dataset without files has no view, so a
query on it raises ``duckdb.CatalogException`` instead of silently returning zero rows.
Writes are atomic (dot-prefixed temp file, then ``os.replace``) and temp files are never read.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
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

    def connect(self, as_of: datetime) -> duckdb.DuckDBPyConnection:
        as_of_utc = _require_aware(as_of)
        literal = as_of_utc.isoformat()  # from a validated datetime, never user text
        con = duckdb.connect(":memory:")
        con.execute("SET TimeZone = 'UTC'")
        for name, pattern in DATASETS.items():
            files = self._files(pattern)
            if not files:
                continue
            listing = ", ".join("'" + f.replace("'", "''") + "'" for f in files)
            con.execute(
                f"CREATE VIEW {name} AS SELECT * FROM read_parquet([{listing}], "  # noqa: S608
                f"hive_partitioning = true, union_by_name = true) "
                f"WHERE known_at <= TIMESTAMPTZ '{literal}'"
            )
        if self.macro_path is not None:
            # filtered before registration so the unfiltered calendar is never queryable
            macro = self._macro_frame()
            con.register("macro_events", macro[macro["known_at"] <= pd.Timestamp(as_of_utc)])
        return con

    def klines(
        self,
        interval: str,
        symbols: Sequence[str] | None,
        start: datetime,
        end: datetime,
        as_of: datetime,
    ) -> pd.DataFrame:
        start_utc = _require_aware(start, "start")
        end_utc = _require_aware(end, "end")
        view = f"klines_{_check_name('interval', interval)}"
        con = self.connect(as_of)
        sql = f"SELECT * FROM {view} WHERE open_time >= ? AND open_time < ?"  # noqa: S608
        params: list[object] = [start_utc, end_utc]
        if symbols is not None:
            sql += " AND symbol IN (SELECT unnest(?))"
            params.append(list(symbols))
        sql += " ORDER BY symbol, open_time"
        df = con.execute(sql, params).to_arrow_table().to_pandas()
        con.close()
        return df
