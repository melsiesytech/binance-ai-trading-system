"""data.binance.vision archive client: S3 listing, checksum-verified download, kline parsing."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal
from urllib.parse import quote
from xml.etree import ElementTree as ET  # noqa: S405 - see _parse_listing

import pandas as pd

from trading_system.research.data.fetch import Fetch, NotFound

BASE_URL = "https://data.binance.vision"
LISTING_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
KLINE_COLUMNS = (
    "open_time",
    "close_time",
    "known_at",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
)

_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_LEVERAGED = re.compile(r"^[A-Z0-9]+(UP|DOWN|BULL|BEAR)USDT$")
_INTERVAL = re.compile(r"^(\d+)([mhd])$")
_UNIT_SECONDS = {"m": 60, "h": 3600, "d": 86400}
_MICROSECOND_THRESHOLD = 10**15
MAX_ODD_CLOSES = 2
"""Candles per file whose recorded close is not open + interval. An exchange outage leaves one
(verified on archive files of 2017 to 2026); more means the file is not what it says it is."""
_RAW = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "raw_close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
)


class ChecksumError(ValueError):
    """A CHECKSUM file is missing, malformed, for another file, or does not match."""


@dataclass(frozen=True)
class ArchiveFile:
    symbol: str
    interval: str
    kind: Literal["monthly", "daily"]
    period: str  # "2024-01" (monthly) or "2024-01-15" (daily)

    @property
    def filename(self) -> str:
        return f"{self.symbol}-{self.interval}-{self.period}.zip"

    @property
    def url(self) -> str:
        return (
            f"{BASE_URL}/data/spot/{self.kind}/klines/{self.symbol}/{self.interval}/{self.filename}"
        )


def listing_url(prefix: str, *, delimiter: bool, marker: str | None = None) -> str:
    url = f"{LISTING_URL}?prefix={quote(prefix, safe='')}&max-keys=1000"
    if delimiter:
        url += "&delimiter=%2F"
    if marker:
        url += f"&marker={quote(marker, safe='')}"
    return url


def _parse_listing(body: bytes, tag: str, leaf: str) -> tuple[list[str], str | None]:
    # stdlib expat >= 2.4.1 rejects entity-expansion attacks and resolves no external entities.
    root = ET.fromstring(body)  # noqa: S314
    items = [
        el.text or ""
        for el in root.findall(f"s3:{tag}/s3:{leaf}", _NS)
        if el.text  # skip empty elements
    ]
    if (root.findtext("s3:IsTruncated", default="false", namespaces=_NS) or "").lower() != "true":
        return items, None
    marker = root.findtext("s3:NextMarker", namespaces=_NS) or (items[-1] if items else None)
    if not marker:
        raise ValueError("truncated listing without a continuation marker")
    return items, marker


def _list(fetch: Fetch, prefix: str, *, delimiter: bool) -> list[str]:
    tag, leaf = ("CommonPrefixes", "Prefix") if delimiter else ("Contents", "Key")
    out: list[str] = []
    marker: str | None = None
    seen: set[str] = set()
    while True:
        items, marker = _parse_listing(
            fetch(listing_url(prefix, delimiter=delimiter, marker=marker)), tag, leaf
        )
        out += items
        if marker is None:
            return out
        if marker in seen:
            raise ValueError(f"listing pagination did not advance at {marker!r}")
        seen.add(marker)


def list_prefixes(fetch: Fetch, prefix: str) -> list[str]:
    """Sub-prefixes ("directories") directly under ``prefix``, following pagination."""
    return _list(fetch, prefix, delimiter=True)


def list_keys(fetch: Fetch, prefix: str) -> list[str]:
    """``.zip`` object keys under ``prefix``, following pagination."""
    return [k for k in _list(fetch, prefix, delimiter=False) if k.endswith(".zip")]


def usdt_symbols(fetch: Fetch, exclude_bases: Collection[str]) -> list[str]:
    """All USDT spot symbols in the archive, delisted ones included, leveraged tokens dropped."""
    excluded = {f"{b}USDT" for b in exclude_bases}
    names = (
        p.rstrip("/").rsplit("/", 1)[-1] for p in list_prefixes(fetch, "data/spot/monthly/klines/")
    )
    return sorted(
        n for n in names if n.endswith("USDT") and n not in excluded and not _LEVERAGED.match(n)
    )


def archive_files(fetch: Fetch, symbol: str, interval: str) -> list[ArchiveFile]:
    """Monthly and daily kline files for a symbol, monthly first, then daily, each by period."""
    files: list[ArchiveFile] = []
    for kind in ("monthly", "daily"):
        prefix = f"data/spot/{kind}/klines/{symbol}/{interval}/"
        stem = f"{symbol}-{interval}-"
        for key in list_keys(fetch, prefix):
            name = key.rsplit("/", 1)[-1]
            if name.startswith(stem):
                files.append(ArchiveFile(symbol, interval, kind, name[len(stem) : -len(".zip")]))
    return sorted(files, key=lambda f: (f.kind != "monthly", f.period))


def parse_checksum(body: bytes, filename: str) -> str:
    """The sha256 for ``filename`` from a ``<64 hex>  <filename>`` CHECKSUM body."""
    for line in body.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == filename:
            digest = parts[0].lower()
            if re.fullmatch(r"[0-9a-f]{64}", digest):
                return digest
            raise ChecksumError(f"malformed checksum for {filename}: {parts[0]!r}")
    raise ChecksumError(f"no checksum for {filename} in CHECKSUM file")


def download_verified(fetch: Fetch, f: ArchiveFile) -> tuple[bytes, str]:
    """Download a zip and verify it against its CHECKSUM; never returns unverified bytes."""
    try:
        checksum_body = fetch(f.url + ".CHECKSUM")
    except NotFound as exc:
        raise ChecksumError(f"missing CHECKSUM for {f.filename}") from exc
    expected = parse_checksum(checksum_body, f.filename)
    data = fetch(f.url)
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ChecksumError(
            f"checksum mismatch for {f.filename}: expected {expected}, got {actual}"
        )
    return data, actual


def interval_seconds(interval: str) -> int:
    m = _INTERVAL.match(interval)
    if not m:
        raise ValueError(f"unsupported interval {interval!r}")
    return int(m.group(1)) * _UNIT_SECONDS[m.group(2)]


def _times(open_raw: pd.Series, per_second: int) -> str:
    """The open times as ``first to last (n candles)``, or the one time."""
    iso = [
        datetime.fromtimestamp(int(t) // per_second, UTC).strftime("%Y-%m-%dT%H:%M")
        for t in (open_raw.iloc[0], open_raw.iloc[-1])
    ]
    return iso[0] if len(open_raw) == 1 else f"{iso[0]} to {iso[1]} ({len(open_raw)} candles)"


def parse_klines(zip_bytes: bytes, interval: str) -> tuple[pd.DataFrame, str]:
    """Parse an archive zip to candles and a note on its odd ones ("" when there are none);
    ms and µs timestamps give identical output.

    Exchange outages leave odd candles in the archive. One that closed early is kept: its
    prices are real and it still counts as known only at the end of its period. One that closed
    late (its prices may be from after ``known_at``) or before its open, or that does not open
    on the interval grid, is left out, so it shows as a gap. More than ``MAX_ODD_CLOSES`` odd
    closes, or no candle left, is a ``ValueError``: the file is refused."""
    seconds = interval_seconds(interval)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected exactly one csv in archive, found {names}")
        raw = pd.read_csv(io.BytesIO(zf.read(names[0])), header=None, dtype=str)
    if raw.shape[1] != len(_RAW):
        raise ValueError(f"expected {len(_RAW)} columns, found {raw.shape[1]}")
    raw.columns = list(_RAW)
    if len(raw) and not str(raw.iloc[0]["open_time"]).strip().isdigit():
        raw = raw.iloc[1:]  # header row
    if raw.empty:
        return pd.DataFrame({c: [] for c in KLINE_COLUMNS}), ""
    open_raw = raw["open_time"].astype("int64")
    close_raw = raw["raw_close_time"].astype("int64")
    micro = int(open_raw.iloc[0]) >= _MICROSECOND_THRESHOLD
    per_second = 10**6 if micro else 10**3
    period = seconds * per_second
    expected_close = open_raw + period - 1
    odd_close = close_raw != expected_close
    if int(odd_close.sum()) > MAX_ODD_CLOSES:
        row = raw[odd_close].iloc[0]
        raise ValueError(
            f"{int(odd_close.sum())} of {len(raw)} candles have a bad close_time, first "
            f"{row['raw_close_time']} for open_time {row['open_time']} (interval {interval})"
        )
    off_grid = open_raw % period != 0
    late = ~off_grid & (close_raw > expected_close)
    inverted = ~off_grid & (close_raw < open_raw)
    early = ~off_grid & odd_close & ~late & ~inverted
    note = "; ".join(
        f"{label}: {_times(open_raw[mask], per_second)}"
        for label, mask in (
            ("closed early, kept", early),
            ("closed late, left out", late),
            ("closed before its open, left out", inverted),
            (f"off the {interval} grid, left out", off_grid),
        )
        if mask.any()
    )
    usable = ~(off_grid | late | inverted)
    if not usable.any():
        raise ValueError(f"no usable candle: {note}")
    raw, open_raw = raw[usable], open_raw[usable]
    unit: Literal["ms", "us"] = "us" if micro else "ms"
    open_time = pd.to_datetime(open_raw, unit=unit, utc=True).astype("datetime64[ns, UTC]")
    out = pd.DataFrame({"open_time": open_time.reset_index(drop=True)})
    out["close_time"] = out["open_time"] + pd.Timedelta(seconds=seconds)
    out["known_at"] = out["close_time"]
    raw = raw.reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume", "quote_volume"):
        out[col] = raw[col].astype("float64")
    out["trades"] = raw["trades"].astype("int64")
    for col in ("taker_buy_base", "taker_buy_quote"):
        out[col] = raw[col].astype("float64")
    return out[list(KLINE_COLUMNS)], note
