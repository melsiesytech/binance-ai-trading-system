"""Offline helpers: build archive zips, CHECKSUM bodies and a fake fetcher."""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import UTC, datetime
from typing import Literal

from trading_system.research.data.fetch import NotFound

_SECONDS = {"1m": 60, "1h": 3600}


def kline_zip(
    symbol: str,
    interval: str,
    period: str,
    rows: int,
    *,
    unit: Literal["ms", "us"] = "ms",
    start: datetime | None = None,
    quote_volume: float = 1e6,
    header: bool = False,
    close_offset: int = 0,
) -> bytes:
    start = start or datetime(2024, 1, 1, tzinfo=UTC)
    per = 1000 if unit == "ms" else 1_000_000
    step = _SECONDS[interval] * per
    first = int(start.timestamp()) * per
    lines = []
    if header:
        lines.append("open_time,open,high,low,close,volume,close_time,qv,n,tb,tq,ignore")
    for i in range(rows):
        o = first + i * step
        px = 100.0 + i
        lines.append(
            f"{o},{px},{px + 1},{px - 1},{px + 0.5},10.0,{o + step - 1 + close_offset},"
            f"{quote_volume},100,5.0,{quote_volume / 2},0"
        )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{symbol}-{interval}-{period}.csv", "\n".join(lines) + "\n")
    return buf.getvalue()


def checksum_body(zip_bytes: bytes, filename: str) -> bytes:
    return f"{hashlib.sha256(zip_bytes).hexdigest()}  {filename}\n".encode()


class FakeFetch:
    def __init__(self, responses: dict[str, bytes] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        if url not in self.responses:
            raise NotFound(url)
        return self.responses[url]
