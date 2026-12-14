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


_NS = "http://s3.amazonaws.com/doc/2006-03-01/"


class ArchiveWorld(FakeFetch):
    """A fake data.binance.vision: ``add`` registers a zip, its CHECKSUM and the S3 listings."""

    def __init__(self) -> None:
        super().__init__()
        self._periods: dict[tuple[str, str, str], list[str]] = {}

    def add(
        self,
        symbol: str,
        interval: str,
        kind: str,
        period: str,
        data: bytes,
        *,
        checksum: bytes | None = None,
    ) -> str:
        from trading_system.research.data.archive import BASE_URL, listing_url

        name = f"{symbol}-{interval}-{period}.zip"
        url = f"{BASE_URL}/data/spot/{kind}/klines/{symbol}/{interval}/{name}"
        self.responses[url] = data
        self.responses[url + ".CHECKSUM"] = (
            checksum if checksum is not None else checksum_body(data, name)
        )
        self._periods.setdefault((symbol, interval, kind), []).append(period)
        prefix = f"data/spot/{kind}/klines/{symbol}/{interval}/"
        keys = "".join(
            f"<Contents><Key>{prefix}{symbol}-{interval}-{p}.zip</Key></Contents>"
            for p in sorted(self._periods[(symbol, interval, kind)])
        )
        self.responses[listing_url(prefix, delimiter=False)] = (
            f'<ListBucketResult xmlns="{_NS}">{keys}<IsTruncated>false</IsTruncated>'
            "</ListBucketResult>"
        ).encode()
        # no daily/monthly listing yet for the other kind: an empty one
        for other in ("monthly", "daily"):
            op = f"data/spot/{other}/klines/{symbol}/{interval}/"
            self.responses.setdefault(
                listing_url(op, delimiter=False),
                f'<ListBucketResult xmlns="{_NS}"><IsTruncated>false</IsTruncated>'
                "</ListBucketResult>".encode(),
            )
        syms = sorted({s for s, _, k in self._periods if k == "monthly"})
        common = "".join(
            f"<CommonPrefixes><Prefix>data/spot/monthly/klines/{s}/</Prefix></CommonPrefixes>"
            for s in syms
        )
        self.responses[listing_url("data/spot/monthly/klines/", delimiter=True)] = (
            f'<ListBucketResult xmlns="{_NS}">{common}<IsTruncated>false</IsTruncated>'
            "</ListBucketResult>"
        ).encode()
        return url

    def downloads(self) -> list[str]:
        return [c for c in self.calls if c.endswith(".zip")]
