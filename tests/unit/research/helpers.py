"""Offline helpers: build archive zips, CHECKSUM bodies and a fake fetcher."""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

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
    odd_close: Mapping[int, int] | None = None,
    late_open: Mapping[int, int] | None = None,
    no_trades: Collection[int] = (),
) -> bytes:
    """``odd_close``: row -> seconds its close is moved; ``late_open``: row -> seconds the whole
    candle is moved; ``no_trades``: rows without volume or trades."""
    start = start or datetime(2024, 1, 1, tzinfo=UTC)
    per = 1000 if unit == "ms" else 1_000_000
    step = _SECONDS[interval] * per
    first = int(start.timestamp()) * per
    lines = []
    if header:
        lines.append("open_time,open,high,low,close,volume,close_time,qv,n,tb,tq,ignore")
    for i in range(rows):
        o = first + i * step + (late_open or {}).get(i, 0) * per
        shift = close_offset + (odd_close or {}).get(i, 0) * per
        volume, trades = (0.0, 0) if i in no_trades else (10.0, 100)
        px = 100.0 + i
        lines.append(
            f"{o},{px},{px + 1},{px - 1},{px + 0.5},{volume},{o + step - 1 + shift},"
            f"{quote_volume},{trades},5.0,{quote_volume / 2},0"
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


def put_hourly(
    store: Any,
    symbol: str,
    start: datetime,
    end: datetime,
    *,
    quote_volume: float = 1e6,
    range_pct: float = 0.0,
    skip: Sequence[datetime] = (),
    price: float = 100.0,
) -> None:
    """Flat 1h candles ``[start, end)`` written into a ``ResearchStore`` month by month and
    merged with what is stored. ``range_pct`` sets high/low around the price (a 0.5% range
    gives a Corwin-Schultz spread of about 1%); ``skip`` leaves those open times missing."""
    import pandas as pd

    opens = pd.date_range(start, end, freq="h", inclusive="left")
    if skip:
        opens = opens[~opens.isin(pd.DatetimeIndex(list(skip)))]
    df = pd.DataFrame({"open_time": opens.astype("datetime64[ns, UTC]")})
    df["close_time"] = df["open_time"] + pd.Timedelta(hours=1)
    df["known_at"] = df["close_time"]
    df["open"] = price
    df["high"] = price * (1 + range_pct)
    df["low"] = price * (1 - range_pct)
    df["close"] = price
    df["volume"] = quote_volume / price
    df["quote_volume"] = quote_volume
    df["trades"] = 100
    df["taker_buy_base"] = df["volume"] / 2
    df["taker_buy_quote"] = quote_volume / 2
    for month, part in df.groupby(df["open_time"].dt.strftime("%Y-%m")):
        existing = store.read_month("1h", symbol, month)
        merged = part if existing is None else pd.concat([existing, part], ignore_index=True)
        store.write_klines("1h", symbol, str(month), merged)


def mark_ingested(store: Any, symbols: Sequence[str], day: str = "2024-01-07") -> None:
    """Record each symbol's 1h daily archive file for ``day`` as ingested in the manifest."""
    from datetime import UTC, datetime

    from trading_system.research.data.archive import ArchiveFile
    from trading_system.research.data.sync import Manifest, ManifestEntry

    manifest = Manifest(store.root)
    for symbol in symbols:
        f = ArchiveFile(symbol, "1h", "daily", day)
        manifest.append(
            ManifestEntry(
                url=f.url,
                symbol=symbol,
                interval="1h",
                kind="daily",
                period=day,
                status="ingested",
                zip_sha256="0" * 64,
                rows=24,
                first_open=None,
                last_open=None,
                detail="",
                recorded_at=datetime(2024, 1, 8, tzinfo=UTC),
            )
        )
