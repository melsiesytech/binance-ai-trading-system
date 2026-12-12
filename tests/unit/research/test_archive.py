from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from research.conftest import FakeFetch, checksum_body, kline_zip
from trading_system.research.data.archive import (
    KLINE_COLUMNS,
    ArchiveFile,
    ChecksumError,
    archive_files,
    download_verified,
    listing_url,
    parse_klines,
    usdt_symbols,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "binance_vision"
PREFIX = "data/spot/monthly/klines/"
FILE = ArchiveFile("BTCUSDT", "1h", "monthly", "2024-01")


def _listing_fetch() -> FakeFetch:
    return FakeFetch(
        {
            listing_url(PREFIX, delimiter=True): (FIXTURES / "listing-page1.xml").read_bytes(),
            listing_url(PREFIX, delimiter=True, marker="data/spot/monthly/klines/BTCUPUSDT/"): (
                FIXTURES / "listing-page2.xml"
            ).read_bytes(),
        }
    )


def test_listing_includes_delisted_symbols() -> None:
    assert usdt_symbols(_listing_fetch(), {"USDC"}) == ["BTCUSDT", "ETHUSDT", "SRMUSDT"]


def test_listing_follows_pagination() -> None:
    fetch = _listing_fetch()
    usdt_symbols(fetch, set())
    assert len(fetch.calls) == 2
    assert "marker=" in fetch.calls[1]


def test_archive_files_lists_monthly_and_daily() -> None:
    def page(keys: list[str]) -> bytes:
        body = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
        return (
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"<IsTruncated>false</IsTruncated>{body}</ListBucketResult>"
        ).encode()

    m = "data/spot/monthly/klines/BTCUSDT/1h/"
    d = "data/spot/daily/klines/BTCUSDT/1h/"
    fetch = FakeFetch(
        {
            listing_url(m, delimiter=False): page(
                [m + "BTCUSDT-1h-2024-01.zip", m + "BTCUSDT-1h-2024-01.zip.CHECKSUM"]
            ),
            listing_url(d, delimiter=False): page([d + "BTCUSDT-1h-2024-02-03.zip"]),
        }
    )
    assert archive_files(fetch, "BTCUSDT", "1h") == [
        ArchiveFile("BTCUSDT", "1h", "daily", "2024-02-03"),
        ArchiveFile("BTCUSDT", "1h", "monthly", "2024-01"),
    ]


def test_archive_file_url_and_filename() -> None:
    assert FILE.filename == "BTCUSDT-1h-2024-01.zip"
    assert FILE.url == (
        "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01.zip"
    )


def test_download_verified_returns_bytes_and_hash() -> None:
    z = kline_zip("BTCUSDT", "1h", "2024-01", 3)
    fetch = FakeFetch({FILE.url: z, FILE.url + ".CHECKSUM": checksum_body(z, FILE.filename)})
    data, digest = download_verified(fetch, FILE)
    assert data == z
    assert len(digest) == 64


def test_checksum_mismatch_refused() -> None:
    z = kline_zip("BTCUSDT", "1h", "2024-01", 3)
    other = kline_zip("BTCUSDT", "1h", "2024-01", 4)
    fetch = FakeFetch({FILE.url: z, FILE.url + ".CHECKSUM": checksum_body(other, FILE.filename)})
    with pytest.raises(ChecksumError) as err:
        download_verified(fetch, FILE)
    import hashlib

    assert hashlib.sha256(z).hexdigest() in str(err.value)
    assert hashlib.sha256(other).hexdigest() in str(err.value)


def test_missing_checksum_refused() -> None:
    z = kline_zip("BTCUSDT", "1h", "2024-01", 3)
    with pytest.raises(ChecksumError):
        download_verified(FakeFetch({FILE.url: z}), FILE)


def test_checksum_for_other_file_refused() -> None:
    z = kline_zip("BTCUSDT", "1h", "2024-01", 3)
    fetch = FakeFetch(
        {FILE.url: z, FILE.url + ".CHECKSUM": checksum_body(z, "BTCUSDT-1h-2024-02.zip")}
    )
    with pytest.raises(ChecksumError):
        download_verified(fetch, FILE)


def test_parse_ms_and_us_timestamps_agree() -> None:
    ms = parse_klines(kline_zip("BTCUSDT", "1h", "2024-01", 5, unit="ms"), "1h")
    us = parse_klines(kline_zip("BTCUSDT", "1h", "2025-01", 5, unit="us"), "1h")
    pd.testing.assert_frame_equal(ms, us)
    assert tuple(ms.columns) == KLINE_COLUMNS
    assert str(ms["open_time"].dt.tz) == "UTC"
    assert ms["open_time"].iloc[0] == pd.Timestamp("2024-01-01", tz="UTC")


def test_known_at_is_close_time() -> None:
    df = parse_klines(kline_zip("BTCUSDT", "1h", "2024-01", 3), "1h")
    assert (df["close_time"] == df["open_time"] + pd.Timedelta(hours=1)).all()
    assert (df["known_at"] == df["close_time"]).all()


def test_bad_close_time_refused() -> None:
    with pytest.raises(ValueError, match="close_time"):
        parse_klines(kline_zip("BTCUSDT", "1h", "2024-01", 3, close_offset=5), "1h")


def test_header_row_tolerated() -> None:
    df = parse_klines(kline_zip("BTCUSDT", "1h", "2024-01", 3, header=True), "1h")
    assert len(df) == 3
