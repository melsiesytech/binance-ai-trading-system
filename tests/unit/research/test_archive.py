from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from research.helpers import FakeFetch, checksum_body, kline_zip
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
        ArchiveFile("BTCUSDT", "1h", "monthly", "2024-01"),
        ArchiveFile("BTCUSDT", "1h", "daily", "2024-02-03"),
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
    ms = parse_klines(kline_zip("BTCUSDT", "1h", "2024-01", 5, unit="ms"), "1h")[0]
    us = parse_klines(kline_zip("BTCUSDT", "1h", "2025-01", 5, unit="us"), "1h")[0]
    pd.testing.assert_frame_equal(ms, us)
    assert tuple(ms.columns) == KLINE_COLUMNS
    assert str(ms["open_time"].dt.tz) == "UTC"
    assert ms["open_time"].iloc[0] == pd.Timestamp("2024-01-01", tz="UTC")


def test_known_at_is_close_time() -> None:
    df = parse_klines(kline_zip("BTCUSDT", "1h", "2024-01", 3), "1h")[0]
    assert (df["close_time"] == df["open_time"] + pd.Timedelta(hours=1)).all()
    assert (df["known_at"] == df["close_time"]).all()


def test_bad_close_time_refused() -> None:
    with pytest.raises(ValueError, match="close_time"):
        parse_klines(kline_zip("BTCUSDT", "1h", "2024-01", 3, close_offset=5), "1h")


def _odd(rows: int = 48, **odd: Any) -> tuple[pd.DataFrame, str]:
    return parse_klines(kline_zip("BTCUSDT", "1h", "2024-01", rows, **odd), "1h")


def test_regular_file_has_no_note() -> None:
    df, note = _odd()
    assert len(df) == 48 and note == ""


def test_candle_cut_short_by_an_outage_is_kept_and_noted() -> None:
    df, note = _odd(odd_close={5: -1200})
    assert len(df) == 48
    row = df.iloc[5]
    assert row["open_time"] == pd.Timestamp("2024-01-01T05:00", tz="UTC")
    assert row["known_at"] == row["close_time"] == pd.Timestamp("2024-01-01T06:00", tz="UTC")
    assert note == "closed early, kept: 2024-01-01T05:00"


@pytest.mark.parametrize("seconds", [60, 7200])
def test_candle_closing_after_its_period_is_left_out(seconds: int) -> None:
    df, note = _odd(odd_close={5: seconds})  # it would hold prices from after known_at
    assert len(df) == 47 and pd.Timestamp("2024-01-01T05:00", tz="UTC") not in set(df["open_time"])
    assert note == "closed late, left out: 2024-01-01T05:00"


def test_candle_closing_before_it_opened_is_left_out() -> None:
    df, note = _odd(odd_close={5: -3700}, no_trades=[5])
    assert len(df) == 47 and note == "closed before its open, left out: 2024-01-01T05:00"


def test_candles_off_the_interval_grid_are_left_out() -> None:
    df, note = _odd(late_open={i: 1680 for i in range(10, 20)})
    assert len(df) == 38 and (df["open_time"].dt.minute == 0).all()
    assert note == ("off the 1h grid, left out: 2024-01-01T10:28 to 2024-01-01T19:28 (10 candles)")


def test_more_than_two_odd_closes_refuse_the_file() -> None:
    assert len(_odd(odd_close={5: -60, 9: -60})[0]) == 48
    with pytest.raises(ValueError, match="3 of 48 candles .*close_time"):
        _odd(odd_close={5: -60, 9: -60, 20: -60})


def test_file_of_another_interval_is_refused() -> None:
    with pytest.raises(ValueError, match="close_time"):
        parse_klines(kline_zip("BTCUSDT", "1m", "2024-01", 180), "1h")
    with pytest.raises(ValueError, match="close_time"):
        parse_klines(kline_zip("BTCUSDT", "1h", "2024-01", 48), "1m")


def test_file_with_nothing_left_is_refused() -> None:
    with pytest.raises(ValueError, match="no usable candle"):
        _odd(rows=2, odd_close={0: 60, 1: 60})


def test_header_row_tolerated() -> None:
    df = parse_klines(kline_zip("BTCUSDT", "1h", "2024-01", 3, header=True), "1h")[0]
    assert len(df) == 3
