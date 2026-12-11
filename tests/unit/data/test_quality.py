import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from trading_system.data.quality import DataStatus, assess

NOW = datetime(2026, 1, 10, 12, 30, tzinfo=UTC)  # last closed 1h candle opened 11:00


def _df(n: int = 300, end_open: datetime = datetime(2026, 1, 10, 11, tzinfo=UTC)) -> pd.DataFrame:
    dates = pd.date_range(end=end_open, periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"date": dates, "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.0, "volume": 10.0}
    )


def test_clean_series_ok() -> None:
    r = assess(_df(), "BTC/USDT", "1h", NOW)
    assert r.status is DataStatus.OK
    assert (r.gaps, r.duplicates) == (0, 0)
    assert r.last_candle == datetime(2026, 1, 10, 11, tzinfo=UTC)


@pytest.mark.parametrize("df", [None, _df().iloc[0:0]])
def test_none_or_empty_unavailable(df: pd.DataFrame | None) -> None:
    assert assess(df, "BTC/USDT", "1h", NOW).status is DataStatus.UNAVAILABLE


def test_gap_missing() -> None:
    df = _df().drop(index=250)
    r = assess(df, "BTC/USDT", "1h", NOW)
    assert r.status is DataStatus.MISSING
    assert r.gaps == 1


def test_gap_outside_lookback_ignored() -> None:
    df = _df(n=500).drop(index=10)
    assert assess(df, "BTC/USDT", "1h", NOW, lookback=200).status is DataStatus.OK


def test_duplicate_missing() -> None:
    df = pd.concat([_df(), _df().tail(1)], ignore_index=True)
    r = assess(df, "BTC/USDT", "1h", NOW)
    assert r.status is DataStatus.MISSING
    assert r.duplicates == 1


def test_stale() -> None:
    df = _df(end_open=datetime(2026, 1, 10, 9, tzinfo=UTC))  # 10:00 candle missing at 12:30
    assert assess(df, "BTC/USDT", "1h", NOW).status is DataStatus.STALE


def test_within_grace_not_stale() -> None:
    # at 12:01 the 11:00 candle has just closed; 10:00 as last candle is within grace
    now = datetime(2026, 1, 10, 12, 1, tzinfo=UTC)
    df = _df(end_open=datetime(2026, 1, 10, 10, tzinfo=UTC))
    assert assess(df, "BTC/USDT", "1h", now).status is DataStatus.OK


def test_zero_volume_tail_inactive() -> None:
    df = _df()
    df.loc[df.index[-3:], "volume"] = 0.0
    assert assess(df, "BTC/USDT", "1h", NOW).status is DataStatus.INACTIVE


def test_naive_timestamps_rejected() -> None:
    df = _df()
    df["date"] = df["date"].dt.tz_localize(None)
    r = assess(df, "BTC/USDT", "1h", NOW)
    assert r.status is DataStatus.MISSING
    assert "timezone" in r.detail


def test_precedence_missing_over_stale() -> None:
    df = _df(end_open=datetime(2026, 1, 10, 9, tzinfo=UTC)).drop(index=100)
    assert assess(df, "BTC/USDT", "1h", NOW).status is DataStatus.MISSING


def _cli(datadir: Path, now: datetime, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "trading_system",
            "data-quality",
            "--datadir",
            str(datadir),
            "--timeframe",
            "1h",
            "--now",
            now.isoformat(),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=dict(os.environ),
    )


def test_cli_reports_json(tmp_path: Path) -> None:
    _df().to_feather(tmp_path / "BTC_USDT-1h.feather")
    ok = _cli(tmp_path, NOW)
    assert ok.returncode == 0, ok.stderr
    report = json.loads(ok.stdout)
    assert report["all_ok"] is True
    assert report["pairs"][0]["pair"] == "BTC/USDT"
    stale = _cli(tmp_path, NOW + timedelta(hours=5))
    assert stale.returncode == 1
    assert json.loads(stale.stdout)["pairs"][0]["status"] == "STALE"


def test_cli_empty_dir_fails(tmp_path: Path) -> None:
    r = _cli(tmp_path, NOW)
    assert r.returncode == 1


@pytest.mark.parametrize("tf, minutes", [("5m", 5), ("1h", 60), ("4h", 240), ("1d", 1440)])
def test_timeframe_parsing(tf: str, minutes: int) -> None:
    import warnings

    from trading_system.data.quality import timeframe_delta

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert timeframe_delta(tf) == pd.Timedelta(minutes=minutes)


def test_unknown_timeframe_rejected() -> None:
    from trading_system.data.quality import timeframe_delta

    with pytest.raises(ValueError):
        timeframe_delta("1M")


# --- final-review fixes -------------------------------------------------------------


@pytest.mark.parametrize("rows", [[-1], [-2, -1], [-150]])
def test_any_zero_volume_in_window_inactive(rows: list[int]) -> None:
    df = _df()
    df.loc[df.index[rows], "volume"] = 0.0
    assert assess(df, "BTC/USDT", "1h", NOW).status is DataStatus.INACTIVE


def test_zero_volume_outside_lookback_ignored() -> None:
    df = _df(n=500)
    df.loc[df.index[10], "volume"] = 0.0
    assert assess(df, "BTC/USDT", "1h", NOW, lookback=200).status is DataStatus.OK


@pytest.mark.parametrize(
    "column, value",
    [
        ("close", float("nan")),
        ("volume", float("nan")),
        ("close", -1.0),
        ("open", 0.0),
        ("volume", -5.0),
        ("high", 0.5),  # high below low (0.9)
    ],
)
def test_invalid_candle_values_missing(column: str, value: float) -> None:
    df = _df()
    df.loc[df.index[-1], column] = value
    r = assess(df, "BTC/USDT", "1h", NOW)
    assert r.status is DataStatus.MISSING
    assert "invalid" in r.detail


def test_future_candle_missing() -> None:
    df = _df(end_open=datetime(2026, 1, 11, 11, tzinfo=UTC))  # a day ahead of NOW
    r = assess(df, "BTC/USDT", "1h", NOW)
    assert r.status is DataStatus.MISSING
    assert "not closed" in r.detail


def test_forming_candle_missing() -> None:
    # 12:00 candle is still forming at 12:30; it must never be treated as closed data.
    df = _df(end_open=datetime(2026, 1, 10, 12, tzinfo=UTC))
    r = assess(df, "BTC/USDT", "1h", NOW)
    assert r.status is DataStatus.MISSING
    assert "not closed" in r.detail


def test_just_closed_candle_ok() -> None:
    # at 12:00:30 the 11:00 candle has closed
    now = datetime(2026, 1, 10, 12, 0, 30, tzinfo=UTC)
    assert assess(_df(), "BTC/USDT", "1h", now).status is DataStatus.OK


def test_misaligned_timestamps_missing() -> None:
    df = _df()
    df["date"] = df["date"] - pd.Timedelta(minutes=30)
    r = assess(df, "BTC/USDT", "1h", NOW)
    assert r.status is DataStatus.MISSING
    assert "aligned" in r.detail


@pytest.mark.parametrize("drop", ["volume", "close"])
def test_missing_column_unavailable(drop: str) -> None:
    r = assess(_df().drop(columns=[drop]), "BTC/USDT", "1h", NOW)
    assert r.status is DataStatus.UNAVAILABLE


def test_non_datetime_dates_unavailable() -> None:
    df = _df()
    df["date"] = df["date"].astype(str)
    assert assess(df, "BTC/USDT", "1h", NOW).status is DataStatus.UNAVAILABLE


def test_directory_reports_allowlisted_pairs_without_file(tmp_path: Path) -> None:
    from trading_system.data.quality import assess_directory

    _df().to_feather(tmp_path / "BTC_USDT-1h.feather")
    reports = assess_directory(tmp_path, "1h", NOW, expected_pairs=["BTC/USDT", "ETH/USDT"])
    by_pair = {r.pair: r.status for r in reports}
    assert by_pair == {"BTC/USDT": DataStatus.OK, "ETH/USDT": DataStatus.UNAVAILABLE}


def test_cli_fails_when_allowlisted_pair_has_no_file(tmp_path: Path) -> None:
    _df().to_feather(tmp_path / "BTC_USDT-1h.feather")
    allow = tmp_path / "pairs.json"
    allow.write_text(json.dumps({"allowlist": ["BTC/USDT", "ETH/USDT"]}))
    r = _cli(tmp_path, NOW, "--allowlist", str(allow))
    assert r.returncode == 1
    report = json.loads(r.stdout)
    assert report["all_ok"] is False
    assert {p["pair"]: p["status"] for p in report["pairs"]}["ETH/USDT"] == "UNAVAILABLE"
