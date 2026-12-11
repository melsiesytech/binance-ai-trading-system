"""OHLCV data quality checks (docs/MARKET_DATA_SPECIFICATION.md).

Distinguishes data that is unavailable, has holes (MISSING), is behind the clock
(STALE), or shows a genuinely inactive market (INACTIVE). Only OK may ever feed
signals. Timestamps are candle *open* times in UTC, as Freqtrade stores them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close", "volume")
_UNITS = {"m": "min", "h": "h", "d": "D", "w": "W"}


def timeframe_delta(timeframe: str) -> pd.Timedelta:
    """Freqtrade timeframe ('5m', '1h', '4h', '1d', '1w') -> Timedelta. Months are refused."""
    number, unit = timeframe[:-1], timeframe[-1]
    if not number.isdigit() or unit not in _UNITS:
        raise ValueError(f"unsupported timeframe {timeframe!r}")
    return pd.Timedelta(int(number), unit=_UNITS[unit])


class DataStatus(StrEnum):
    OK = "OK"
    STALE = "STALE"
    MISSING = "MISSING"
    INACTIVE = "INACTIVE"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True)
class DataQualityReport:
    pair: str
    timeframe: str
    status: DataStatus
    last_candle: datetime | None
    gaps: int
    duplicates: int
    detail: str

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["last_candle"] = self.last_candle.isoformat() if self.last_candle else None
        return d


def _report(pair: str, tf: str, status: DataStatus, detail: str, **kw: Any) -> DataQualityReport:
    return DataQualityReport(
        pair=pair,
        timeframe=tf,
        status=status,
        last_candle=kw.get("last"),
        gaps=kw.get("gaps", 0),
        duplicates=kw.get("dups", 0),
        detail=detail,
    )


def _invalid_rows(window: pd.DataFrame) -> pd.Series:
    """NaN anywhere, non-positive prices, negative volume, or high/low inconsistent."""
    prices = window[["open", "high", "low", "close"]]
    body_high = window[["open", "close", "low"]].max(axis=1)
    body_low = window[["open", "close"]].min(axis=1)
    invalid: pd.Series = (
        window[list(PRICE_COLUMNS)].isna().any(axis=1)
        | (prices <= 0).any(axis=1)
        | (window["volume"] < 0)
        | (window["high"] < body_high)
        | (window["low"] > body_low)
    )
    return invalid


def assess(
    df: pd.DataFrame | None,
    pair: str,
    timeframe: str,
    now: datetime,
    lookback: int = 200,
    grace: timedelta = timedelta(minutes=2),
) -> DataQualityReport:
    """Classify the last ``lookback`` candles. Precedence: UNAVAILABLE, MISSING (not yet
    closed / future, misaligned, gaps, duplicates, invalid values), STALE, INACTIVE, OK."""
    if df is None or df.empty:
        return _report(pair, timeframe, DataStatus.UNAVAILABLE, "no data")
    absent = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if absent:
        return _report(pair, timeframe, DataStatus.UNAVAILABLE, f"missing columns {absent}")
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        return _report(pair, timeframe, DataStatus.UNAVAILABLE, "date column is not datetime")
    if getattr(df["date"].dt, "tz", None) is None:
        return _report(
            pair, timeframe, DataStatus.MISSING, "timestamps have no timezone (need UTC)"
        )

    step = timeframe_delta(timeframe)
    df = df.assign(date=df["date"].dt.tz_convert("UTC")).sort_values("date", kind="stable")
    dates = df["date"]
    last_ts = dates.iloc[-1]
    last = last_ts.to_pydatetime()
    now_ts = pd.Timestamp(now)
    if last_ts + step > now_ts:
        return _report(
            pair,
            timeframe,
            DataStatus.MISSING,
            f"candle {last_ts} has not closed yet at {now_ts} (future or still forming)",
            last=last,
        )

    window_start = last_ts - step * (lookback - 1)
    in_window = dates >= window_start
    window = df[in_window]
    wdates = window["date"]
    if not timeframe.endswith("w") and bool((wdates.dt.floor(step) != wdates).any()):
        return _report(
            pair, timeframe, DataStatus.MISSING, f"timestamps not aligned to {timeframe}", last=last
        )
    dups = int(wdates.duplicated().sum())
    expected = pd.date_range(window_start, last_ts, freq=step)
    gaps = int(len(expected.difference(pd.DatetimeIndex(wdates.unique()))))
    kw = {"last": last, "gaps": gaps, "dups": dups}
    if gaps or dups:
        return _report(pair, timeframe, DataStatus.MISSING, f"{gaps} gaps, {dups} duplicates", **kw)

    bad = int(_invalid_rows(window).sum())
    if bad:
        return _report(
            pair,
            timeframe,
            DataStatus.MISSING,
            f"{bad} invalid candles (NaN, non-positive price, negative volume or high/low "
            "inconsistent)",
            **kw,
        )

    newest_closed_open = pd.Timestamp(now - grace).floor(step) - step
    if last_ts < newest_closed_open:
        return _report(
            pair, timeframe, DataStatus.STALE, f"expected candle {newest_closed_open}", **kw
        )

    zero = int((window["volume"] == 0).sum())
    if zero:
        return _report(
            pair, timeframe, DataStatus.INACTIVE, f"{zero} zero-volume candles in window", **kw
        )
    return _report(pair, timeframe, DataStatus.OK, "ok", **kw)


def assess_directory(
    datadir: Path,
    timeframe: str,
    now: datetime,
    expected_pairs: Sequence[str] | None = None,
) -> list[DataQualityReport]:
    """Assess every ``*-{timeframe}.feather`` file; each expected pair without a file is
    reported UNAVAILABLE so a partial download can never look complete."""
    reports = []
    seen = set()
    for path in sorted(datadir.glob(f"*-{timeframe}.feather")):
        pair = path.name.removesuffix(f"-{timeframe}.feather").replace("_", "/", 1)
        seen.add(pair)
        try:
            df = pd.read_feather(path)
        except Exception as exc:  # unreadable file is unavailable data, not a crash
            reports.append(_report(pair, timeframe, DataStatus.UNAVAILABLE, type(exc).__name__))
            continue
        reports.append(assess(df, pair, timeframe, now))
    for pair in expected_pairs or []:
        if pair not in seen:
            reports.append(_report(pair, timeframe, DataStatus.UNAVAILABLE, "no data file"))
    return reports
