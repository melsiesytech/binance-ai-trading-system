"""Universe eligibility metrics (spec section 4 "Universe", 6.1): median daily quote volume,
listing age (restarting at a relisting), Corwin-Schultz spread, round-trip cost against the
library's median 1R stop distance, and 1h data quality.

Plan calls (for Task 10 to record in D-47/D-48; docs are not edited here):
- "median 1R stop distance of the library's strategies" is the 1R of trades the library would
  open: ``(close - stop) / close`` on entry-signal rows that pass the strategy's ``tradeable()``
  gate (stop distance <= MAX_STOP_DISTANCE), pooled across strategies. No entries in the stop
  window means no stop distance (insufficient_data, fail closed).
- A relisting restarts the listing age when consecutive candles are more than
  ``relist_gap_days`` apart (strictly greater, open to open).
- STOP_WARMUP (90 days, a code constant) is fed to the strategies before the stop window.
- The quality window starts at the later of its nominal start and the listing start, so a young
  pair fails ``listing_age`` only, not also ``data_quality``.
- The median volume needs ``volume_window_days`` complete days, else None (insufficient_data).

Point in time: every metric uses only candles with ``known_at <= as_of``. Windows end at the
last complete UTC day at or before ``as_of`` (the archive publishes complete days only).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal

import numpy as np
import pandas as pd

from trading_system.features.pipeline import build_features
from trading_system.integrations.freqtrade.pipeline import resample_4h
from trading_system.research.config import UniverseConfig
from trading_system.research.data.quality import gap_report
from trading_system.strategies.base import MAX_STOP_DISTANCE
from trading_system.strategies.registry import RegistryItem

StopFn = Callable[[pd.DataFrame], pd.Series]
SpreadSource = Literal["corwin_schultz", "capture"]

DAY = timedelta(days=1)
STOP_WARMUP = timedelta(days=90)
"""History fed to the strategies before the stop window. Entry signals depend on the 90-day
ATR percentile and the 4h EMA200, so it must stay at least 90 days; older candles are not
passed (speed)."""

_K = 3 - 2 * math.sqrt(2)


def _ts(moment: datetime) -> pd.Timestamp:
    if moment.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    return pd.Timestamp(moment).tz_convert(UTC)


def _day_end(as_of: datetime) -> pd.Timestamp:
    """End of the last complete UTC day at or before ``as_of``."""
    return _ts(as_of).floor("D")


def _dec(value: float) -> Decimal:
    """The shortest decimal that round-trips the float: 0.0032 compares as 0.0032."""
    return Decimal(repr(float(value)))


def known(k1h: pd.DataFrame, as_of: datetime) -> pd.DataFrame:
    """Rows known at ``as_of`` (``known_at <= as_of``), sorted by open time."""
    k = k1h[pd.to_datetime(k1h["known_at"], utc=True) <= _ts(as_of)]
    return k.sort_values("open_time", kind="stable").reset_index(drop=True)


def daily_from_hourly(k1h: pd.DataFrame) -> pd.DataFrame:
    """Daily bars indexed by UTC day start; complete days only (24 distinct 1h candles).
    Columns: open, high, low, close, volume, quote_volume, known_at (day end)."""
    k = k1h.drop_duplicates("open_time").copy()
    k["open_time"] = pd.to_datetime(k["open_time"], utc=True)
    k = k.sort_values("open_time", kind="stable")
    g = k.groupby(k["open_time"].dt.floor("D"))
    daily = g.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        quote_volume=("quote_volume", "sum"),
    )
    daily = daily[g["open_time"].count() == 24]
    daily.index = pd.DatetimeIndex(daily.index, name="day")
    daily["known_at"] = daily.index + pd.Timedelta(days=1)
    return daily


def corwin_schultz(daily: pd.DataFrame) -> pd.Series:
    """Corwin-Schultz (2012) spread from consecutive UTC days t, t+1, assigned to t+1.
    Negative estimates are set to 0; non-consecutive days give no estimate."""
    d = daily.sort_index()
    h, lo = d["high"].to_numpy(float), d["low"].to_numpy(float)
    idx = pd.DatetimeIndex(d.index)
    if len(d) < 2:
        return pd.Series([], index=idx[:0], dtype=float)
    h0, h1, l0, l1 = h[:-1], h[1:], lo[:-1], lo[1:]
    beta = np.log(h0 / l0) ** 2 + np.log(h1 / l1) ** 2
    gamma = np.log(np.maximum(h0, h1) / np.minimum(l0, l1)) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    spread = np.where(spread > 0, spread, 0.0)
    consecutive = (idx[1:] - idx[:-1]) == pd.Timedelta(days=1)
    return pd.Series(spread[consecutive], index=idx[1:][consecutive], dtype=float)


def median_daily_quote_volume(daily: pd.DataFrame, as_of: datetime, days: int) -> float | None:
    """Median quote volume of the last ``days`` complete days before ``as_of``; None unless
    all ``days`` complete days are present."""
    end = _day_end(as_of)
    window = daily[(daily.index >= end - pd.Timedelta(days=days)) & (daily["known_at"] <= end)]
    if len(window) < days:
        return None
    return float(window["quote_volume"].median())


def listed_since(open_times: pd.Series, relist_gap: timedelta) -> datetime:
    """First candle of the current listing: after the last gap between consecutive candles
    longer than ``relist_gap`` (a delisting and relisting), else the first candle."""
    opens = pd.Series(pd.to_datetime(open_times, utc=True)).drop_duplicates().sort_values()
    if opens.empty:
        raise ValueError("no candles")
    diffs = opens.diff()
    restarts = opens[diffs > pd.Timedelta(relist_gap)]
    first = pd.Timestamp(restarts.iloc[-1] if len(restarts) else opens.iloc[0])
    out: datetime = first.to_pydatetime()
    return out


def library_stop_distances(registry: Mapping[str, RegistryItem]) -> StopFn:
    """1R stop distance ``(close - stop) / close`` of the trades the library would open: only
    rows where a strategy's entry signal is True and its tradeable gate holds (``0 < stop <
    close``, distance <= MAX_STOP_DISTANCE), pooled across strategies and indexed by the
    candle's ``known_at``."""
    items = list(registry.values())

    def stops(k1h: pd.DataFrame) -> pd.Series:
        if k1h.empty:
            return pd.Series([], index=pd.DatetimeIndex([], tz=UTC), dtype=float)
        df = k1h.drop_duplicates("open_time").sort_values("open_time", kind="stable")
        df = df.rename(columns={"open_time": "date"})
        df["date"] = pd.to_datetime(df["date"], utc=True)
        feats = build_features(df.reset_index(drop=True), resample_4h(df))
        close = feats["close"].to_numpy(float)
        at = pd.DatetimeIndex(pd.to_datetime(feats["known_at"], utc=True))
        parts: list[pd.Series] = []
        for item in items:
            sig = item.spec.signals(feats, item.params)
            stop = sig["stop"].to_numpy(float)
            entry = sig["entry"].to_numpy(bool)
            with np.errstate(invalid="ignore", divide="ignore"):
                dist = (close - stop) / close
            ok = (
                entry
                & np.isfinite(stop)
                & (stop > 0)
                & (stop < close)
                & (dist <= MAX_STOP_DISTANCE)
            )
            parts.append(pd.Series((close[ok] - stop[ok]) / close[ok], index=at[ok]))
        return pd.concat(parts).sort_index(kind="stable")

    return stops


def round_trip_cost(spread: float, cfg: UniverseConfig) -> float:
    """2 x fee + the estimated spread (crossed once in a round trip) + 2 x slippage."""
    return float(2 * cfg.fee_per_side + _dec(spread) + 2 * cfg.slippage_per_side)


@dataclass(frozen=True)
class PairMetrics:
    symbol: str
    median_quote_volume: float | None
    listed_days: int | None
    spread: float | None
    spread_source: SpreadSource
    cost: float | None
    stop_distance: float | None
    cost_to_stop: float | None
    missing_share: float | None
    max_gap_hours: float | None


def pair_metrics(
    symbol: str,
    k1h: pd.DataFrame,
    as_of: datetime,
    cfg: UniverseConfig,
    stops: StopFn,
    captured_spread: float | None = None,
) -> PairMetrics:
    """All eligibility metrics for one pair at ``as_of``; ``None`` where the data is missing.
    ``captured_spread`` (from live book capture) replaces the Corwin-Schultz estimate."""
    k = known(k1h, as_of)
    end = _day_end(as_of)
    source: SpreadSource = "capture" if captured_spread is not None else "corwin_schultz"
    if k.empty:
        return PairMetrics(
            symbol, None, None, captured_spread, source, None, None, None, None, None
        )

    daily = daily_from_hourly(k)
    volume = median_daily_quote_volume(daily, as_of, cfg.volume_window_days)
    since = listed_since(k["open_time"], timedelta(days=cfg.relist_gap_days))
    listed_days = (_ts(as_of) - pd.Timestamp(since)).days

    spread = captured_spread
    if spread is None:
        cs = corwin_schultz(daily)
        cs = cs[(cs.index >= end - pd.Timedelta(days=cfg.spread_window_days)) & (cs.index < end)]
        spread = float(cs.mean()) if len(cs) else None
    cost = round_trip_cost(spread, cfg) if spread is not None else None

    stop_start = end - pd.Timedelta(days=cfg.stop_window_days)
    fed = k[pd.to_datetime(k["known_at"], utc=True) > stop_start - pd.Timedelta(STOP_WARMUP)]
    pooled = stops(fed)
    pooled = pooled[(pooled.index > stop_start) & (pooled.index <= end)]
    pooled = pooled[np.isfinite(pooled.to_numpy(float))]
    stop = float(pooled.median()) if len(pooled) else None
    cost_to_stop = cost / stop if cost is not None and stop else None

    q_start = max(
        end - pd.Timedelta(days=cfg.quality_window_days), pd.Timestamp(since)
    ).to_pydatetime()
    report = gap_report(k["open_time"], "1h", q_start, end.to_pydatetime())
    return PairMetrics(
        symbol=symbol,
        median_quote_volume=volume,
        listed_days=listed_days,
        spread=spread,
        spread_source=source,
        cost=cost,
        stop_distance=stop,
        cost_to_stop=cost_to_stop,
        missing_share=report.missing_share,
        max_gap_hours=report.max_gap_hours,
    )


def eligibility(m: PairMetrics, cfg: UniverseConfig) -> list[str]:
    """Failed criteria, in a fixed order; an empty list means eligible. A criterion whose
    inputs are missing is not passed: it adds ``insufficient_data`` (fail closed)."""
    reasons: list[str] = []
    insufficient = False
    if m.median_quote_volume is None:
        insufficient = True
    elif _dec(m.median_quote_volume) < cfg.min_median_daily_quote_volume_usdt:
        reasons.append("volume")
    if m.listed_days is None:
        insufficient = True
    elif m.listed_days < cfg.min_listed_days:
        reasons.append("listing_age")
    if m.cost is None or m.stop_distance is None or m.stop_distance <= 0:
        insufficient = True
    elif _dec(m.cost) > cfg.max_cost_to_stop * _dec(m.stop_distance):
        reasons.append("cost")
    if m.missing_share is None or m.max_gap_hours is None:
        insufficient = True
    elif _dec(m.missing_share) > cfg.max_missing_share or m.max_gap_hours > cfg.max_gap_hours:
        reasons.append("data_quality")
    if insufficient:
        reasons.append("insufficient_data")
    return reasons
