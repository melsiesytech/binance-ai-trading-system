"""Universe eligibility metrics (spec section 4 "Universe", 6.1): median daily quote volume,
listing age (restarting at a relisting), Corwin-Schultz spread, round-trip cost against the
library's median 1R stop distance, and 1h data quality.

One implementation decides (final-review ruling): ``PairHistory.evaluate`` computes every
criterion with the per-criterion helpers below and ``eligibility`` decides each one. Weekly
selection calls it with ``first_failure=True`` (cheapest criterion first, later metrics stay
null); ``pair_metrics`` is the same call with every criterion computed.

Rules the spec leaves open (recorded in D-48):
- "median 1R stop distance of the library's strategies" is the 1R of trades the library would
  open: ``(close - stop) / close`` on entry-signal rows that pass the strategy's ``tradeable()``
  gate (stop distance <= MAX_STOP_DISTANCE), pooled across strategies. No entries in the stop
  window means no stop distance (insufficient_data, fail closed). The stop series is computed
  once over the pair's whole stored history and sliced at ``as_of`` (it is causal).
- A relisting restarts the listing age when consecutive candles are more than
  ``relist_gap_days`` apart (strictly greater, open to open).
- The quality window starts at the later of its nominal start and the listing start, so a young
  pair fails ``listing_age`` only, not also ``data_quality``.
- A day counts for volume when at least VOLUME_MIN_CANDLES of its 24 candles are known (its
  quote volume is the sum of the candles present); the median needs at least
  ``volume_window_days - VOLUME_MAX_MISSING_DAYS`` such days, else None (insufficient_data).
  Missing candles are the data-quality rule's job, so one archive gap does not remove a pair.

Point in time: every metric uses only candles with ``known_at <= as_of``. Windows end at the
last complete UTC day at or before ``as_of`` (the archive publishes complete days only).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, cast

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
VOLUME_MIN_CANDLES = 20
"""A day counts for the volume median with at least this many of its 24 1h candles."""
VOLUME_MAX_MISSING_DAYS = 2
"""The volume median needs ``volume_window_days`` minus this many counted days (28 of 30)."""
CRITERIA_ORDER = ("volume", "listing_age", "cost", "data_quality")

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


def daily_quote_volume(k1h: pd.DataFrame) -> pd.DataFrame:
    """Per UTC day (index = day start): ``quote_volume`` (sum of the candles present),
    ``candles`` (distinct 1h candles) and ``known_at`` (when the last of them became known).
    Only days with at least VOLUME_MIN_CANDLES candles are kept."""
    k = k1h.drop_duplicates("open_time")
    frame = pd.DataFrame(
        {
            "day": pd.to_datetime(k["open_time"], utc=True).dt.floor("D"),
            "quote_volume": k["quote_volume"].to_numpy(float),
            "known_at": pd.to_datetime(k["known_at"], utc=True),
        }
    )
    out = frame.groupby("day").agg(
        quote_volume=("quote_volume", "sum"),
        candles=("quote_volume", "size"),
        known_at=("known_at", "max"),
    )
    out = out[out["candles"] >= VOLUME_MIN_CANDLES]
    out.index = pd.DatetimeIndex(out.index, name="day")
    return out


def median_daily_quote_volume(daily: pd.DataFrame, as_of: datetime, days: int) -> float | None:
    """Median quote volume of the counted days among the last ``days`` complete UTC days before
    ``as_of`` whose candles are all known at ``as_of``; None unless at least ``days -
    VOLUME_MAX_MISSING_DAYS`` days count."""
    end = _day_end(as_of)
    idx = pd.DatetimeIndex(daily.index)
    known = (pd.to_datetime(daily["known_at"], utc=True) <= _ts(as_of)).to_numpy(bool)
    window = daily[(idx >= end - pd.Timedelta(days=days)) & (idx < end) & known]
    if len(window) < max(days - VOLUME_MAX_MISSING_DAYS, 1):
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


def _ns(values: Any) -> np.ndarray:
    ts = pd.to_datetime(pd.Series(values), utc=True).astype("datetime64[ns, UTC]")
    return cast(np.ndarray, ts.to_numpy(dtype="datetime64[ns]").astype("int64"))


def _f(value: Any) -> float | None:
    return None if value is None else float(value)


def eligibility(
    m: PairMetrics, cfg: UniverseConfig, criteria: Collection[str] = CRITERIA_ORDER
) -> list[str]:
    """Failed criteria among ``criteria``, in a fixed order; an empty list means eligible. A
    criterion whose inputs are missing is not passed: it adds ``insufficient_data`` (fail
    closed). This is the only place a criterion is decided."""
    reasons: list[str] = []
    insufficient = False
    if "volume" in criteria:
        if m.median_quote_volume is None:
            insufficient = True
        elif _dec(m.median_quote_volume) < cfg.min_median_daily_quote_volume_usdt:
            reasons.append("volume")
    if "listing_age" in criteria:
        if m.listed_days is None:
            insufficient = True
        elif m.listed_days < cfg.min_listed_days:
            reasons.append("listing_age")
    if "cost" in criteria:
        if m.cost is None or m.stop_distance is None or m.stop_distance <= 0:
            insufficient = True
        elif _dec(m.cost) > cfg.max_cost_to_stop * _dec(m.stop_distance):
            reasons.append("cost")
    if "data_quality" in criteria:
        if m.missing_share is None or m.max_gap_hours is None:
            insufficient = True
        elif _dec(m.missing_share) > cfg.max_missing_share or m.max_gap_hours > cfg.max_gap_hours:
            reasons.append("data_quality")
    if insufficient:
        reasons.append("insufficient_data")
    return reasons


class PairHistory:
    """One pair's stored 1h history, loaded once and evaluated at any ``as_of`` it covers.
    Every evaluation uses only rows with ``known_at <= as_of``. Weekly selection and
    ``pair_metrics`` both evaluate through this class (one implementation)."""

    def __init__(self, symbol: str, k1h: pd.DataFrame) -> None:
        self.symbol = symbol
        df = k1h.drop_duplicates("open_time").sort_values("open_time", kind="stable")
        self.frame = df.reset_index(drop=True)
        self.opens = _ns(self.frame["open_time"])
        self.known_at = _ns(self.frame["known_at"])
        self._stops: pd.Series | None = None
        if self.frame.empty:
            self.volume_days = pd.DataFrame(
                {"quote_volume": [], "candles": [], "known_at": pd.DatetimeIndex([], tz=UTC)},
                index=pd.DatetimeIndex([], tz=UTC, name="day"),
            )
            self.daily = pd.DataFrame(
                {"high": [], "low": []}, index=pd.DatetimeIndex([], tz=UTC, name="day")
            )
            self.daily_known = np.array([], dtype="int64")
            return
        self.volume_days = daily_quote_volume(self.frame)
        daily = daily_from_hourly(self.frame)  # complete days, for Corwin-Schultz
        day = pd.to_datetime(self.frame["open_time"], utc=True).dt.floor("D")
        last_known = pd.Series(self.known_at, index=pd.DatetimeIndex(day)).groupby(level=0).max()
        self.daily = daily
        # when the day's last candle became known: a day counts only once all of it is known
        self.daily_known = last_known.reindex(pd.DatetimeIndex(daily.index)).to_numpy("int64")

    def has_candle_known_in(self, start: datetime, end: datetime) -> bool:
        """A candle with ``start < known_at <= end``."""
        hi, lo = _ts(end).value, _ts(start).value
        return bool(((self.known_at > lo) & (self.known_at <= hi)).any())

    def _stop_series(self, stops: StopFn) -> pd.Series:
        if self._stops is None:
            s = stops(self.frame)
            self._stops = s[np.isfinite(s.to_numpy(float))]
        return self._stops

    # ---- per-criterion helpers (each metric is computed in exactly one place) ----------

    def volume(self, as_of: datetime, cfg: UniverseConfig) -> float | None:
        return median_daily_quote_volume(self.volume_days, as_of, cfg.volume_window_days)

    def listing_start(self, as_of: datetime, cfg: UniverseConfig) -> pd.Timestamp | None:
        opens = self.opens[self.known_at <= _ts(as_of).value]
        if len(opens) == 0:
            return None
        since = listed_since(
            pd.Series(pd.to_datetime(opens, utc=True)), timedelta(days=cfg.relist_gap_days)
        )
        return pd.Timestamp(since)

    def quality(
        self, as_of: datetime, since: pd.Timestamp, cfg: UniverseConfig
    ) -> tuple[float, float]:
        """Missing share and longest gap (hours) of 1h candles over the last year of the
        current listing, up to the last complete day."""
        end = _day_end(as_of)
        opens = self.opens[self.known_at <= _ts(as_of).value]
        q_start = max(end - pd.Timedelta(days=cfg.quality_window_days), since)
        window = opens[(opens >= q_start.value) & (opens < end.value)]
        rep = gap_report(
            pd.Series(pd.DatetimeIndex(window.view("datetime64[ns]")).tz_localize(UTC)),
            "1h",
            q_start.to_pydatetime(),
            end.to_pydatetime(),
        )
        return float(rep.missing_share), float(rep.max_gap_hours)

    def spread_estimate(self, as_of: datetime, cfg: UniverseConfig) -> float | None:
        """Mean Corwin-Schultz spread over the spread window, from complete known days."""
        end = _day_end(as_of)
        daily = self.daily[self.daily_known <= _ts(as_of).value]
        tail = daily[daily.index >= end - pd.Timedelta(days=cfg.spread_window_days + 1)]
        cs = corwin_schultz(tail)
        cs = cs[(cs.index >= end - pd.Timedelta(days=cfg.spread_window_days)) & (cs.index < end)]
        return float(cs.mean()) if len(cs) else None

    def stop_distance(self, as_of: datetime, cfg: UniverseConfig, stops: StopFn) -> float | None:
        """Median library 1R stop distance of entries known in the stop window."""
        end = _day_end(as_of)
        pooled = self._stop_series(stops)
        idx = pd.DatetimeIndex(pooled.index)  # the series' known_at
        window = (idx > end - pd.Timedelta(days=cfg.stop_window_days)) & (idx <= _ts(as_of))
        pooled = pooled[window]
        return float(pooled.median()) if len(pooled) else None

    # ---- evaluation ---------------------------------------------------------------------

    def evaluate(
        self,
        as_of: datetime,
        cfg: UniverseConfig,
        stops: StopFn,
        captured_spread: float | None,
        *,
        first_failure: bool = True,
    ) -> tuple[PairMetrics, list[str]]:
        """Metrics and failed criteria at ``as_of``, cheapest first: volume, listing age,
        data quality, cost. With ``first_failure`` the first failing (or missing) criterion
        stops the evaluation and its reason alone is returned; later metrics stay None."""
        _ts(as_of)
        source: SpreadSource = "capture" if captured_spread is not None else "corwin_schultz"
        m = PairMetrics(self.symbol, None, None, None, source, None, None, None, None, None)

        def stop_at(criterion: str) -> list[str] | None:
            failed = eligibility(m, cfg, (criterion,))
            return failed if failed and first_failure else None

        # 1. volume
        m = replace(m, median_quote_volume=_f(self.volume(as_of, cfg)))
        if (r := stop_at("volume")) is not None:
            return m, r

        # 2. listing age (restarts after a relisting gap)
        since = self.listing_start(as_of, cfg)
        if since is not None:
            m = replace(m, listed_days=int((_ts(as_of) - since).days))
        if (r := stop_at("listing_age")) is not None:
            return m, r

        # 3. data quality over the last year of the current listing
        if since is not None:
            missing_share, max_gap = self.quality(as_of, since, cfg)
            m = replace(m, missing_share=missing_share, max_gap_hours=max_gap)
        if (r := stop_at("data_quality")) is not None:
            return m, r

        # 4. round-trip cost against the library's median 1R stop distance
        spread = captured_spread
        if spread is None and since is not None:
            spread = self.spread_estimate(as_of, cfg)
        cost = round_trip_cost(spread, cfg) if spread is not None else None
        stop = self.stop_distance(as_of, cfg, stops) if since is not None else None
        m = replace(
            m,
            spread=_f(spread),
            cost=_f(cost),
            stop_distance=stop,
            cost_to_stop=cost / stop if cost is not None and stop else None,
        )
        return m, eligibility(m, cfg)


def pair_metrics(
    symbol: str,
    k1h: pd.DataFrame,
    as_of: datetime,
    cfg: UniverseConfig,
    stops: StopFn,
    captured_spread: float | None = None,
) -> PairMetrics:
    """All eligibility metrics for one pair at ``as_of``; ``None`` where the data is missing.
    ``captured_spread`` (from live book capture) replaces the Corwin-Schultz estimate. The
    same evaluation as weekly selection, with every criterion computed."""
    metrics, _ = PairHistory(symbol, k1h).evaluate(
        as_of, cfg, stops, captured_spread, first_failure=False
    )
    return metrics
