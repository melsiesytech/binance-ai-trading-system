"""Screener bases: one analysed 1h frame per pair and the rows on which it may enter.

``load_bases`` reads the store point in time (only candles known at ``as_of``), adds the
features, the regime and the requested state columns exactly as the Conductor's ``analyse``
does, and marks a row eligible when the pair is selected in the stored universe of the week
containing the candle. ``WARMUP_CANDLES`` hours before ``start`` are loaded for indicator
warm-up and are never eligible. A week without a stored selection makes no row eligible (fail
closed). Research-only state columns (taker flow, calendar windows, captured book and depth,
universe cross-section) are joined only when requested: they cannot be confirmed in Freqtrade,
so specs that read them never reach parity.

``bases_from_frames`` builds bases from in-memory frames with every row eligible (the parity
job and tests); it accepts confirmable state columns only. ``load_frames`` reads those frames
from the store (warm-up included) for the parity job, which hands the same candles to
Freqtrade.

The reference pair (BTC) is analysed without a reference, as ConductorStrategy analyses it
(parity alignment, Task 11): BTC as its own reference would turn its large moves into
``ref_ret_z`` stress that Freqtrade never sees.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from trading_system.features.pipeline import build_features, resample_4h
from trading_system.features.state import build_state
from trading_system.features.state.context import calendar_features
from trading_system.features.state.cross import cross_section
from trading_system.features.state.liquidity import capture_features
from trading_system.features.state.registry import CONFIRMABLE_SCOPES, FEATURES
from trading_system.features.state.volume import taker_features
from trading_system.intelligence.regime.rules import RegimeConfig, classify
from trading_system.research.data.store import ResearchStore
from trading_system.research.universe.select import load_selection

WARMUP_CANDLES = 1000
"""1h candles loaded before ``start``: more than the longest feature warm-up the strategies
read (4h EMA200 = 800 h). State features with longer windows stay NaN until warm, and a NaN
condition never enters (fail closed)."""

REFERENCE_SYMBOL = "BTCUSDT"
_H = timedelta(hours=1)
_OHLCV = ("open", "high", "low", "close", "volume")
_TAKER = ("st_taker_buy_share_1h", "st_taker_buy_share_24")
_CALENDAR = ("st_macro_window", "st_event_window")
_CAPTURE = ("st_cap_spread_bps", "st_cap_depth_usdt")
_UNIVERSE = ("st_xs_mom_rank_168", "st_breadth_h4_ema50", "st_avg_corr_168")
_RESEARCH_ONLY = frozenset((*_TAKER, *_CALENDAR, *_CAPTURE, *_UNIVERSE))
CALENDAR_COLUMNS = frozenset(_CALENDAR)
"""Calendar state columns: they need an events feed, which the screener commands do not
load yet (D-57), so a spec reading them cannot be screened."""
CALENDAR_NEEDS_EVENTS = "calendar features need an events feed (D-57)"


@dataclass
class PairBase:
    """``frame``: the analysed 1h frame (``date`` ascending, unique; index 0..n-1);
    ``eligible[i]``: row i may open a trade (universe week and not warm-up)."""

    symbol: str
    frame: pd.DataFrame
    eligible: np.ndarray

    def __post_init__(self) -> None:
        self.eligible = np.asarray(self.eligible, dtype=bool)
        if len(self.eligible) != len(self.frame):
            raise ValueError(
                f"{self.symbol}: eligible has {len(self.eligible)} rows, frame {len(self.frame)}"
            )


def _aware(moment: datetime, name: str) -> pd.Timestamp:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return pd.Timestamp(moment).tz_convert("UTC")


def _split(columns: Collection[str]) -> tuple[list[str], list[str]]:
    """(confirmable, research-only) state columns; an unknown column raises."""
    confirmable: list[str] = []
    research: list[str] = []
    for column in dict.fromkeys(columns):
        feature = FEATURES.get(column)
        if feature is None:
            raise ValueError(f"unknown state feature: {column}")
        if feature.scope in CONFIRMABLE_SCOPES:
            confirmable.append(column)
        elif column in _RESEARCH_ONLY:
            research.append(column)
        else:  # pragma: no cover - a new research-only feature must be wired here first
            raise ValueError(f"state feature {column} has no screener source")
    return confirmable, research


def _check_dates(df: pd.DataFrame, name: str) -> None:
    dates = pd.DatetimeIndex(df["date"])
    if len(dates) > 1 and not (np.diff(dates.asi8) > 0).all():
        raise ValueError(f"{name}: dates must be strictly ascending (sorted, no duplicates)")


def _analysed(
    df_1h: pd.DataFrame, reference: pd.DataFrame | None, cfg: RegimeConfig, state: list[str]
) -> pd.DataFrame:
    """Features, regime and confirmable state columns: what ``pipeline.analyse`` computes
    before the strategies' signals."""
    out = classify(build_features(df_1h, resample_4h(df_1h), reference), cfg)
    if state:
        values = build_state(df_1h, reference_1h=reference, columns=state)
        for column in state:
            out[column] = values[column].to_numpy()
    return out.reset_index(drop=True)


def bases_from_frames(
    frames: Mapping[str, pd.DataFrame],
    regime_cfg: RegimeConfig,
    state_columns: Collection[str],
    reference: str | None = "BTC/USDT",
) -> dict[str, PairBase]:
    """Bases from 1h frames (``date``, OHLCV) keyed by pair; every row is eligible.
    ``reference`` names the frame used as the BTC reference (None: no reference)."""
    confirmable, research = _split(state_columns)
    if research:
        raise ValueError(f"research-only state columns {research} need load_bases")
    ref: pd.DataFrame | None = None
    if reference is not None:
        if reference not in frames:
            raise ValueError(f"reference frame {reference} missing")
        ref = frames[reference]
    out: dict[str, PairBase] = {}
    for pair, df in frames.items():
        _check_dates(df, pair)
        own_ref = None if pair == reference else ref
        frame = _analysed(df.reset_index(drop=True), own_ref, regime_cfg, confirmable)
        out[pair] = PairBase(pair, frame, np.ones(len(frame), dtype=bool))
    return out


def _ohlcv(group: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(
        {"date": pd.to_datetime(group["open_time"], utc=True).astype("datetime64[ns, UTC]")}
    )
    for column in (*_OHLCV, "quote_volume", "taker_buy_base"):
        df[column] = group[column].to_numpy(dtype=float)
    return df.sort_values("date").reset_index(drop=True)


def _mondays(dates: pd.Series) -> pd.Series:
    day = dates.dt.normalize()
    return day - pd.to_timedelta(day.dt.day_of_week, unit="D")


def _members(
    store: ResearchStore, dates: pd.Series, symbol: str, cache: dict[date, set[str]]
) -> np.ndarray:
    """Per row: ``symbol`` is selected in the stored universe of the row's week."""
    mondays = _mondays(dates)
    selected = {}
    for monday in mondays.unique():
        week = pd.Timestamp(monday).date()
        if week not in cache:
            sel = load_selection(store, week)
            cache[week] = set() if sel is None else set(sel.selected)
        selected[monday] = symbol in cache[week]
    return np.asarray(mondays.map(selected).to_numpy(dtype=bool))


def _capture(
    store: ResearchStore, symbol: str, first: pd.Timestamp, end: pd.Timestamp, as_of: datetime
) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = store.connect(as_of, ["capture_book", "capture_depth"])
    queries = {
        "capture_book": ("minute, known_at, spread_bps_mean", ["spread_bps_mean"]),
        "capture_depth": (
            "minute, known_at, bid_depth_0_5pct_usdt, ask_depth_0_5pct_usdt",
            ["bid_depth_0_5pct_usdt", "ask_depth_0_5pct_usdt"],
        ),
    }
    out: list[pd.DataFrame] = []
    try:
        for view, (select, values) in queries.items():
            try:
                frame: pd.DataFrame = (
                    con.execute(
                        f"SELECT {select} FROM {view} "  # noqa: S608 - fixed names
                        "WHERE symbol = ? AND minute >= ? AND minute < ? ORDER BY minute",
                        [symbol, first.to_pydatetime(), end.to_pydatetime()],
                    )
                    .to_arrow_table()
                    .to_pandas()
                )
            except duckdb.CatalogException:  # no capture data stored: NaN columns
                frame = pd.DataFrame({c: [] for c in ["minute", "known_at", *values]})
            out.append(frame)
    finally:
        con.close()
    return out[0], out[1]


def load_bases(
    store: ResearchStore,
    symbols: Sequence[str],
    start: datetime,
    end: datetime,
    as_of: datetime,
    regime_cfg: RegimeConfig,
    state_columns: Collection[str],
    *,
    events: pd.DataFrame | None = None,
) -> dict[str, PairBase]:
    """Bases of ``symbols`` (store names, e.g. ``ETHUSDT``) for ``[start, end)``, from 1h
    candles known at ``as_of``; ``BTCUSDT`` is the reference. A symbol without candles is
    left out. ``events`` (``known_at``, ``starts_at``, ``category``) feeds the calendar
    columns and is required when they are requested."""
    t0, t1 = _aware(start, "start"), _aware(end, "end")
    known = _aware(as_of, "as_of")
    if t0 >= t1:
        raise ValueError(f"start {t0} must be before end {t1}")
    if known <= t0:
        raise ValueError(f"as_of {known} must be after start {t0}: nothing would be known")
    confirmable, research = _split(state_columns)
    if any(c in research for c in _CALENDAR) and events is None:
        calendar = sorted(c for c in research if c in CALENDAR_COLUMNS)
        raise ValueError(f"{CALENDAR_NEEDS_EVENTS}: {', '.join(calendar)}")
    first = t0 - WARMUP_CANDLES * _H
    names = list(dict.fromkeys(symbols))
    wanted = names if REFERENCE_SYMBOL in names else [*names, REFERENCE_SYMBOL]
    klines = store.klines("1h", wanted, first.to_pydatetime(), t1.to_pydatetime(), as_of)
    raw = {str(s): _ohlcv(g) for s, g in klines.groupby("symbol", sort=True)}
    reference = raw.get(REFERENCE_SYMBOL)
    present = [s for s in names if s in raw]

    cache: dict[date, set[str]] = {}
    members = {s: _members(store, raw[s]["date"], s, cache) for s in present}
    extra: dict[str, dict[str, np.ndarray]] = {s: {} for s in present}
    if any(c in research for c in _UNIVERSE):
        panel = {s: build_state(raw[s], columns=["st_ret_1", "st_ret_168"]) for s in present}
        rows = pd.concat(
            [pd.DataFrame({"date": raw[s]["date"][members[s]], "symbol": s}) for s in present],
            ignore_index=True,
        )
        for s, frame in cross_section(panel, rows).items():
            extra[s] |= {c: frame[c].to_numpy() for c in _UNIVERSE if c in research}
    if any(c in research for c in _CALENDAR):
        calendar = cast(pd.DataFrame, events)  # checked above
        ev = calendar[pd.to_datetime(calendar["known_at"], utc=True) <= known]
        for s in present:
            cal = calendar_features(raw[s], ev)
            extra[s] |= {c: cal[c].to_numpy() for c in _CALENDAR if c in research}
    for s in present:
        if any(c in research for c in _TAKER):
            taker = taker_features(raw[s])
            extra[s] |= {c: taker[c].to_numpy() for c in _TAKER if c in research}
        if any(c in research for c in _CAPTURE):
            book, depth = _capture(store, s, first, t1, as_of)
            cap = capture_features(raw[s], book, depth)
            extra[s] |= {c: cap[c].to_numpy() for c in _CAPTURE if c in research}

    out: dict[str, PairBase] = {}
    for s in present:
        own_ref = None if s == REFERENCE_SYMBOL else reference
        frame = _analysed(raw[s], own_ref, regime_cfg, confirmable)
        for column in research:
            frame[column] = extra[s][column]
        eligible = members[s] & (raw[s]["date"] >= t0).to_numpy()
        out[s] = PairBase(s, frame, eligible)
    return out


def load_frames(
    store: ResearchStore, pairs: Sequence[str], start: datetime, end: datetime
) -> dict[str, pd.DataFrame]:
    """1h frames (``date``, OHLCV) of ``pairs`` (``BTC/USDT`` form) for
    ``[start − WARMUP_CANDLES h, end)``, from candles known at ``end``; keyed by pair in the
    given order. A pair without candles is left out. Nothing is filled in: a missing candle
    stays missing."""
    t0, t1 = _aware(start, "start"), _aware(end, "end")
    if t0 >= t1:
        raise ValueError(f"start {t0} must be before end {t1}")
    first = t0 - WARMUP_CANDLES * _H
    symbols = {pair.replace("/", ""): pair for pair in dict.fromkeys(pairs)}
    klines = store.klines("1h", list(symbols), first.to_pydatetime(), t1.to_pydatetime(), end)
    raw = {str(s): g for s, g in klines.groupby("symbol", sort=False)}
    out: dict[str, pd.DataFrame] = {}
    for symbol, pair in symbols.items():
        if symbol in raw:
            out[pair] = _ohlcv(raw[symbol])[["date", *_OHLCV]]
    return out
