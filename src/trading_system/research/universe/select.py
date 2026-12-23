"""Weekly point-in-time universe selection (spec 6.1 "Universe eligibility", "Universe history").

Each week (Monday 00:00 UTC) the candidates are the store's 1h symbols with a candle known in
the 7 days before ``as_of``. Each candidate is checked in a fixed order, cheapest first:
volume -> listing age -> data quality -> cost. A pair that fails a step is not evaluated
further and its later metrics stay null; missing inputs fail closed as ``insufficient_data``.
The eligible pairs are ranked by median daily quote volume (ties by symbol) and the top
``size`` are selected; the list is never padded with ineligible pairs.

Live weeks also exclude pairs that exchangeInfo does not report as ``TRADING`` and pairs named
in a delisting or monitoring-tag notice within ``notice_lookback_days``. Past weeks have no
such history (a stated limitation, flagged on every row by ``monitoring_tag_known``).

Each selection is stored once as ``universe/week=<YYYY-MM-DD>/data.parquet``; every row has
``known_at`` = the selection's ``as_of``. A stored week is never rewritten: recomputing it
must give the same sha256 or ``UniverseError("past universe changed")`` is raised.

Rules the spec leaves open (recorded in D-48 and D-52):
- Exclusions (not trading, notice) are checked before the metrics, whose fields then stay null.
- Each criterion is computed and decided by ``metrics.PairHistory`` / ``metrics.eligibility``
  (one implementation, shared with ``pair_metrics``). The library's stop distances are computed
  once per pair over its whole stored history and sliced by ``as_of``; they are causal.
- Captured spread: the median of the pair's ``spread_bps_mean`` minutes / 10^4 in the 7 days
  before ``as_of``, used when complete capture minutes cover at least 80% of those 7 days
  and the pair's own book minutes cover at least 80% of them (else Corwin-Schultz).
- Backfill skips stored weeks (``load_selection`` still verifies them); ``verify`` recomputes
  them and reports mismatches without rewriting. ``archive_ready`` guards a live selection:
  every candidate needs a candle on the last complete day and that day's archive file ingested,
  or at least 95% of them once the week is more than 24 h old (the stragglers are reported).
- The sha256 covers the decisions and the metrics rounded to 10 significant digits
  (UNIVERSE_CODE_VERSION 9.1), so float noise between platforms does not change it.
- The CLI selects the current week live at ``as_of`` = Monday 00:00 UTC by default; backfill
  stops before the current week, so a past (non-live) selection never collides with it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from trading_system.domain.events import SystemEvent
from trading_system.intelligence.fundamentals import announcements
from trading_system.persistence.ledger import Ledger
from trading_system.research.config import UniverseConfig
from trading_system.research.data.archive import ArchiveFile
from trading_system.research.data.fetch import Fetch
from trading_system.research.data.store import ResearchStore
from trading_system.research.data.sync import Manifest
from trading_system.research.universe.metrics import PairHistory, PairMetrics, StopFn

UNIVERSE_CODE_VERSION = "9.1"
EXCHANGE_INFO_URL = "https://data-api.binance.vision/api/v3/exchangeInfo?permissions=SPOT"
CANDIDATE_WINDOW = timedelta(days=7)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
CAPTURE_WINDOW = timedelta(days=7)
CAPTURE_MIN_COVERAGE = 0.8
ARCHIVE_LATE_AFTER = timedelta(hours=24)
ARCHIVE_QUORUM = 0.95
EVENT_KIND = "research.universe.selected"
CRITERIA = (
    "not_trading",
    "notice",
    "insufficient_data",
    "volume",
    "listing_age",
    "data_quality",
    "cost",
    "rank",
)
PROVISIONAL_NOTICE = (
    "Eligibility values (config/research/data.yaml, spec 6.1) are provisional and reported "
    "every week. The universe is research data; it never changes the trading allowlist."
)
MONITORING_LIMITATION = (
    "Past week: Binance monitoring-tag and delisting-notice history and the exchange's trading "
    "status are not available before live selection started, so they were not applied "
    "(stated limitation of past universes)."
)
_META_KEY = b"trading_system.universe"


class UniverseError(RuntimeError):
    """A universe could not be selected, stored or published (fail closed)."""


def _utc(moment: datetime, name: str = "as_of") -> datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return moment.astimezone(UTC)


def week_start(t: datetime) -> datetime:
    """Monday 00:00 UTC at or before ``t``."""
    u = _utc(t, "t")
    day = datetime(u.year, u.month, u.day, tzinfo=UTC)
    return day - timedelta(days=day.weekday())


def _midnight(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


def pair_name(symbol: str) -> str:
    """``BTCUSDT`` -> ``BTC/USDT``."""
    if not symbol.endswith("USDT") or len(symbol) <= 4:
        raise ValueError(f"not a USDT symbol: {symbol!r}")
    return f"{symbol[:-4]}/USDT"


@dataclass(frozen=True)
class UniverseRow:
    week: date
    as_of: datetime
    known_at: datetime
    symbol: str
    selected: bool
    rank: int | None
    reasons: list[str]
    metrics: PairMetrics
    notice: str | None
    monitoring_tag_known: bool


@dataclass(frozen=True)
class UniverseSelection:
    week: date
    as_of: datetime
    rows: list[UniverseRow]
    selected: list[str]
    live: bool
    code_version: str
    sha256: str


@dataclass(frozen=True)
class LiveInputs:
    trading: frozenset[str]
    notices: Mapping[str, str]


# ---- live inputs -------------------------------------------------------------------------


def fetch_live_inputs(
    fetch: Fetch,
    announcements_fetch: Callable[[], Mapping[str, Any]],
    candidates: Sequence[str],
    now: datetime,
    lookback: timedelta,
) -> LiveInputs:
    """Trading status from exchangeInfo and the delisting / monitoring-tag notices of the last
    ``lookback`` that name a candidate. Any fetch or parse failure raises ``UniverseError``:
    a live universe is never selected on missing inputs."""
    at = _utc(now, "now")
    try:
        info = json.loads(fetch(EXCHANGE_INFO_URL))
        symbols = info["symbols"]
        if not isinstance(symbols, list) or not symbols:
            raise ValueError("exchangeInfo lists no symbols")
        trading = frozenset(str(s["symbol"]) for s in symbols if s["status"] == "TRADING")
    except Exception as exc:  # any failure is fatal for a live week
        raise UniverseError(f"exchangeInfo failed: {type(exc).__name__}: {exc}") from exc
    by_asset = {pair_name(s).split("/")[0]: s for s in candidates}
    try:
        observations = announcements.parse_announcements(
            announcements_fetch(), [pair_name(s) for s in candidates]
        )
    except Exception as exc:
        raise UniverseError(f"announcements failed: {type(exc).__name__}: {exc}") from exc
    notices: dict[str, str] = {}
    for o in sorted(observations, key=lambda o: (o.known_at, o.source)):
        if o.asset in by_asset and at - lookback <= o.known_at <= at:
            notices[by_asset[o.asset]] = o.detail
    return LiveInputs(trading=trading, notices=notices)


# ---- per-pair evaluation ------------------------------------------------------------------


@dataclass(frozen=True)
class _Evaluation:
    symbol: str
    metrics: PairMetrics
    reasons: list[str]
    notice: str | None


def _evaluate(
    hist: PairHistory,
    as_of: datetime,
    cfg: UniverseConfig,
    stops: StopFn,
    captured: Mapping[str, float],
    live: LiveInputs | None,
) -> _Evaluation:
    notice = live.notices.get(hist.symbol) if live is not None else None
    if live is not None:
        excluded = []
        if hist.symbol not in live.trading:
            excluded.append("not_trading")
        if notice is not None:
            excluded.append("notice")
        if excluded:
            empty = PairMetrics(
                hist.symbol, None, None, None, "corwin_schultz", None, None, None, None, None
            )
            return _Evaluation(hist.symbol, empty, excluded, notice)
    metrics, reasons = hist.evaluate(as_of, cfg, stops, captured.get(hist.symbol))  # first failure
    return _Evaluation(hist.symbol, metrics, reasons, notice)


def _captured_spreads(store: ResearchStore, as_of: datetime) -> dict[str, float]:
    """Median captured spread per symbol over the 7 days before ``as_of``, if complete capture
    minutes cover at least 80% of them, and only for symbols whose own book minutes cover at
    least 80% of the window; any other symbol falls back to Corwin-Schultz."""
    if not (store.root / "capture" / "minutes").is_dir():
        return {}
    start = as_of - CAPTURE_WINDOW
    con = store.connect(as_of, ["capture_minutes", "capture_book"])
    try:
        (covered,) = cast(
            tuple[int],
            con.execute(
                "SELECT count(DISTINCT minute) FROM capture_minutes "
                "WHERE complete AND minute >= ? AND minute < ?",
                [start, as_of],
            ).fetchone(),
        )
        needed = CAPTURE_MIN_COVERAGE * CAPTURE_WINDOW.total_seconds() / 60
        if covered < needed:
            return {}
        rows = con.execute(
            "SELECT symbol, median(spread_bps_mean) FROM capture_book "
            "WHERE minute >= ? AND minute < ? GROUP BY symbol "
            "HAVING count(DISTINCT minute) >= ?",  # the pair's own coverage, not just the run's
            [start, as_of, needed],
        ).fetchall()
    except duckdb.CatalogException:  # a capture dataset without files
        return {}
    finally:
        con.close()
    return {
        str(s).replace("/", "").upper(): float(v) / 1e4
        for s, v in rows
        if v is not None and math.isfinite(float(v))
    }


def _load(store: ResearchStore, symbol: str, as_of: datetime) -> pd.DataFrame:
    """The symbol's whole 1h history known at ``as_of``. Reads only its own files: one view
    over the full archive (about 40,000 files) needs more memory than a small Docker machine
    has, and takes seconds for every symbol."""
    return store.klines("1h", [symbol], _EPOCH, as_of, as_of)


def _known_opens(store: ResearchStore, symbol: str, since: datetime, at: datetime) -> pd.Series:
    """Open times of the symbol's 1h candles with ``since < known_at <= at``, read from the
    months that can hold them, one file at a time."""
    lo, hi = _month(since - timedelta(hours=1)), _month(at)
    frames = [
        df
        for m in store.months("1h", symbol)
        if lo <= m <= hi and (df := store.read_month("1h", symbol, m)) is not None
    ]
    if not frames:
        return pd.Series([], dtype="datetime64[us, UTC]")
    df = pd.concat(frames, ignore_index=True)
    known = pd.to_datetime(df["known_at"], utc=True)
    return pd.to_datetime(df["open_time"], utc=True)[(known > since) & (known <= at)]


def _month(moment: datetime) -> str:
    return f"{moment.year:04d}-{moment.month:02d}"


def _maybe_candidates(store: ResearchStore, first: datetime, last: datetime) -> list[str]:
    """Symbols with a stored month that can hold a candle known in ``(first - 7 d, last]``."""
    lo = _month(first - CANDIDATE_WINDOW - timedelta(hours=1))
    hi = _month(last)
    return [s for s in store.symbols("1h") if any(lo <= m <= hi for m in store.months("1h", s))]


def candidates(store: ResearchStore, as_of: datetime) -> list[str]:
    """Store symbols with a 1h candle known in the 7 days before ``as_of``."""
    at = _utc(as_of)
    since = at - CANDIDATE_WINDOW
    return [
        s for s in _maybe_candidates(store, at, at) if len(_known_opens(store, s, since, at)) > 0
    ]


@dataclass(frozen=True)
class ArchiveReadiness:
    """Whether the archive holds the last complete UTC day before a live selection.
    ``missing`` lists the candidates without that whole day (the stragglers)."""

    ready: bool
    day: date
    candidates: int
    missing: list[str]


def archive_ready(
    store: ResearchStore, as_of: datetime, now: datetime | None = None
) -> ArchiveReadiness:
    """Ready when, for every candidate (symbols with a 1h candle known in the 7 days before
    ``as_of``), at least one 1h candle known by ``as_of`` falls on the last complete UTC day
    (Sunday for a Monday) and that day's archive file (its daily file or the monthly file
    covering it) is ingested in the manifest. Missing hours inside an ingested day are the
    data-quality rule's job (D-48), not readiness. Once ``now`` is more than
    ARCHIVE_LATE_AFTER past the week's start, at least ARCHIVE_QUORUM of the candidates is
    enough; the rest are listed in ``missing``
    and in the week's report. No candidates: not ready."""
    at = _utc(as_of)
    clock = _utc(now, "now") if now is not None else at
    end = datetime(at.year, at.month, at.day, tzinfo=UTC)
    day = end - timedelta(days=1)
    names = candidates(store, at)
    if not names:
        return ArchiveReadiness(False, day.date(), 0, [])

    def has_day(symbol: str) -> bool:
        opens = _known_opens(store, symbol, day, at)
        return bool(((opens >= day) & (opens < end)).any())

    with_candle = {s for s in names if has_day(s)}
    manifest = Manifest(store.root)
    day_s, month_s = day.date().isoformat(), day.strftime("%Y-%m")

    def ingested(symbol: str) -> bool:
        files = (
            ArchiveFile(symbol, "1h", "daily", day_s),
            ArchiveFile(symbol, "1h", "monthly", month_s),
        )
        return any(manifest.ingested(f.url) is not None for f in files)

    ready_names = {s for s in with_candle if ingested(s)}
    missing = [s for s in names if s not in ready_names]
    late = clock - week_start(at) > ARCHIVE_LATE_AFTER
    quorum = (len(names) - len(missing)) / len(names) >= ARCHIVE_QUORUM
    return ArchiveReadiness(not missing or (late and quorum), day.date(), len(names), missing)


# ---- assembling and hashing ---------------------------------------------------------------


def _rounded(value: Any) -> Any:
    """Floats as text with 10 significant digits, so float noise never changes the hash."""
    return format(value, ".10g") if isinstance(value, float) else value


def _hashed_row(r: UniverseRow) -> dict[str, Any]:
    return {
        "symbol": r.symbol,
        "selected": r.selected,
        "rank": r.rank,
        "reasons": list(r.reasons),
        "notice": r.notice,
        "monitoring_tag_known": r.monitoring_tag_known,
        "metrics": {k: _rounded(v) for k, v in asdict(r.metrics).items()},
    }


def _sha256(rows: Sequence[UniverseRow]) -> str:
    """sha256 of the decisions (symbol, selected, rank, reasons, notice) and the metrics
    rounded to 10 significant digits, with the code version."""
    body = json.dumps(
        {
            "code_version": UNIVERSE_CODE_VERSION,
            "weeks": sorted({r.week.isoformat() for r in rows}),
            "as_of": sorted({r.as_of.isoformat() for r in rows}),
            "rows": [_hashed_row(r) for r in rows],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(body.encode()).hexdigest()


def _assemble(
    as_of: datetime, evaluations: Sequence[_Evaluation], cfg: UniverseConfig, live: bool
) -> UniverseSelection:
    week = week_start(as_of).date()
    eligible = sorted(
        (e for e in evaluations if not e.reasons),
        key=lambda e: (-(e.metrics.median_quote_volume or 0.0), e.symbol),
    )
    rank = {e.symbol: i + 1 for i, e in enumerate(eligible)}
    rows = []
    for e in sorted(evaluations, key=lambda e: e.symbol):
        r = rank.get(e.symbol)
        selected = r is not None and r <= cfg.size
        reasons = list(e.reasons) if e.reasons else ([] if selected else ["rank"])
        rows.append(
            UniverseRow(
                week=week,
                as_of=as_of,
                known_at=as_of,
                symbol=e.symbol,
                selected=selected,
                rank=r,
                reasons=reasons,
                metrics=e.metrics,
                notice=e.notice,
                monitoring_tag_known=live,
            )
        )
    return UniverseSelection(
        week=week,
        as_of=as_of,
        rows=rows,
        selected=[e.symbol for e in eligible[: cfg.size]],
        live=live,
        code_version=UNIVERSE_CODE_VERSION,
        sha256=_sha256(rows),
    )


def select_universe(
    store: ResearchStore,
    as_of: datetime,
    cfg: UniverseConfig,
    stops: StopFn,
    live: LiveInputs | None = None,
) -> UniverseSelection:
    """The universe at ``as_of`` from data known then; ``live`` adds the trading-status and
    notice exclusions of a live week."""
    at = _utc(as_of)
    captured = _captured_spreads(store, at)
    evaluations = []
    for s in _maybe_candidates(store, at, at):
        hist = PairHistory(s, _load(store, s, at))
        if hist.has_candle_known_in(at - CANDIDATE_WINDOW, at):
            evaluations.append(_evaluate(hist, at, cfg, stops, captured, live))
    return _assemble(at, evaluations, cfg, live is not None)


def _mondays(start: date, end: date) -> list[datetime]:
    first = start + timedelta(days=(7 - start.weekday()) % 7)
    if first > end:
        return []
    return [_midnight(first + timedelta(days=7 * i)) for i in range((end - first).days // 7 + 1)]


def weeks_in_range(start: date, end: date) -> list[date]:
    """The Mondays in ``[start, end]``."""
    return [m.date() for m in _mondays(start, end)]


def stored_weeks(store: ResearchStore, start: date, end: date) -> list[date]:
    """The Mondays in ``[start, end]`` that have a stored selection."""
    return [w for w in weeks_in_range(start, end) if _path(store, w).is_file()]


def _compute(
    store: ResearchStore, cfg: UniverseConfig, stops: StopFn, moments: Sequence[datetime]
) -> dict[datetime, UniverseSelection]:
    """Past (non-live) selections at ``moments``. Each pair's history is loaded once and its
    stop distances computed once; nothing is saved."""
    if not moments:
        return {}
    captured = {m: _captured_spreads(store, m) for m in moments}
    per_week: dict[datetime, list[_Evaluation]] = {m: [] for m in moments}
    for s in _maybe_candidates(store, moments[0], moments[-1]):
        hist = PairHistory(s, _load(store, s, moments[-1]))
        for m in moments:
            if hist.has_candle_known_in(m - CANDIDATE_WINDOW, m):
                per_week[m].append(_evaluate(hist, m, cfg, stops, captured[m], None))
    return {m: _assemble(m, per_week[m], cfg, live=False) for m in moments}


def backfill(
    store: ResearchStore, cfg: UniverseConfig, stops: StopFn, start: date, end: date
) -> list[UniverseSelection]:
    """Past (non-live) selections for every Monday in ``[start, end]``, saved week by week.
    A week that is already stored is kept as it is and not recomputed (``load_selection``
    still verifies its sha256 and code version); ``verify`` recomputes stored weeks."""
    moments = _mondays(start, end)
    stored = {m: load_selection(store, m.date()) for m in moments}
    computed = _compute(store, cfg, stops, [m for m in moments if stored[m] is None])
    out = []
    for m in moments:
        sel = stored[m]
        if sel is None:
            sel = computed[m]
            save_selection(store, sel)
        out.append(sel)
    return out


@dataclass(frozen=True)
class WeekMismatch:
    """A stored week that no longer reproduces. ``stored_sha256`` is None when the stored
    file itself does not verify."""

    week: date
    stored_sha256: str | None
    recomputed_sha256: str


def verify(
    store: ResearchStore, cfg: UniverseConfig, stops: StopFn, start: date, end: date
) -> list[WeekMismatch]:
    """Recompute every stored past week in ``[start, end]`` and list the ones whose sha256
    differs. Nothing is written. Live weeks cannot be recomputed (their inputs were fetched
    then) and weeks that are not stored are ignored."""
    stored: dict[datetime, str | None] = {}
    for m in _mondays(start, end):
        try:
            sel = load_selection(store, m.date())
        except UniverseError:
            stored[m] = None
            continue
        if sel is not None and not sel.live:
            stored[m] = sel.sha256
    computed = _compute(store, cfg, stops, list(stored))
    return [
        WeekMismatch(m.date(), sha, computed[m].sha256)
        for m, sha in stored.items()
        if sha != computed[m].sha256
    ]


# ---- storage --------------------------------------------------------------------------

_METRIC_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("median_quote_volume", pa.float64()),
    ("listed_days", pa.int64()),
    ("spread", pa.float64()),
    ("spread_source", pa.string()),
    ("cost", pa.float64()),
    ("stop_distance", pa.float64()),
    ("cost_to_stop", pa.float64()),
    ("missing_share", pa.float64()),
    ("max_gap_hours", pa.float64()),
)
_SCHEMA = pa.schema(
    [
        ("as_of", pa.timestamp("us", tz="UTC")),
        ("known_at", pa.timestamp("us", tz="UTC")),
        ("symbol", pa.string()),
        ("selected", pa.bool_()),
        ("rank", pa.int64()),
        ("reasons", pa.list_(pa.string())),
        ("notice", pa.string()),
        ("monitoring_tag_known", pa.bool_()),
        *_METRIC_FIELDS,
        ("live", pa.bool_()),
        ("code_version", pa.string()),
        ("sha256", pa.string()),
    ]
)


def _path(store: ResearchStore, week: date) -> Path:
    return store.root / "universe" / f"week={week.isoformat()}" / "data.parquet"


def _atomic_write(path: Path, write: Callable[[Path], object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp-{os.getpid()}-{path.name}"
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _table(sel: UniverseSelection) -> pa.Table:
    records = []
    for r in sel.rows:
        rec: dict[str, Any] = {
            "as_of": r.as_of,
            "known_at": r.known_at,
            "symbol": r.symbol,
            "selected": r.selected,
            "rank": r.rank,
            "reasons": list(r.reasons),
            "notice": r.notice,
            "monitoring_tag_known": r.monitoring_tag_known,
            "live": sel.live,
            "code_version": sel.code_version,
            "sha256": sel.sha256,
        }
        rec.update({name: getattr(r.metrics, name) for name, _ in _METRIC_FIELDS})
        records.append(rec)
    meta = {
        "week": sel.week.isoformat(),
        "as_of": sel.as_of.isoformat(),
        "live": sel.live,
        "code_version": sel.code_version,
        "sha256": sel.sha256,
        "selected": sel.selected,
    }
    schema = _SCHEMA.with_metadata({_META_KEY: json.dumps(meta, sort_keys=True).encode()})
    return pa.Table.from_pylist(records, schema=schema)


def save_selection(store: ResearchStore, sel: UniverseSelection) -> Path:
    """Write the week once. The same sha256 again is a no-op; a different one raises. An empty
    live selection is never saved (it means the inputs were incomplete)."""
    if sel.live and not sel.selected:
        raise UniverseError(f"empty live selection for week {sel.week}; not saved")
    path = _path(store, sel.week)
    existing = load_selection(store, sel.week)
    if existing is not None:
        if existing.sha256 == sel.sha256:
            return path
        raise UniverseError(
            f"past universe changed: week {sel.week} stored sha256 {existing.sha256}, "
            f"recomputed {sel.sha256}"
        )
    table = _table(sel)
    _atomic_write(path, lambda tmp: pq.write_table(table, tmp))
    return path


def load_selection(store: ResearchStore, week: date) -> UniverseSelection | None:
    """The stored selection of ``week`` (its Monday), verified against its sha256."""
    path = _path(store, week)
    if not path.is_file():
        return None
    table = pq.read_table(path)
    try:
        meta = json.loads((table.schema.metadata or {})[_META_KEY])
    except (KeyError, ValueError) as exc:
        raise UniverseError(f"stored universe for week {week} has no metadata: {path}") from exc
    as_of = datetime.fromisoformat(meta["as_of"]).astimezone(UTC)
    rows = []
    for rec in table.to_pylist():
        metrics = PairMetrics(
            symbol=rec["symbol"], **{name: rec[name] for name, _ in _METRIC_FIELDS}
        )
        rows.append(
            UniverseRow(
                week=week,
                as_of=rec["as_of"].astimezone(UTC),
                known_at=rec["known_at"].astimezone(UTC),
                symbol=rec["symbol"],
                selected=rec["selected"],
                rank=rec["rank"],
                reasons=list(rec["reasons"]),
                metrics=metrics,
                notice=rec["notice"],
                monitoring_tag_known=rec["monitoring_tag_known"],
            )
        )
    sel = UniverseSelection(
        week=date.fromisoformat(meta["week"]),
        as_of=as_of,
        rows=rows,
        selected=list(meta["selected"]),
        live=bool(meta["live"]),
        code_version=meta["code_version"],
        sha256=meta["sha256"],
    )
    if sel.week != week or _sha256(rows) != sel.sha256 or sel.code_version != UNIVERSE_CODE_VERSION:
        raise UniverseError(f"stored universe for week {week} does not verify: {path}")
    return sel


def publish_current(store: ResearchStore, sel: UniverseSelection) -> Path:
    """``universe/current.json`` for the capture sidecar, written atomically. Only a live
    selection is published: a past week never becomes the current universe."""
    if not sel.live:
        raise UniverseError(f"week {sel.week} is not a live selection; not published")
    if not sel.selected:
        raise UniverseError(f"empty live selection for week {sel.week}; not published")
    path = store.root / "universe" / "current.json"
    body = json.dumps(
        {
            "week": sel.week.isoformat(),
            "pairs": [pair_name(s) for s in sel.selected],
            "sha256": sel.sha256,
        },
        indent=2,
    )
    _atomic_write(path, lambda tmp: tmp.write_text(body + "\n", encoding="utf-8"))
    return path


def universe_members(store: ResearchStore) -> list[str]:
    """Every symbol selected in any stored week."""
    con = store.connect(datetime.now(UTC), ["universe"])
    try:
        rows = con.execute("SELECT DISTINCT symbol FROM universe WHERE selected").fetchall()
    except duckdb.CatalogException:  # no stored universe yet
        return []
    finally:
        con.close()
    return sorted(str(s) for (s,) in rows)


def record_selection(ledger: Ledger, sel: UniverseSelection, now: datetime) -> None:
    ledger.record(
        SystemEvent(
            recorded_at=now,
            kind=EVENT_KIND,
            payload={
                "week": sel.week.isoformat(),
                "sha256": sel.sha256,
                "selected": list(sel.selected),
                "live": sel.live,
            },
        )
    )
