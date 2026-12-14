"""Live book capture (Phase 9): per-minute bookTicker summaries and one depth-20 snapshot a
minute for the universe pairs, from Binance's PUBLIC market-data stream (no API keys).

Minutes are assigned by receipt time. A minute is complete when every non-silent subscribed
pair has at least one bookTicker update and one depth snapshot in it, and at least half of the
universe is non-silent. A pair with no bookTicker message for ``SILENT_AFTER`` consecutive
minutes while other pairs stream is "silent" (halted, delisted, or a stream Binance accepts
but never feeds): it leaves ``expected`` until it sends again, and is reported.
Nothing is ever forward-filled: a minute without messages (a dropped connection,
Binance's 24-hour disconnect) has no rows and is incomplete. Files are written atomically
(dot-prefixed temp, then ``os.replace``) and are never rewritten. Every row carries
``known_at``: book and minutes rows the minute's end, depth rows their receipt time.

This module must not import ``trading_system.research``: it reads the universe from the plain
file ``<root>/universe/current.json`` and falls back to the trading allowlist (read-only)."""

from __future__ import annotations

import io
import json
import math
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import structlog

from trading_system.ops.alerts import CheckState
from trading_system.ops.config import OpsConfig
from trading_system.ops.disk import BudgetExceeded, prune_dated, require_room

_log = structlog.get_logger("ops.capture")

STREAM_URL = "wss://data-stream.binance.vision/stream?streams="
IDLE_SECONDS = 5  # the source yields None at most this long after the last message
CLOSE_GRACE = timedelta(seconds=2)  # a minute closes this long after it ends
DEPTH_BAND = 0.005  # depth within 0.5% of the mid
BACKOFF_START = 1.0
BACKOFF_MAX = 60.0
PAIRS_EVERY = timedelta(minutes=1)
STATUS_DAYS = 31
SILENT_AFTER = timedelta(minutes=10)
WATCHDOG = timedelta(seconds=60)  # reconnect when an open connection delivers no data
_MIN = timedelta(minutes=1)
_PAIR = re.compile(r"^[A-Z0-9]+/USDT$")

MessageSource = Callable[[Sequence[str]], Iterator[Mapping[str, Any] | None]]

BOOK_COLUMNS = (
    "minute",
    "symbol",
    "updates",
    "bid",
    "ask",
    "bid_qty",
    "ask_qty",
    "spread_bps_last",
    "spread_bps_mean",
    "spread_bps_max",
    "known_at",
)
DEPTH_COLUMNS = (
    "minute",
    "symbol",
    "received_at",
    "last_update_id",
    "bids",
    "asks",
    "bid_depth_0_5pct_usdt",
    "ask_depth_0_5pct_usdt",
    "known_at",
)
MINUTE_COLUMNS = (
    "minute",
    "expected",
    "book_pairs",
    "depth_pairs",
    "complete",
    "known_at",
    "silent",
)


def _symbol(pair: str) -> str:
    return pair.replace("/", "").upper()


def streams_for(pairs: Sequence[str]) -> list[str]:
    out: list[str] = []
    for pair in pairs:
        s = _symbol(pair).lower()
        out += [f"{s}@bookTicker", f"{s}@depth20@1000ms"]
    return out


def websocket_source(
    streams: Sequence[str],
) -> Iterator[Mapping[str, Any] | None]:  # pragma: no cover - network
    """Binance's public combined stream (no keys). Ends or raises on disconnect."""
    from websockets.sync.client import connect

    with connect(STREAM_URL + "/".join(streams), open_timeout=10, close_timeout=5) as ws:
        while True:
            try:
                raw = ws.recv(timeout=IDLE_SECONDS)
            except TimeoutError:
                yield None
                continue
            try:
                msg = json.loads(raw)
            except ValueError:
                msg = {}  # counted as malformed by the aggregator
            yield msg if isinstance(msg, dict) else {}


def _floor(t: datetime) -> datetime:
    return t.astimezone(UTC).replace(second=0, microsecond=0)


def _num(v: Any) -> float:
    x = float(v)
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"bad number {v!r}")
    return x


@dataclass
class _Book:
    updates: int = 0
    bid: float = 0.0
    ask: float = 0.0
    bid_qty: float = 0.0
    ask_qty: float = 0.0
    last: float = 0.0
    total: float = 0.0
    high: float = 0.0


@dataclass
class _Minute:
    book: dict[str, _Book] = field(default_factory=dict)
    depth: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class CapturedMinute:
    minute: datetime
    book: list[dict[str, Any]]
    depth: list[dict[str, Any]]
    expected: int  # non-silent pairs
    complete: bool
    silent: list[str] = field(default_factory=list)


class MinuteAggregator:
    """Builds each minute only from that minute's messages; closes minutes in order."""

    def __init__(self, pairs: Sequence[str], start: datetime | None = None) -> None:
        self.pairs = list(pairs)
        self._symbols = {_symbol(p).lower(): _symbol(p) for p in pairs}
        self._open: dict[datetime, _Minute] = {}
        self.next_minute: datetime | None = _floor(start) if start is not None else None
        self.malformed = 0
        self.last_seen: dict[str, datetime] = {}  # symbol -> last minute with a bookTicker
        self.clock: dict[str, datetime] = {}  # symbol -> minute its silence clock started

    def inherit(self, old: MinuteAggregator) -> None:
        """Carry silence tracking across a universe change (pairs in both lists)."""
        keep = set(self._symbols.values())
        self.last_seen = {s: t for s, t in old.last_seen.items() if s in keep}
        self.clock = {s: t for s, t in old.clock.items() if s in keep}  # new pairs start later

    def reset_silence(self, now: datetime) -> None:
        """A new connection: every pair's silence clock restarts at the reconnect minute, so a
        pair is silent only after 10 minutes of continuous streaming since then."""
        t = _floor(now)
        for s in self._symbols.values():
            self.clock[s] = max(self.clock.get(s, t), t)

    def on_message(self, msg: Mapping[str, Any], received: datetime) -> None:
        minute = _floor(received)
        if self.next_minute is None:
            self.next_minute = minute
        if minute < self.next_minute:
            return  # its minute is already closed: never rewritten
        try:
            stream = str(msg["stream"])
            data = msg["data"]
            name, _, kind = stream.partition("@")
            if not kind or not isinstance(data, Mapping):
                raise ValueError("not a combined-stream message")
            symbol = self._symbols.get(name.lower())
            if symbol is None:
                return  # not subscribed (a stale stream after a universe change)
            acc = self._open.setdefault(minute, _Minute())
            if kind == "bookTicker":
                self._book(acc, symbol, data)
            elif kind.startswith("depth20"):
                if symbol not in acc.depth:  # the first snapshot of the minute
                    acc.depth[symbol] = self._depth(minute, symbol, data, received)
            else:
                raise ValueError(f"unknown stream {stream}")
        except (KeyError, TypeError, ValueError, IndexError):
            self.malformed += 1

    @staticmethod
    def _book(acc: _Minute, symbol: str, data: Mapping[str, Any]) -> None:
        bid, ask = _num(data["b"]), _num(data["a"])
        bid_qty, ask_qty = _num(data["B"]), _num(data["A"])
        if bid <= 0 or ask < bid:
            raise ValueError("empty or crossed book")
        spread = (ask - bid) / ((ask + bid) / 2) * 1e4
        b = acc.book.setdefault(symbol, _Book())
        b.updates += 1
        b.bid, b.ask, b.bid_qty, b.ask_qty = bid, ask, bid_qty, ask_qty
        b.last = spread
        b.total += spread
        b.high = max(b.high, spread)

    @staticmethod
    def _depth(
        minute: datetime, symbol: str, data: Mapping[str, Any], received: datetime
    ) -> dict[str, Any]:
        bids = [[_num(p), _num(q)] for p, q in data["bids"]]
        asks = [[_num(p), _num(q)] for p, q in data["asks"]]
        if not bids or not asks or bids[0][0] <= 0 or asks[0][0] < bids[0][0]:
            raise ValueError("empty or crossed depth")
        mid = (bids[0][0] + asks[0][0]) / 2
        low, high = mid * (1 - DEPTH_BAND), mid * (1 + DEPTH_BAND)
        return {
            "minute": minute,
            "symbol": symbol,
            "received_at": received.astimezone(UTC),
            "last_update_id": int(data["lastUpdateId"]),
            "bids": bids,
            "asks": asks,
            "bid_depth_0_5pct_usdt": sum(p * q for p, q in bids if p >= low),
            "ask_depth_0_5pct_usdt": sum(p * q for p, q in asks if p <= high),
            "known_at": received.astimezone(UTC),
        }

    def close_until(self, now: datetime) -> list[CapturedMinute]:
        """Every minute that ended at least ``CLOSE_GRACE`` before ``now``, in order, with or
        without data."""
        if self.next_minute is None:
            self.next_minute = _floor(now)
        out: list[CapturedMinute] = []
        while self.next_minute + _MIN + CLOSE_GRACE <= now:
            m = self.next_minute
            acc = self._open.pop(m, _Minute())
            book = [
                {
                    "minute": m,
                    "symbol": s,
                    "updates": b.updates,
                    "bid": b.bid,
                    "ask": b.ask,
                    "bid_qty": b.bid_qty,
                    "ask_qty": b.ask_qty,
                    "spread_bps_last": b.last,
                    "spread_bps_mean": b.total / b.updates,
                    "spread_bps_max": b.high,
                    "known_at": m + _MIN,
                }
                for s, b in sorted(acc.book.items())
            ]
            depth = [acc.depth[s] for s in sorted(acc.depth)]
            want = set(self._symbols.values())
            for s in want:
                self.clock.setdefault(s, m)  # a pair added mid-run starts here
            if not acc.book:  # nothing streamed (outage): no pair's silence clock runs
                for s in want:
                    self.clock[s] = max(self.clock[s], m)
            for s in acc.book:
                self.last_seen[s] = m
            silent: set[str] = set()
            if acc.book:  # others are streaming: a quiet pair may be silent
                silent = {
                    s
                    for s in want - set(acc.book)
                    if m - max(self.last_seen.get(s, self.clock[s]), self.clock[s]) >= SILENT_AFTER
                }
            active = want - silent
            complete = (
                bool(active)
                and len(active) * 2 >= len(want)
                and active <= set(acc.book)
                and active <= set(acc.depth)
            )
            out.append(CapturedMinute(m, book, depth, len(active), complete, sorted(silent)))
            self.next_minute = m + _MIN
        return out


def _frame(rows: list[dict[str, Any]], columns: Sequence[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(columns))
    for col in ("minute", "received_at", "known_at"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True)
    return df


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp-{os.getpid()}-{path.name}"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _iso(t: datetime | None) -> str | None:
    return t.isoformat() if t is not None else None


def _parse(t: Any) -> datetime | None:
    if t is None:
        return None
    out = datetime.fromisoformat(str(t))
    if out.tzinfo is None:
        raise ValueError("naive time in capture status")
    return out.astimezone(UTC)


class CaptureWriter:
    """Buffers closed minutes and writes them under ``<root>/capture``; keeps the status."""

    def __init__(self, root: Path, cfg: OpsConfig, now: datetime | None = None) -> None:
        self.root = Path(root)
        self.cfg = cfg
        self.dir = self.root / "capture"
        self.status_path = self.dir / "status.json"
        self._buffer: list[CapturedMinute] = []
        self.over_budget = False
        self.last_complete: datetime | None = None
        self.last_written: datetime | None = None
        self.started_at: datetime | None = None
        self.daily: dict[str, int] = {}
        self.silent_pairs: list[str] = []
        self._load_status(now or datetime.now(UTC))

    def _rebuild_from_files(self, now: datetime) -> None:
        """The minutes files are the record: when the status is missing or unreadable, derive
        started_at, last_complete, last_written and the daily counts from them (never from
        now, which would hide past downtime from the uptime check)."""
        keep_from = (now.astimezone(UTC) - timedelta(days=STATUS_DAYS - 1)).date()
        first: pd.Timestamp | None = None
        for f in sorted((self.dir / "minutes").glob("date=*/*.parquet")):
            try:
                day = date.fromisoformat(f.parent.name.removeprefix("date="))
                if f.name.startswith(".") or day < keep_from:
                    continue
                df = pd.read_parquet(f, columns=["minute", "complete"])
            except (ValueError, OSError):
                continue
            minutes = pd.to_datetime(df["minute"], utc=True)
            done = minutes[df["complete"].astype(bool)]
            if minutes.empty:
                continue
            first = minutes.min() if first is None else min(first, minutes.min())
            last = minutes.max().to_pydatetime()
            if self.last_written is None or last > self.last_written:
                self.last_written = last
            for t in done:
                self.daily[t.date().isoformat()] = self.daily.get(t.date().isoformat(), 0) + 1
                if self.last_complete is None or t.to_pydatetime() > self.last_complete:
                    self.last_complete = t.to_pydatetime()
        if first is not None:
            self.started_at = first.to_pydatetime()

    def _load_status(self, now: datetime) -> None:
        try:
            old = json.loads(self.status_path.read_text())
            self.last_complete = _parse(old.get("last_complete_minute"))
            self.last_written = _parse(old.get("last_written_minute"))
            self.started_at = _parse(old.get("started_at"))
            self.daily = {str(k): int(v) for k, v in old.get("daily_complete_minutes", {}).items()}
        except FileNotFoundError:
            self._rebuild_from_files(now)
        except (ValueError, TypeError, AttributeError):  # unreadable: rebuild from the files
            _log.warning("capture status unreadable; rebuilding it from the minutes files")
            self.last_complete = self.last_written = self.started_at = None
            self.daily = {}
            self._rebuild_from_files(now)

    def add(self, minutes: Sequence[CapturedMinute]) -> None:
        for m in minutes:
            if self.last_written is not None and m.minute <= self.last_written:
                continue  # already on disk (a restart within a flushed minute)
            if self.started_at is None:
                self.started_at = m.minute
            if m.complete:
                self.last_complete = m.minute
            self.silent_pairs = [f"{s[:-4]}/{s[-4:]}" for s in m.silent]
            self._buffer.append(m)

    def flush(self, now: datetime) -> list[Path]:
        if not self._buffer:
            return []
        buffer, self._buffer = self._buffer, []
        by_day: dict[date, list[CapturedMinute]] = {}
        for m in buffer:
            by_day.setdefault(m.minute.date(), []).append(m)
        files: list[tuple[Path, bytes]] = []
        minute_files: list[tuple[Path, bytes]] = []  # written last (see below)
        for day, minutes in sorted(by_day.items()):
            name = f"date={day.isoformat()}/{minutes[0].minute:%H%M}.parquet"
            book = [r for m in minutes for r in m.book]
            depth = [r for m in minutes for r in m.depth]
            rows = [
                {
                    "minute": m.minute,
                    "expected": m.expected,
                    "book_pairs": len(m.book),
                    "depth_pairs": len(m.depth),
                    "complete": m.complete,
                    "known_at": m.minute + _MIN,
                    "silent": len(m.silent),
                }
                for m in minutes
            ]
            if book:
                files.append((self.dir / "book" / name, _parquet_bytes(_frame(book, BOOK_COLUMNS))))
            if depth:
                files.append(
                    (self.dir / "depth" / name, _parquet_bytes(_frame(depth, DEPTH_COLUMNS)))
                )
            minute_files.append(
                (self.dir / "minutes" / name, _parquet_bytes(_frame(rows, MINUTE_COLUMNS)))
            )
        # The minutes files are the completeness record: write them after every book/depth
        # file, so a failure part-way never marks minutes complete without their data.
        files += minute_files
        try:
            require_room(self.root, self.cfg.marketdata.budget_bytes, sum(len(b) for _, b in files))
        except BudgetExceeded as exc:
            self.over_budget = True
            _log.error("capture over budget; minutes dropped", minutes=len(buffer), error=str(exc))
            return []
        self.over_budget = False
        written: list[Path] = []
        for path, data in files:
            target = path
            n = 1
            while target.exists():  # never overwrite an earlier file
                target = path.with_name(f"{path.stem}-{n}{path.suffix}")
                n += 1
            _atomic_write(target, data)
            written.append(target)
        for m in buffer:
            if m.complete:
                key = m.minute.date().isoformat()
                self.daily[key] = self.daily.get(key, 0) + 1
        self.last_written = buffer[-1].minute
        return written

    def write_status(self, now: datetime, pairs: Sequence[str], source: str) -> None:
        keep_from = (now.astimezone(UTC) - timedelta(days=STATUS_DAYS - 1)).date().isoformat()
        self.daily = {k: v for k, v in sorted(self.daily.items()) if k >= keep_from}
        body = {
            "updated_at": now.astimezone(UTC).isoformat(),
            "last_complete_minute": _iso(self.last_complete),
            "pairs": list(pairs),
            "silent_pairs": self.silent_pairs,
            "universe_source": source,
            "daily_complete_minutes": self.daily,
            "over_budget": self.over_budget,
            "started_at": _iso(self.started_at),
            "last_written_minute": _iso(self.last_written),
        }
        _atomic_write(self.status_path, (json.dumps(body, indent=2) + "\n").encode())


def read_pairs(root: Path, allowlist: Path) -> tuple[list[str], Literal["universe", "fallback"]]:
    """The published universe, or the trading allowlist (read-only) when there is none or it
    is unusable."""
    try:
        doc = json.loads((Path(root) / "universe" / "current.json").read_text())
        pairs = doc["pairs"]
        if (
            isinstance(pairs, list)
            and pairs
            and all(isinstance(p, str) and _PAIR.fullmatch(p) for p in pairs)
        ):
            return list(pairs), "universe"
        _log.warning("universe/current.json unusable; capturing the allowlist")
    except FileNotFoundError:
        pass
    except (ValueError, TypeError, KeyError):
        _log.warning("universe/current.json unreadable; capturing the allowlist")
    data = json.loads(Path(allowlist).read_text())
    allow = data.get("allowlist") if isinstance(data, dict) else None
    if not isinstance(allow, list) or not allow:
        raise ValueError(f"{allowlist}: no allowlist")
    return [str(p) for p in allow if _PAIR.fullmatch(str(p))], "fallback"


def run_capture(
    root: Path,
    cfg: OpsConfig,
    source: MessageSource,
    clock: Callable[[], datetime],
    pairs: Callable[[], tuple[list[str], str]],
    should_stop: Callable[[], bool],
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Capture until ``should_stop()``: reconnect with backoff (1 s doubling to 60 s),
    re-read the pairs once a minute and resubscribe when they change, flush every
    ``flush_every`` (refused over budget), prune depth once a UTC day."""
    root = Path(root)
    now = clock()
    writer = CaptureWriter(root, cfg, now)
    current, origin = pairs()
    agg = MinuteAggregator(current)
    state: dict[str, Any] = {"flushed": now, "pairs_read": now, "pruned": None}
    backoff = BACKOFF_START

    def housekeeping(now: datetime) -> bool:
        """Close, flush, prune, re-read pairs, write status. True if the pairs changed."""
        nonlocal agg, current, origin
        closed = agg.close_until(now)
        writer.add(closed)
        changed = False
        if now - state["pairs_read"] >= PAIRS_EVERY:
            state["pairs_read"] = now
            try:
                new, new_origin = pairs()
            except (OSError, ValueError) as exc:
                _log.error("capture pairs unreadable; keeping the current ones", error=str(exc))
                new, new_origin = current, origin
            if new != current:
                writer.add(agg.close_until(now))
                fresh = MinuteAggregator(new, start=agg.next_minute)
                fresh.inherit(agg)
                agg = fresh
                changed = True
            current, origin = new, new_origin
        flushed = False
        if now - state["flushed"] >= cfg.capture.flush_every:
            state["flushed"] = now
            flushed = True
            try:
                writer.flush(now)
            except OSError as exc:
                _log.error("capture flush failed", error=f"{type(exc).__name__}: {exc}")
        if state["pruned"] != now.date():
            state["pruned"] = now.date()
            prune_dated(root / "capture" / "depth", cfg.marketdata.depth_retention, now)
        if closed or flushed or changed:
            if agg.malformed:
                _log.warning("capture skipped malformed messages", count=agg.malformed)
                agg.malformed = 0
            writer.write_status(now, current, origin)
        return changed

    housekeeping(now)
    while not should_stop():
        received_any = False
        changed = False
        stream: Any = None
        try:
            stream = source(streams_for(current))
            last_data = clock()
            agg.reset_silence(last_data)
            for msg in stream:
                now = clock()
                if msg is not None:
                    received_any = True
                    last_data = now
                    agg.on_message(msg, now)
                changed = housekeeping(now)
                if changed or should_stop():
                    break
                if now - last_data >= WATCHDOG:
                    _log.warning("capture watchdog: no data for 60 s; reconnecting")
                    break
        except Exception as exc:  # a dropped or failed connection: reconnect
            _log.warning("capture connection ended", error=type(exc).__name__)
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        if changed or should_stop():
            backoff = BACKOFF_START
            continue
        changed = housekeeping(clock())
        if changed:
            continue
        if received_any:
            backoff = BACKOFF_START
        sleep(backoff)
        backoff = min(backoff * 2, BACKOFF_MAX)
        housekeeping(clock())
    now = clock()
    writer.add(agg.close_until(now))
    writer.flush(now)
    writer.write_status(now, current, origin)


def capture_uptime(root: Path, start: datetime, end: datetime) -> float:
    """Complete minutes in ``[start, end)`` / minutes in it, from the stored minutes files;
    minutes never written (the sidecar was down) count as missing."""
    total = int((end - start) / _MIN)
    if total <= 0:
        return 0.0
    base = Path(root) / "capture" / "minutes"
    complete: set[pd.Timestamp] = set()
    lo, hi = start.astimezone(UTC).date(), end.astimezone(UTC).date()
    for f in sorted(base.glob("date=*/*.parquet")):
        try:
            day = date.fromisoformat(f.parent.name.removeprefix("date="))
        except ValueError:
            continue
        if f.name.startswith(".") or not lo <= day <= hi:
            continue
        df = pd.read_parquet(f, columns=["minute", "complete"])
        minutes = pd.to_datetime(df["minute"], utc=True)
        mask = df["complete"].astype(bool) & (minutes >= start) & (minutes < end)
        complete.update(minutes[mask])
    return len(complete) / total


def capture_state(status: Mapping[str, Any] | None, now: datetime, cfg: OpsConfig) -> CheckState:
    """critical: no complete minute within ``max_age``, over budget, or an unreadable status.
    warning: not started, capturing the allowlist fallback, or uptime below target over the
    window (counted from the status's daily complete minutes, excluding the unflushed tail)."""
    if status is None:
        return CheckState("warning", "capture not started")
    try:
        last = _parse(status["last_complete_minute"])
        started = _parse(status["started_at"])
        daily = {str(k): int(v) for k, v in dict(status["daily_complete_minutes"]).items()}
        over = bool(status["over_budget"])
        source = str(status["universe_source"])
    except (KeyError, TypeError, ValueError) as exc:
        return CheckState("critical", f"capture status unreadable: {type(exc).__name__}")
    if over:
        return CheckState("critical", "market-data budget exceeded: capture is not being written.")
    if last is None:
        return CheckState("critical", "capture has no complete minute yet: is it connected?")
    age = now - last
    if age > cfg.capture.max_age:
        return CheckState(
            "critical", f"capture has no complete minute for {age.total_seconds() / 60:.0f} min."
        )
    warnings: list[str] = []
    if source != "universe":
        warnings.append("no published universe: capturing the trading allowlist")
    silent = [str(p) for p in status.get("silent_pairs") or []]
    if silent:
        warnings.append(f"silent pairs (no book updates, not expected): {', '.join(silent)}")
    if started is not None:
        window_day = (now - cfg.capture.uptime_window).astimezone(UTC)
        window_start = max(window_day.replace(hour=0, minute=0, second=0, microsecond=0), started)
        end = _floor(now - cfg.capture.flush_every)
        minutes = int((end - window_start) / _MIN)
        if minutes > 0:
            done = sum(v for k, v in daily.items() if k >= window_start.date().isoformat())
            uptime = min(1.0, done / minutes)
            if Decimal(str(uptime)) < cfg.capture.uptime_target:
                warnings.append(
                    f"capture uptime {uptime:.2%} is below the {cfg.capture.uptime_target:.0%} "
                    "target"
                )
    if warnings:
        return CheckState("warning", "; ".join(warnings) + ".")
    return CheckState("ok", f"capturing {len(status.get('pairs') or [])} pairs")
