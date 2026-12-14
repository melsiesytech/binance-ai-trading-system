"""Live book capture: per-minute bookTicker summaries and depth-20 snapshots, never
forward-filled, written atomically, with uptime and health. No network: a fake source."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from trading_system.ops import capture as cap
from trading_system.ops.config import load_ops_config

ROOT = Path(__file__).resolve().parents[3]
CFG = load_ops_config(ROOT / "config/ops/ops.yaml")
T0 = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
MIN = timedelta(minutes=1)


def book(sym: str, bid: float, ask: float, bq: float = 1.0, aq: float = 2.0) -> dict[str, Any]:
    data = {"u": 1, "s": sym.upper(), "b": str(bid), "B": str(bq), "a": str(ask), "A": str(aq)}
    return {"stream": f"{sym.lower()}@bookTicker", "data": data}


def depth(sym: str, bids: list[list[float]], asks: list[list[float]]) -> dict[str, Any]:
    data = {
        "lastUpdateId": 7,
        "bids": [[str(p), str(q)] for p, q in bids],
        "asks": [[str(p), str(q)] for p, q in asks],
    }
    return {"stream": f"{sym.lower()}@depth20@1000ms", "data": data}


def full(agg: cap.MinuteAggregator, sym: str, at: datetime) -> None:
    agg.on_message(book(sym, 100, 100.02), at)
    agg.on_message(depth(sym, [[100, 1]], [[100.02, 1]]), at)


def test_streams_for_pairs() -> None:
    assert cap.streams_for(["BTC/USDT", "ETH/USDT"]) == [
        "btcusdt@bookTicker",
        "btcusdt@depth20@1000ms",
        "ethusdt@bookTicker",
        "ethusdt@depth20@1000ms",
    ]
    assert cap.STREAM_URL == "wss://data-stream.binance.vision/stream?streams="


def test_minute_complete_when_every_pair_has_book_and_depth() -> None:
    agg = cap.MinuteAggregator(["BTC/USDT", "ETH/USDT"])
    full(agg, "BTCUSDT", T0 + timedelta(seconds=5))
    full(agg, "ETHUSDT", T0 + timedelta(seconds=9))
    assert agg.close_until(T0 + timedelta(seconds=59)) == []  # minute still open
    (m,) = agg.close_until(T0 + MIN + timedelta(seconds=5))
    assert m.minute == T0 and m.expected == 2 and m.complete
    assert sorted(r["symbol"] for r in m.book) == ["BTCUSDT", "ETHUSDT"]
    assert len(m.depth) == 2


def test_missing_pair_marks_minute_incomplete() -> None:
    agg = cap.MinuteAggregator(["BTC/USDT", "ETH/USDT"])
    full(agg, "BTCUSDT", T0 + timedelta(seconds=5))
    agg.on_message(book("ETHUSDT", 10, 10.01), T0 + timedelta(seconds=6))  # no depth
    (m,) = agg.close_until(T0 + MIN + timedelta(seconds=5))
    assert not m.complete and len(m.book) == 2 and len(m.depth) == 1


def test_no_forward_fill_after_disconnect() -> None:
    agg = cap.MinuteAggregator(["BTC/USDT"])
    agg.on_message(book("BTCUSDT", 100, 100.02), T0 + timedelta(seconds=1))
    agg.on_message(depth("BTCUSDT", [[100, 1]], [[100.02, 1]]), T0 + timedelta(seconds=2))
    # connection drops for minutes 1-3; minute 4 has its own (different) updates
    m4 = T0 + 4 * MIN
    agg.on_message(book("BTCUSDT", 200, 200.2), m4 + timedelta(seconds=3))
    agg.on_message(depth("BTCUSDT", [[200, 1]], [[200.2, 1]]), m4 + timedelta(seconds=4))
    got = agg.close_until(m4 + MIN + timedelta(seconds=5))
    assert [m.minute for m in got] == [T0 + i * MIN for i in range(5)]
    assert [m.complete for m in got] == [True, False, False, False, True]
    for m in got[1:4]:
        assert m.book == [] and m.depth == []
    (row,) = got[4].book
    assert row["bid"] == 200 and row["updates"] == 1
    assert row["spread_bps_mean"] == pytest.approx((0.2 / 200.1) * 1e4)


def test_late_message_for_closed_minute_is_dropped() -> None:
    agg = cap.MinuteAggregator(["BTC/USDT"])
    full(agg, "BTCUSDT", T0)
    agg.close_until(T0 + MIN + timedelta(seconds=5))
    agg.on_message(book("BTCUSDT", 1, 2), T0 + timedelta(seconds=30))  # clock went back
    (m,) = agg.close_until(T0 + 2 * MIN + timedelta(seconds=5))
    assert m.minute == T0 + MIN and m.book == []


def test_spread_bps_aggregates() -> None:
    agg = cap.MinuteAggregator(["BTC/USDT"])
    agg.on_message(book("BTCUSDT", 100, 100.02), T0 + timedelta(seconds=1))
    agg.on_message(book("BTCUSDT", 100, 100.06), T0 + timedelta(seconds=2))
    agg.on_message(book("BTCUSDT", 100, 100.04, bq=3, aq=4), T0 + timedelta(seconds=3))
    (m,) = agg.close_until(T0 + MIN + timedelta(seconds=5))
    (row,) = m.book
    # bid 100, ask 100.02 -> 2.0 bps (of the mid, 100.01)
    assert row["updates"] == 3
    assert row["spread_bps_last"] == pytest.approx(4.0, abs=2e-3)
    assert row["spread_bps_mean"] == pytest.approx(4.0, abs=3e-3)
    assert row["spread_bps_max"] == pytest.approx(6.0, abs=3e-3)
    assert (row["bid"], row["ask"], row["bid_qty"], row["ask_qty"]) == (100, 100.04, 3, 4)
    assert row["known_at"] == T0 + MIN
    one = cap.MinuteAggregator(["BTC/USDT"])
    one.on_message(book("BTCUSDT", 100, 100.02), T0)
    (m,) = one.close_until(T0 + MIN + timedelta(seconds=5))
    assert m.book[0]["spread_bps_mean"] == pytest.approx(2.0, abs=1e-3)


def test_depth_within_half_percent() -> None:
    agg = cap.MinuteAggregator(["BTC/USDT"])
    bids = [[100, 1], [99.6, 2], [99.4, 5]]  # mid 100.05: band 99.54975 .. 100.55025
    asks = [[100.1, 1], [100.5, 3], [100.6, 7]]
    agg.on_message(depth("BTCUSDT", bids, asks), T0 + timedelta(seconds=1, milliseconds=250))
    (m,) = agg.close_until(T0 + MIN + timedelta(seconds=5))
    (row,) = m.depth
    assert row["bid_depth_0_5pct_usdt"] == pytest.approx(100 + 99.6 * 2)
    assert row["ask_depth_0_5pct_usdt"] == pytest.approx(100.1 + 100.5 * 3)
    assert row["bids"] == [[100.0, 1.0], [99.6, 2.0], [99.4, 5.0]]
    assert row["last_update_id"] == 7
    assert row["received_at"] == row["known_at"] == T0 + timedelta(seconds=1, milliseconds=250)


def test_malformed_messages_are_counted_and_skipped() -> None:
    agg = cap.MinuteAggregator(["BTC/USDT"])
    for bad in (
        {},
        {"stream": "btcusdt@bookTicker", "data": {"b": "x", "a": "1"}},
        {"stream": "btcusdt@bookTicker", "data": {"b": "2", "a": "1", "B": "1", "A": "1"}},
        {"stream": "btcusdt@depth20@1000ms", "data": {"bids": [], "asks": [["1", "1"]]}},
        {"stream": "btcusdt", "data": None},
    ):
        agg.on_message(bad, T0)
    assert agg.malformed == 5
    agg.on_message(book("DOGEUSDT", 1, 1.1), T0)  # not subscribed: ignored
    (m,) = agg.close_until(T0 + MIN + timedelta(seconds=5))
    assert m.book == [] and not m.complete


def _minutes(
    start: datetime, n: int, incomplete: frozenset[int] | set[int] = frozenset()
) -> list[Any]:
    return [cap.CapturedMinute(start + i * MIN, [], [], 1, i not in incomplete) for i in range(n)]


def test_flush_writes_parquet_atomically_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agg = cap.MinuteAggregator(["BTC/USDT"])
    full(agg, "BTCUSDT", T0 + timedelta(seconds=3))
    full(agg, "BTCUSDT", T0 + MIN + timedelta(seconds=3))
    writer = cap.CaptureWriter(tmp_path, CFG)
    writer.add(agg.close_until(T0 + 3 * MIN + timedelta(seconds=5)))
    replaced: list[tuple[str, str]] = []
    real = os.replace

    def spy(src: Any, dst: Any) -> None:
        replaced.append((Path(src).name, Path(dst).name))
        real(src, dst)

    monkeypatch.setattr(cap.os, "replace", spy)
    paths = writer.flush(T0 + 3 * MIN)
    assert sorted(str(p.relative_to(tmp_path)) for p in paths) == [
        "capture/book/date=2026-12-14/1200.parquet",
        "capture/depth/date=2026-12-14/1200.parquet",
        "capture/minutes/date=2026-12-14/1200.parquet",
    ]
    assert all(src.startswith(".") for src, _ in replaced)
    assert not [p for p in tmp_path.rglob(".*")]
    b = pd.read_parquet(paths[0])
    assert list(b.columns) == [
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
    ]
    assert str(b["known_at"].dt.tz) == "UTC"
    assert (b["known_at"] == b["minute"] + MIN).all()
    d = pd.read_parquet(tmp_path / "capture/depth/date=2026-12-14/1200.parquet")
    assert list(d.columns) == [
        "minute",
        "symbol",
        "received_at",
        "last_update_id",
        "bids",
        "asks",
        "bid_depth_0_5pct_usdt",
        "ask_depth_0_5pct_usdt",
        "known_at",
    ]
    assert (d["known_at"] == d["received_at"]).all() and str(d["known_at"].dt.tz) == "UTC"
    mn = pd.read_parquet(tmp_path / "capture/minutes/date=2026-12-14/1200.parquet")
    assert list(mn.columns) == [
        "minute",
        "expected",
        "book_pairs",
        "depth_pairs",
        "complete",
        "known_at",
        "silent",
    ]
    assert mn["complete"].tolist() == [True, True, False]
    assert writer.flush(T0 + 4 * MIN) == []  # nothing buffered
    writer.write_status(T0 + 3 * MIN, ["BTC/USDT"], "universe")
    status = json.loads((tmp_path / "capture/status.json").read_text())
    assert {
        "last_complete_minute",
        "pairs",
        "universe_source",
        "daily_complete_minutes",
        "over_budget",
    } <= set(status)
    assert status["last_complete_minute"] == (T0 + MIN).isoformat()
    assert status["daily_complete_minutes"] == {"2026-12-14": 2}
    assert status["over_budget"] is False and status["universe_source"] == "universe"


def test_minutes_split_by_utc_day_and_never_rewritten(tmp_path: Path) -> None:
    writer = cap.CaptureWriter(tmp_path, CFG)
    start = datetime(2026, 12, 14, 23, 58, tzinfo=UTC)
    writer.add(_minutes(start, 4))
    paths = writer.flush(start + 4 * MIN)
    assert sorted(str(p.relative_to(tmp_path / "capture/minutes")) for p in paths) == [
        "date=2026-12-14/2358.parquet",
        "date=2026-12-15/0000.parquet",
    ]
    writer.write_status(start + 4 * MIN, ["BTC/USDT"], "universe")
    again = cap.CaptureWriter(tmp_path, CFG)  # a restart: already written minutes are skipped
    again.add(_minutes(start + 3 * MIN, 2))
    (p,) = again.flush(start + 6 * MIN)
    assert pd.read_parquet(p)["minute"].tolist() == [pd.Timestamp(start + 4 * MIN)]


def test_uptime_boundary(tmp_path: Path) -> None:
    start = datetime(2026, 11, 1, tzinfo=UTC)
    n = 30 * 1440
    for bad, meets in ((432, True), (433, False)):
        root = tmp_path / str(bad)
        writer = cap.CaptureWriter(root, CFG)
        writer.add(_minutes(start, n, set(range(0, bad * 97, 97))))
        writer.flush(start + n * MIN)
        uptime = cap.capture_uptime(root, start, start + n * MIN)
        assert (uptime >= float(CFG.capture.uptime_target)) is meets, uptime
    # minutes never written (process down) count as missing
    assert cap.capture_uptime(tmp_path / "432", start, start + 2 * n * MIN) < 0.5


class Clock:
    def __init__(self, at: datetime) -> None:
        self.now = at

    def __call__(self) -> datetime:
        return self.now


class FakeSource:
    """Each connection yields one message per second for ``per_connection`` seconds."""

    def __init__(self, clock: Clock, per_connection: int, messages: bool = True) -> None:
        self.clock = clock
        self.per_connection = per_connection
        self.messages = messages
        self.connections: list[list[str]] = []

    def __call__(self, streams: Sequence[str]) -> Iterator[Mapping[str, Any] | None]:
        self.connections.append(list(streams))
        syms = sorted({s.split("@")[0].upper() for s in streams})
        for _ in range(self.per_connection):
            self.clock.now += timedelta(seconds=1)
            if not self.messages:
                yield None
                continue
            for sym in syms:
                yield book(sym, 100, 100.02)
                yield depth(sym, [[100, 1]], [[100.02, 1]])


def _run(
    root: Path,
    clock: Clock,
    source: FakeSource,
    pairs: Any,
    until: datetime,
    cfg: Any = CFG,
) -> list[float]:
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        clock.now += timedelta(seconds=s)

    cap.run_capture(
        root, cfg, source, clock, pairs, should_stop=lambda: clock.now >= until, sleep=sleep
    )
    return sleeps


def test_universe_change_resubscribes(tmp_path: Path) -> None:
    clock = Clock(T0)
    current = {"pairs": ["BTC/USDT"]}
    source = FakeSource(clock, per_connection=10_000)

    def pairs() -> tuple[list[str], str]:
        if clock.now >= T0 + 3 * MIN:
            current["pairs"] = ["BTC/USDT", "ETH/USDT"]
        return list(current["pairs"]), "universe"

    _run(tmp_path, clock, source, pairs, T0 + 6 * MIN)
    assert source.connections[0] == cap.streams_for(["BTC/USDT"])
    assert source.connections[1] == cap.streams_for(["BTC/USDT", "ETH/USDT"])
    assert len(source.connections) == 2  # one reconnect, on the change only
    status = json.loads((tmp_path / "capture/status.json").read_text())
    assert status["pairs"] == ["BTC/USDT", "ETH/USDT"]


def test_reconnect_backoff_doubles_to_sixty_seconds(tmp_path: Path) -> None:
    clock = Clock(T0)
    source = FakeSource(clock, per_connection=0)  # every connection drops at once
    sleeps = _run(tmp_path, clock, source, lambda: (["BTC/USDT"], "universe"), T0 + 10 * MIN)
    assert sleeps[:8] == [1, 2, 4, 8, 16, 32, 60, 60]
    status = json.loads((tmp_path / "capture/status.json").read_text())
    assert status["last_complete_minute"] is None  # disconnected minutes are never complete


def test_fallback_to_allowlist_reported(tmp_path: Path) -> None:
    allow = tmp_path / "pairs.json"
    allow.write_text(json.dumps({"allowlist": ["BTC/USDT", "ETH/USDT"]}))
    before = allow.read_text()
    assert cap.read_pairs(tmp_path, allow) == (["BTC/USDT", "ETH/USDT"], "fallback")
    assert allow.read_text() == before
    (tmp_path / "universe").mkdir()
    (tmp_path / "universe/current.json").write_text(
        json.dumps({"week": "2026-12-14", "pairs": ["SOL/USDT"], "sha256": "ab"})
    )
    assert cap.read_pairs(tmp_path, allow) == (["SOL/USDT"], "universe")
    (tmp_path / "universe/current.json").write_text(json.dumps({"pairs": []}))
    assert cap.read_pairs(tmp_path, allow) == (["BTC/USDT", "ETH/USDT"], "fallback")
    status = _status(T0 + 10 * MIN, source="fallback")
    state = cap.capture_state(status, T0 + 10 * MIN, CFG)
    assert state.level == "warning" and "allowlist" in state.detail


def test_over_budget_stops_writing(tmp_path: Path) -> None:
    clock = Clock(T0)
    source = FakeSource(clock, per_connection=10_000)
    tiny = CFG.model_copy(
        update={"marketdata": CFG.marketdata.model_copy(update={"budget_bytes": 1})}
    )
    _run(tmp_path, clock, source, lambda: (["BTC/USDT"], "universe"), T0 + 40 * MIN, tiny)
    assert clock.now >= T0 + 40 * MIN  # the loop kept running past two flushes
    assert list(tmp_path.rglob("*.parquet")) == []
    status = json.loads((tmp_path / "capture/status.json").read_text())
    assert status["over_budget"] is True
    assert status["last_complete_minute"] is not None  # status stays current
    assert cap.capture_state(status, clock.now, tiny).level == "critical"


def test_depth_pruned_after_retention(tmp_path: Path) -> None:
    depth_dir = tmp_path / "capture/depth"
    old = depth_dir / f"date={(T0 - CFG.marketdata.depth_retention - timedelta(days=1)).date()}"
    keep = depth_dir / f"date={(T0 - timedelta(days=3)).date()}"
    for d in (old, keep):
        d.mkdir(parents=True)
        (d / "0000.parquet").write_bytes(b"x")
    clock = Clock(T0)
    _run(tmp_path, clock, FakeSource(clock, 120), lambda: (["BTC/USDT"], "universe"), T0 + 2 * MIN)
    assert not old.exists() and keep.exists()


def test_run_writes_minutes_on_shutdown(tmp_path: Path) -> None:
    clock = Clock(T0)
    _run(tmp_path, clock, FakeSource(clock, 10_000), lambda: (["BTC/USDT"], "x"), T0 + 3 * MIN)
    assert cap.capture_uptime(tmp_path, T0 + MIN, T0 + 2 * MIN) == 1.0


def _status(
    last: datetime | None,
    source: str = "universe",
    started: datetime | None = None,
    daily: dict[str, int] | None = None,
    over: bool = False,
) -> dict[str, Any]:
    now = last or T0
    return {
        "last_complete_minute": last.isoformat() if last else None,
        "pairs": ["BTC/USDT"],
        "universe_source": source,
        "daily_complete_minutes": daily if daily is not None else {"2026-12-14": 600},
        "over_budget": over,
        "started_at": (started or now - timedelta(hours=1)).isoformat(),
    }


def test_capture_state_levels() -> None:
    now = T0 + 10 * MIN
    nostart = cap.capture_state(None, now, CFG)
    assert nostart.level == "warning" and nostart.detail == "capture not started"
    assert cap.capture_state(_status(now - 2 * MIN), now, CFG).level == "ok"
    assert cap.capture_state(_status(now - 6 * MIN), now, CFG).level == "critical"
    assert cap.capture_state(_status(None), now, CFG).level == "critical"
    # started two days ago, but only one day of complete minutes: uptime ~50% < 99%
    low = _status(now - MIN, started=now - timedelta(days=2), daily={"2026-12-13": 1440})
    state = cap.capture_state(low, now, CFG)
    assert state.level == "warning" and "uptime" in state.detail
    ok = _status(
        now - MIN,
        started=datetime(2026, 12, 12, tzinfo=UTC),
        daily={"2026-12-12": 1440, "2026-12-13": 1440, "2026-12-14": 12 * 60 - 5},
    )
    assert cap.capture_state(ok, now, CFG).level == "ok"
    assert cap.capture_state({"garbage": 1}, now, CFG).level == "critical"


def test_capture_commands_need_no_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from trading_system.__main__ import main

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    assert main(["ops", "capture-health", "--root", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["level"] == "warning" and out["detail"] == "capture not started"
    status = tmp_path / "capture/status.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps(_status(datetime(2026, 1, 1, tzinfo=UTC))))
    assert main(["ops", "capture-health", "--root", str(tmp_path)]) == 1  # stale: critical
    assert json.loads(capsys.readouterr().out)["level"] == "critical"
    assert main(["ops", "capture-report", "--root", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["uptime"] == 0.0 and report["meets_target"] is False
    assert main(["ops", "capture-report", "--root", str(tmp_path), "--days", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["uptime"] == 0.0
    for bad in ("0", "-3"):
        with pytest.raises(SystemExit) as exc:
            main(["ops", "capture-report", "--root", str(tmp_path), "--days", bad])
        assert exc.value.code == 2


def test_capture_never_imports_research() -> None:
    import ast

    tree = ast.parse((ROOT / "src/trading_system/ops/capture.py").read_text())
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if "research" in n or "freqtrade" in n or "ccxt" in n]


# ---- fix round 1 -------------------------------------------------------------------------


def _stream(
    agg: cap.MinuteAggregator, syms: Sequence[str], start: int, stop: int, depth_too: bool = True
) -> None:
    for i in range(start, stop):
        for sym in syms:
            agg.on_message(book(sym, 100, 100.02), T0 + i * MIN + timedelta(seconds=3))
            if depth_too:
                agg.on_message(
                    depth(sym, [[100, 1]], [[100.02, 1]]), T0 + i * MIN + timedelta(seconds=4)
                )


def test_silent_pair_excluded_after_ten_minutes_and_reported() -> None:
    agg = cap.MinuteAggregator(["A/USDT", "B/USDT", "C/USDT"])
    _stream(agg, ["AUSDT", "BUSDT"], 0, 15)  # C never sends
    got = agg.close_until(T0 + 15 * MIN + timedelta(seconds=5))
    assert [m.complete for m in got] == [False] * 10 + [True] * 5
    assert all(m.silent == [] and m.expected == 3 for m in got[:10])
    assert all(m.silent == ["CUSDT"] and m.expected == 2 for m in got[10:])


def test_silent_pair_resumes_back_in_expected() -> None:
    agg = cap.MinuteAggregator(["A/USDT", "B/USDT", "C/USDT"])
    _stream(agg, ["AUSDT", "BUSDT"], 0, 16)
    _stream(agg, ["AUSDT", "BUSDT", "CUSDT"], 16, 18)
    got = agg.close_until(T0 + 18 * MIN + timedelta(seconds=5))
    assert got[15].silent == ["CUSDT"] and got[15].expected == 2 and got[15].complete
    for m in got[16:]:
        assert m.silent == [] and m.expected == 3 and m.complete
    # resumed with a book update but no depth yet: expected again, so incomplete
    agg2 = cap.MinuteAggregator(["A/USDT", "B/USDT"])
    _stream(agg2, ["AUSDT"], 0, 12)
    _stream(agg2, ["BUSDT"], 12, 13, depth_too=False)
    _stream(agg2, ["AUSDT"], 12, 13)
    assert not agg2.close_until(T0 + 13 * MIN + timedelta(seconds=5))[12].complete


def test_more_than_half_silent_is_an_outage_not_quiet_pairs() -> None:
    pairs = ["A/USDT", "B/USDT", "C/USDT", "D/USDT"]
    half = cap.MinuteAggregator(pairs)
    _stream(half, ["AUSDT", "BUSDT"], 0, 12)  # exactly half non-silent: complete
    last = half.close_until(T0 + 12 * MIN + timedelta(seconds=5))[-1]
    assert last.silent == ["CUSDT", "DUSDT"] and last.expected == 2 and last.complete
    most = cap.MinuteAggregator(pairs)
    _stream(most, ["AUSDT"], 0, 12)  # 3 of 4 silent
    last = most.close_until(T0 + 12 * MIN + timedelta(seconds=5))[-1]
    assert len(last.silent) == 3 and last.expected == 1 and not last.complete
    down = cap.MinuteAggregator(pairs, start=T0)  # nobody streams: an outage, none "silent"
    got = down.close_until(T0 + 15 * MIN)
    assert all(m.silent == [] and m.expected == 4 and not m.complete for m in got)


def test_silent_pairs_in_minutes_file_status_and_state(tmp_path: Path) -> None:
    agg = cap.MinuteAggregator(["A/USDT", "B/USDT"])
    _stream(agg, ["AUSDT"], 0, 12)
    writer = cap.CaptureWriter(tmp_path, CFG)
    writer.add(agg.close_until(T0 + 12 * MIN + timedelta(seconds=5)))
    writer.flush(T0 + 12 * MIN)
    writer.write_status(T0 + 12 * MIN, ["A/USDT", "B/USDT"], "universe")
    mn = pd.read_parquet(next((tmp_path / "capture/minutes").rglob("*.parquet")))
    assert {"minute", "expected", "book_pairs", "depth_pairs", "complete", "known_at"} <= set(
        mn.columns
    )
    assert mn["silent"].tolist() == [0] * 10 + [1] * 2
    assert mn["expected"].tolist() == [2] * 10 + [1] * 2
    status = json.loads((tmp_path / "capture/status.json").read_text())
    assert status["silent_pairs"] == ["B/USDT"]
    state = cap.capture_state(
        _status(T0 + 11 * MIN) | {"silent_pairs": ["B/USDT"]}, T0 + 12 * MIN, CFG
    )
    assert state.level == "warning" and "B/USDT" in state.detail
    assert cap.capture_state(_status(T0 + 11 * MIN), T0 + 12 * MIN, CFG).level == "ok"


def test_report_lists_silent_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from trading_system.__main__ import main

    monkeypatch.delenv("DATABASE_URL", raising=False)
    status = tmp_path / "capture/status.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps(_status(T0) | {"silent_pairs": ["B/USDT"]}))
    assert main(["ops", "capture-report", "--root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["silent_pairs"] == ["B/USDT"]


def test_watchdog_reconnects_when_no_data_for_sixty_seconds(tmp_path: Path) -> None:
    clock = Clock(T0)
    source = FakeSource(clock, per_connection=10_000, messages=False)  # only idle ticks
    _run(tmp_path, clock, source, lambda: (["BTC/USDT"], "universe"), T0 + 5 * MIN)
    assert len(source.connections) >= 3
    # a healthy connection (messages every second) is never cut
    clock2 = Clock(T0)
    ok = FakeSource(clock2, per_connection=10_000)
    _run(tmp_path / "ok", clock2, ok, lambda: (["BTC/USDT"], "universe"), T0 + 5 * MIN)
    assert len(ok.connections) == 1


def test_source_call_failure_reconnects_with_backoff(tmp_path: Path) -> None:
    clock = Clock(T0)
    inner = FakeSource(clock, per_connection=10_000)
    calls: list[int] = []

    def source(streams: Sequence[str]) -> Iterator[Mapping[str, Any] | None]:
        calls.append(1)
        if len(calls) <= 3:
            raise ConnectionError("refused")
        return inner(streams)

    sleeps = _run(tmp_path, clock, source, lambda: (["BTC/USDT"], "universe"), T0 + 3 * MIN)  # type: ignore[arg-type]
    assert sleeps[:3] == [1, 2, 4]
    assert len(inner.connections) == 1


def test_book_write_failure_leaves_no_minutes_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = datetime(2026, 12, 14, 23, 58, tzinfo=UTC)  # spans two UTC days
    agg = cap.MinuteAggregator(["BTC/USDT"])
    for i in range(4):
        full(agg, "BTCUSDT", start + i * MIN + timedelta(seconds=3))
    writer = cap.CaptureWriter(tmp_path, CFG)
    writer.add(agg.close_until(start + 4 * MIN + timedelta(seconds=5)))
    real = cap._atomic_write

    def boom(path: Path, data: bytes) -> None:
        if "book" in path.parts and "date=2026-12-15" in path.parts:
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(cap, "_atomic_write", boom)
    with pytest.raises(OSError, match="disk full"):
        writer.flush(start + 4 * MIN)
    assert list((tmp_path / "capture/minutes").rglob("*.parquet")) == []
    assert cap.capture_uptime(tmp_path, start, start + 4 * MIN) == 0.0
    assert writer.last_written is None


def test_unreadable_status_derives_started_at_from_files(tmp_path: Path) -> None:
    first = T0 - timedelta(days=2)
    writer = cap.CaptureWriter(tmp_path, CFG, now=T0)
    writer.add(_minutes(first, 30))
    writer.flush(first + 30 * MIN)
    writer.write_status(first + 30 * MIN, ["BTC/USDT"], "universe")
    (tmp_path / "capture/status.json").write_text("{not json")
    again = cap.CaptureWriter(tmp_path, CFG, now=T0)
    assert again.started_at == first  # the earliest file, not now
    assert again.daily == {first.date().isoformat(): 30}
    assert again.last_complete == first + 29 * MIN
    again.write_status(T0, ["BTC/USDT"], "universe")
    status = json.loads((tmp_path / "capture/status.json").read_text())
    assert status["started_at"] == first.isoformat()
    assert cap.CaptureWriter(tmp_path / "empty", CFG, now=T0).started_at is None


def test_reconnect_after_outage_needs_all_pairs_for_ten_minutes() -> None:
    pairs = ["A/USDT", "B/USDT", "C/USDT"]
    agg = cap.MinuteAggregator(pairs)
    _stream(agg, ["AUSDT", "BUSDT"], 0, 15)  # C silent by minute 10
    assert agg.close_until(T0 + 15 * MIN + timedelta(seconds=5))[-1].silent == ["CUSDT"]
    back = 45  # 30-minute outage: minutes 15..44 have nothing
    agg.reset_silence(T0 + back * MIN)  # a new connection
    _stream(agg, ["AUSDT", "BUSDT"], back, back + 12)
    got = agg.close_until(T0 + (back + 12) * MIN + timedelta(seconds=5))[30:]
    assert all(not m.complete and m.silent == [] and m.expected == 3 for m in got[:10])
    assert got[10].silent == ["CUSDT"] and got[10].complete


def test_outage_without_reconnect_call_also_resets_silence() -> None:
    agg = cap.MinuteAggregator(["A/USDT", "B/USDT"])
    _stream(agg, ["AUSDT"], 0, 12)  # B silent
    _stream(agg, ["AUSDT"], 40, 45)  # gap of 28 minutes, then only A again
    got = agg.close_until(T0 + 45 * MIN + timedelta(seconds=5))
    assert all(m.silent == [] and not m.complete for m in got[12:])


def test_newly_added_pair_is_expected_for_its_first_ten_minutes() -> None:
    old = cap.MinuteAggregator(["A/USDT", "B/USDT"])
    _stream(old, ["AUSDT", "BUSDT"], 0, 20)
    old.close_until(T0 + 20 * MIN + timedelta(seconds=5))
    fresh = cap.MinuteAggregator(["A/USDT", "B/USDT", "C/USDT"], start=old.next_minute)
    fresh.inherit(old)
    _stream(fresh, ["AUSDT", "BUSDT"], 20, 32)
    got = fresh.close_until(T0 + 32 * MIN + timedelta(seconds=5))
    assert all(m.silent == [] and m.expected == 3 and not m.complete for m in got[:10])
    assert got[10].silent == ["CUSDT"] and got[10].complete
