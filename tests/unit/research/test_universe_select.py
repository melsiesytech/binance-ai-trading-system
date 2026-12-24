from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from research.helpers import FakeFetch, put_hourly
from trading_system.research.config import UniverseConfig, load_research_data_config
from trading_system.research.data.archive import ArchiveFile
from trading_system.research.data.fetch import FetchError
from trading_system.research.data.store import ResearchStore
from trading_system.research.data.sync import Manifest, ManifestEntry
from trading_system.research.universe.metrics import StopFn
from trading_system.research.universe.report import render_markdown, report
from trading_system.research.universe.select import (
    EXCHANGE_INFO_URL,
    UNIVERSE_CODE_VERSION,
    LiveInputs,
    UniverseError,
    UniverseSelection,
    archive_ready,
    backfill,
    candidates,
    fetch_live_inputs,
    load_selection,
    publish_current,
    save_selection,
    select_universe,
    universe_members,
    verify,
    week_start,
)

ROOT = Path(__file__).resolve().parents[3]
START = datetime(2023, 1, 2, tzinfo=UTC)  # a Monday
AS_OF = datetime(2024, 1, 8, tzinfo=UTC)  # a Monday, 371 days after START
WEEK = AS_OF.date()
QV = 1e6  # hourly quote volume: 24M USDT a day, above the 20M threshold
TAGGED_AT = 1704067200000  # 2024-01-01 00:00 UTC in ms


def _shipped() -> UniverseConfig:
    return load_research_data_config(ROOT / "config" / "research" / "data.yaml").universe


def _cfg() -> UniverseConfig:
    """The shipped values with a 10% cost cap, so the cost criterion stays tested (D-99)."""
    return _shipped().model_copy(update={"max_cost_to_stop": Decimal("0.10")})


def _stops(value: float = 0.05) -> StopFn:
    def fn(k1h: pd.DataFrame) -> pd.Series:
        return pd.Series(value, index=pd.DatetimeIndex(pd.to_datetime(k1h["known_at"], utc=True)))

    return fn


def _sym(i: int) -> str:
    return f"C{i:02d}USDT"


def _eligible(store: ResearchStore, symbol: str, qv: float = QV, end: datetime = AS_OF) -> None:
    put_hourly(store, symbol, START, end, quote_volume=qv)


def _live(symbols: list[str], notices: Mapping[str, str] | None = None) -> LiveInputs:
    return LiveInputs(trading=frozenset(symbols), notices=dict(notices or {}))


def _row(sel: UniverseSelection, symbol: str) -> Any:
    return next(r for r in sel.rows if r.symbol == symbol)


# --- weeks ------------------------------------------------------------------------------


def test_week_start() -> None:
    assert week_start(datetime(2024, 1, 10, 15, 30, tzinfo=UTC)) == AS_OF
    assert week_start(AS_OF) == AS_OF
    assert week_start(AS_OF - timedelta(microseconds=1)) == AS_OF - timedelta(days=7)
    with pytest.raises(ValueError):
        week_start(datetime(2024, 1, 10))


# --- selection --------------------------------------------------------------------------


def test_top_30_by_volume(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for i in range(40):
        _eligible(store, _sym(i), qv=QV + i * 1e4)
    put_hourly(store, "TIEAUSDT", START, AS_OF, quote_volume=QV + 35 * 1e4)  # ties with C35
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    expected = [_sym(i) for i in range(39, 35, -1)] + ["C35USDT", "TIEAUSDT"]
    expected += [_sym(i) for i in range(34, 10, -1)]
    assert sel.selected == expected[:30]
    assert len(sel.selected) == 30
    dropped = [r for r in sel.rows if not r.selected]
    assert len(dropped) == 11 and all(r.reasons == ["rank"] for r in dropped)
    assert all(r.rank is not None and r.rank > 30 for r in dropped)
    assert [_row(sel, s).rank for s in sel.selected] == list(range(1, 31))
    assert all(r.reasons == [] for r in sel.rows if r.selected)
    assert sel.week == WEEK and sel.as_of == AS_OF and not sel.live
    assert sel.code_version == UNIVERSE_CODE_VERSION == "9.1"
    assert all(r.known_at == AS_OF and r.known_at.tzinfo is not None for r in sel.rows)


def test_fewer_than_30_eligible_not_padded(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for i in range(12):
        _eligible(store, _sym(i), qv=QV + i * 1e4)
    for i in range(3):  # 12M a day
        put_hourly(store, f"LOWV{i}USDT", START, AS_OF, quote_volume=5e5)
    for i in range(2):  # listed 100 days ago
        put_hourly(store, f"YOUNG{i}USDT", AS_OF - timedelta(days=100), AS_OF, quote_volume=QV)
    for i in range(2):  # a 7-hour gap in the last year
        gap = [AS_OF - timedelta(days=50) + timedelta(hours=h) for h in range(7)]
        put_hourly(store, f"GAPPY{i}USDT", START, AS_OF, quote_volume=QV, skip=gap)
    for i in range(2):  # a ~1% Corwin-Schultz spread: cost 1.3% > 10% of a 5% stop
        put_hourly(store, f"WIDE{i}USDT", START, AS_OF, quote_volume=QV, range_pct=0.005)
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    assert sel.selected == [_sym(i) for i in range(11, -1, -1)]
    r = report(sel, None)
    assert r["size"] == 12
    assert r["failures"] == {
        "not_trading": 0,
        "notice": 0,
        "insufficient_data": 0,
        "volume": 3,
        "listing_age": 2,
        "data_quality": 2,
        "cost": 2,
        "rank": 0,
    }
    assert any("never padded" in n for n in r["notes"])


def test_metrics_evaluated_cheap_first(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    put_hourly(store, "LOWVUSDT", START, AS_OF, quote_volume=5e5)
    put_hourly(store, "YOUNGUSDT", AS_OF - timedelta(days=100), AS_OF, quote_volume=QV)
    calls: list[str] = []

    def stops(k1h: pd.DataFrame) -> pd.Series:
        calls.append(str(k1h["symbol"].iloc[0]))
        return _stops()(k1h)

    sel = select_universe(store, AS_OF, _cfg(), stops)
    low = _row(sel, "LOWVUSDT")
    assert low.reasons == ["volume"]
    assert low.metrics.median_quote_volume == pytest.approx(12e6)
    assert low.metrics.listed_days is None and low.metrics.missing_share is None
    assert low.metrics.cost is None and low.metrics.stop_distance is None
    young = _row(sel, "YOUNGUSDT")
    assert young.reasons == ["listing_age"] and young.metrics.listed_days == 100
    assert young.metrics.missing_share is None
    assert calls == []  # the expensive stop distances were never computed


def test_selection_never_opens_the_whole_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One view over every stored file needs more than 2 GB at full archive size: selection,
    readiness and backfill must read symbol by symbol."""
    store = ResearchStore(tmp_path)
    for i in range(3):
        put_hourly(store, _sym(i), START, AS_OF, quote_volume=QV)
    opened: list[list[str]] = []
    real = ResearchStore._open

    def spy(self: ResearchStore, as_of: datetime, files: dict[str, list[str]], macro: bool) -> Any:
        opened.append([f for name, fs in files.items() if name == "klines_1h" for f in fs])
        return real(self, as_of, files, macro)

    monkeypatch.setattr(ResearchStore, "_open", spy)
    assert candidates(store, AS_OF) == [_sym(i) for i in range(3)]
    archive_ready(store, AS_OF)
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    assert backfill(store, _cfg(), _stops(), WEEK, WEEK)[0].sha256 == sel.sha256
    assert opened, "nothing was read"
    assert all(len({Path(f).parts[-3] for f in fs}) <= 1 for fs in opened)


def test_candidates_need_recent_candles(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "OLDUSDT", end=AS_OF - timedelta(days=8))
    _eligible(store, "RECENTUSDT", end=AS_OF - timedelta(days=6))
    _eligible(store, "NOWUSDT")
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    assert sorted(r.symbol for r in sel.rows) == ["NOWUSDT", "RECENTUSDT"]
    assert candidates(store, AS_OF) == ["NOWUSDT", "RECENTUSDT"]
    assert candidates(ResearchStore(tmp_path / "empty"), AS_OF) == []
    assert _row(sel, "RECENTUSDT").reasons == ["insufficient_data"]  # no full 30-day window
    assert sel.selected == ["NOWUSDT"]


def test_past_universe_reproducible(tmp_path: Path) -> None:
    roots = [tmp_path / "a", tmp_path / "b"]
    results = []
    for root in roots:
        store = ResearchStore(root)
        for i in range(5):
            _eligible(store, _sym(i), qv=QV + i * 1e4, end=AS_OF + timedelta(days=21))
        results.append(backfill(store, _cfg(), _stops(), WEEK, WEEK + timedelta(days=21)))
    a, b = results
    assert [s.week for s in a] == [WEEK + timedelta(days=7 * i) for i in range(4)]
    assert [s.sha256 for s in a] == [s.sha256 for s in b]
    for sel in a:
        rel = Path("universe") / f"week={sel.week.isoformat()}" / "data.parquet"
        assert (roots[0] / rel).read_bytes() == (roots[1] / rel).read_bytes()
    store = ResearchStore(roots[0])
    before = {p: p.read_bytes() for p in roots[0].glob("universe/**/*.parquet")}
    again = backfill(store, _cfg(), _stops(), WEEK, WEEK + timedelta(days=21))
    assert [s.sha256 for s in again] == [s.sha256 for s in a]
    assert {p: p.read_bytes() for p in roots[0].glob("universe/**/*.parquet")} == before
    loaded = load_selection(store, WEEK)
    assert loaded == a[0]
    assert load_selection(store, WEEK - timedelta(days=7)) is None


def test_backfill_matches_single_week_selection(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for i in range(4):
        _eligible(store, _sym(i), qv=QV + i * 1e4, end=AS_OF + timedelta(days=14))
    put_hourly(store, "WIDEUSDT", START, AS_OF + timedelta(days=14), range_pct=0.005)
    sels = backfill(store, _cfg(), _stops(), WEEK, WEEK + timedelta(days=14))
    for sel in sels:
        as_of = datetime(sel.week.year, sel.week.month, sel.week.day, tzinfo=UTC)
        assert select_universe(store, as_of, _cfg(), _stops()) == sel


def test_future_data_does_not_change_past_universe(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for i in range(3):
        _eligible(store, _sym(i), qv=QV + i * 1e4)
    put_hourly(store, "LATEUSDT", START, AS_OF, quote_volume=5e5)
    (first,) = backfill(store, _cfg(), _stops(), WEEK, WEEK)
    # later candles (also inside the same month file) with huge volume and wide ranges
    put_hourly(store, "LATEUSDT", AS_OF, AS_OF + timedelta(days=40), quote_volume=1e9)
    put_hourly(store, _sym(0), AS_OF, AS_OF + timedelta(days=40), range_pct=0.05)
    put_hourly(store, "NEWUSDT", AS_OF, AS_OF + timedelta(days=40), quote_volume=1e9)
    again = select_universe(store, AS_OF, _cfg(), _stops())
    assert again.sha256 == first.sha256 and again == first
    (re_run,) = backfill(store, _cfg(), _stops(), WEEK, WEEK)  # verified, not changed
    assert re_run.sha256 == first.sha256


def test_delisted_pair_in_past_universe(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    put_hourly(store, "GONEUSDT", START - timedelta(days=7), datetime(2024, 6, 15, tzinfo=UTC))
    _eligible(store, "BTCUSDT", end=datetime(2024, 7, 1, tzinfo=UTC))
    jan = select_universe(store, datetime(2024, 1, 1, tzinfo=UTC), _cfg(), _stops())
    assert "GONEUSDT" in jan.selected
    jul = select_universe(store, datetime(2024, 7, 1, tzinfo=UTC), _cfg(), _stops())
    assert "GONEUSDT" not in {r.symbol for r in jul.rows}
    assert jul.selected == ["BTCUSDT"]


def test_notice_excludes_pair(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for s in ("AAAUSDT", "BBBUSDT"):
        _eligible(store, s)
    live = _live(["AAAUSDT", "BBBUSDT"], {"BBBUSDT": "Binance Will Add BBB to Monitoring Tag"})
    sel = select_universe(store, AS_OF, _cfg(), _stops(), live)
    assert sel.live and sel.selected == ["AAAUSDT"]
    bbb = _row(sel, "BBBUSDT")
    assert bbb.reasons == ["notice"] and bbb.notice is not None and "Monitoring" in bbb.notice
    assert bbb.monitoring_tag_known and not bbb.selected


def test_not_trading_excluded(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for s in ("AAAUSDT", "BBBUSDT"):
        _eligible(store, s)
    sel = select_universe(store, AS_OF, _cfg(), _stops(), _live(["AAAUSDT"]))
    assert sel.selected == ["AAAUSDT"]
    assert _row(sel, "BBBUSDT").reasons == ["not_trading"]


def _exchange_info(statuses: Mapping[str, str]) -> bytes:
    return json.dumps(
        {"symbols": [{"symbol": s, "status": st} for s, st in statuses.items()]}
    ).encode()


def _announcements(*articles: tuple[str, int]) -> dict[str, Any]:
    return {
        "success": True,
        "data": {
            "catalogs": [
                {
                    "catalogId": 161,
                    "articles": [
                        {"title": t, "code": f"c{i}", "releaseDate": ms}
                        for i, (t, ms) in enumerate(articles)
                    ],
                }
            ]
        },
    }


def test_fetch_live_inputs_parses_status_and_recent_notices() -> None:
    fetch = FakeFetch(
        {
            EXCHANGE_INFO_URL: _exchange_info(
                {"AAAUSDT": "TRADING", "BBBUSDT": "BREAK", "CCCUSDT": "TRADING"}
            )
        }
    )
    old = TAGGED_AT - 400 * 86_400_000
    payload = _announcements(
        ("Binance Will Delist CCC on 2024-01-10", TAGGED_AT),
        ("Binance Will Delist AAA on 2022-12-01", old),
    )
    live = fetch_live_inputs(
        fetch,
        lambda: payload,
        ["AAAUSDT", "BBBUSDT", "CCCUSDT"],
        datetime(2024, 1, 8, tzinfo=UTC),
        timedelta(days=180),
    )
    assert live.trading == frozenset({"AAAUSDT", "CCCUSDT"})
    assert set(live.notices) == {"CCCUSDT"} and "Delist CCC" in live.notices["CCCUSDT"]


@pytest.mark.parametrize(
    "case", ["fetch_error", "bad_json", "no_symbols", "announcements_error", "bad_payload"]
)
def test_fetch_live_inputs_fails_closed(case: str) -> None:
    good = _exchange_info({"AAAUSDT": "TRADING"})
    body = {"bad_json": b"<html>", "no_symbols": b'{"symbols": []}'}.get(case, good)
    fetch = FakeFetch({} if case == "fetch_error" else {EXCHANGE_INFO_URL: body})

    def announcements() -> Mapping[str, Any]:
        if case == "announcements_error":
            raise FetchError("timeout")
        if case == "bad_payload":
            return {"success": False}
        return _announcements(("Binance Will Delist XYZ", TAGGED_AT))

    with pytest.raises(UniverseError):
        fetch_live_inputs(fetch, announcements, ["AAAUSDT"], AS_OF, timedelta(days=180))


def test_live_fetch_failure_publishes_nothing(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT")
    sel = select_universe(store, AS_OF, _cfg(), _stops(), _live(["AAAUSDT"]))
    path = publish_current(store, sel)
    before = path.read_bytes()
    with pytest.raises(UniverseError):
        fetch_live_inputs(FakeFetch(), lambda: {}, ["AAAUSDT"], AS_OF, timedelta(days=180))
    assert path.read_bytes() == before
    assert json.loads(before) == {"week": "2024-01-08", "pairs": ["AAA/USDT"], "sha256": sel.sha256}


def test_publish_refuses_non_live_selection(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT")
    with pytest.raises(UniverseError):
        publish_current(store, select_universe(store, AS_OF, _cfg(), _stops()))
    assert not (tmp_path / "universe" / "current.json").exists()


def test_changed_past_universe_refused(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for i in range(3):
        _eligible(store, _sym(i), qv=QV + i * 1e4)
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    path = save_selection(store, sel)
    assert path == tmp_path / "universe" / "week=2024-01-08" / "data.parquet"
    assert save_selection(store, sel) == path  # same sha: no-op
    before = path.read_bytes()
    put_hourly(store, _sym(0), START, AS_OF, quote_volume=5e5)  # the archive "changed"
    changed = select_universe(store, AS_OF, _cfg(), _stops())
    assert changed.sha256 != sel.sha256
    with pytest.raises(UniverseError, match="past universe changed"):
        save_selection(store, changed)
    (kept,) = backfill(store, _cfg(), _stops(), WEEK, WEEK)  # stored weeks are skipped
    assert kept == sel
    assert path.read_bytes() == before


def test_stored_universe_is_point_in_time(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT")
    save_selection(store, select_universe(store, AS_OF, _cfg(), _stops()))
    con = store.connect(AS_OF)
    rows = con.execute("SELECT symbol, selected, week FROM universe").fetchall()
    assert rows == [("AAAUSDT", True, WEEK)]
    con = store.connect(AS_OF - timedelta(seconds=1))
    assert con.execute("SELECT count(*) FROM universe").fetchone() == (0,)


def test_captured_spread_replaces_estimate(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    put_hourly(store, "WIDEUSDT", START, AS_OF, quote_volume=QV, range_pct=0.005)
    minutes = pd.date_range(AS_OF - timedelta(days=7), AS_OF, freq="min", inclusive="left")
    covered = minutes[: int(len(minutes) * 0.8)]
    out = tmp_path / "capture"
    (out / "minutes").mkdir(parents=True)
    (out / "book").mkdir(parents=True)
    frame = pd.DataFrame({"minute": covered.astype("datetime64[ns, UTC]")})
    frame["known_at"] = frame["minute"] + pd.Timedelta(minutes=1)
    m = frame.assign(expected=1, book_pairs=1, depth_pairs=1, complete=True)
    m.to_parquet(out / "minutes" / "data.parquet", index=False)
    b = frame.assign(symbol="WIDEUSDT", spread_bps_mean=2.0)
    b.to_parquet(out / "book" / "data.parquet", index=False)
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    wide = _row(sel, "WIDEUSDT")
    assert wide.metrics.spread_source == "capture"
    assert wide.metrics.spread == pytest.approx(2e-4)
    assert sel.selected == ["WIDEUSDT"]
    # one minute short of 80% coverage: back to Corwin-Schultz, and the cost rule fails
    m.iloc[1:].to_parquet(out / "minutes" / "data.parquet", index=False)
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    assert _row(sel, "WIDEUSDT").metrics.spread_source == "corwin_schultz"
    assert _row(sel, "WIDEUSDT").reasons == ["cost"]


def test_weekly_report_lists_in_and_out_with_reasons(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    nxt = AS_OF + timedelta(days=7)
    for s in ("AAAUSDT", "BBBUSDT"):
        _eligible(store, s, end=nxt)
    # CCC: volume collapses 10 days before week 1 (median still high), low for 17 of 30 by week 2
    put_hourly(store, "CCCUSDT", START, AS_OF - timedelta(days=10), quote_volume=QV)
    put_hourly(store, "CCCUSDT", AS_OF - timedelta(days=10), nxt, quote_volume=1e3)
    # DDD: volume rises 14 days before week 1 (median still low), high for 21 of 30 by week 2
    put_hourly(store, "DDDUSDT", START, AS_OF - timedelta(days=14), quote_volume=5e5)
    put_hourly(store, "DDDUSDT", AS_OF - timedelta(days=14), nxt, quote_volume=3e6)
    put_hourly(store, "EEEUSDT", START, AS_OF, quote_volume=QV)  # no candles after week 1
    first, second = backfill(store, _cfg(), _stops(), WEEK, nxt.date())
    assert first.selected == ["AAAUSDT", "BBBUSDT", "CCCUSDT", "EEEUSDT"]
    assert _row(first, "DDDUSDT").reasons == ["volume"]
    assert second.selected == ["DDDUSDT", "AAAUSDT", "BBBUSDT"]
    r = report(second, first)
    assert r["previous_week"] == "2024-01-08" and r["week"] == "2024-01-15"
    assert r["entered"] == [{"symbol": "DDDUSDT", "pair": "DDD/USDT", "rank": 1}]
    assert r["left"] == [
        {"symbol": "CCCUSDT", "pair": "CCC/USDT", "reasons": ["volume"]},
        {"symbol": "EEEUSDT", "pair": "EEE/USDT", "reasons": ["not_candidate"]},
    ]
    assert r["failures"]["volume"] == 1
    assert any("monitoring" in n.lower() for n in r["notes"])
    assert any("provisional" in n.lower() for n in r["notes"])
    md = render_markdown(r)
    assert "DDD/USDT" in md and "CCC/USDT" in md and "volume" in md and "not_candidate" in md
    assert "provisional" in md.lower()
    live = select_universe(
        store, nxt, _cfg(), _stops(), _live(["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"])
    )
    assert not any("monitoring" in n.lower() for n in report(live, first)["notes"])


def test_universe_members_union(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    assert universe_members(store) == []
    nxt = AS_OF + timedelta(days=7)
    _eligible(store, "AAAUSDT", end=nxt)
    put_hourly(store, "BBBUSDT", START, AS_OF, quote_volume=QV)  # only in week 1
    put_hourly(store, "LOWVUSDT", START, nxt, quote_volume=5e5)  # never selected
    backfill(store, _cfg(), _stops(), WEEK, nxt.date())
    assert universe_members(store) == ["AAAUSDT", "BBBUSDT"]


def test_backfill_starts_on_a_monday(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT", end=AS_OF + timedelta(days=7))
    sels = backfill(store, _cfg(), _stops(), date(2024, 1, 3), date(2024, 1, 15))
    assert [s.week for s in sels] == [date(2024, 1, 8), date(2024, 1, 15)]


def test_days_count_only_once_known(tmp_path: Path) -> None:
    """A candle published late (known_at after as_of) is not used, even if its day is
    complete in the stored file."""
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT", end=AS_OF)
    month = store.read_month("1h", "AAAUSDT", "2024-01")
    assert month is not None
    late = pd.to_datetime(month["open_time"], utc=True) >= AS_OF - timedelta(days=3)
    month.loc[late, "known_at"] = pd.Timestamp(AS_OF + timedelta(days=1))
    store.write_klines("1h", "AAAUSDT", "2024-01", month)
    row = _row(select_universe(store, AS_OF, _cfg(), _stops()), "AAAUSDT")
    assert row.reasons == ["insufficient_data"] and row.metrics.median_quote_volume is None


def test_tampered_store_does_not_verify(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT")
    path = save_selection(store, select_universe(store, AS_OF, _cfg(), _stops()))
    table = pq.read_table(path)
    flipped = table.set_column(
        table.schema.get_field_index("selected"), "selected", [[False]]
    ).replace_schema_metadata(table.schema.metadata)
    pq.write_table(flipped, path)
    with pytest.raises(UniverseError, match="does not verify"):
        load_selection(store, WEEK)


def test_backfill_keeps_a_stored_live_week(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT")
    live = select_universe(store, AS_OF, _cfg(), _stops(), _live(["AAAUSDT"]))
    save_selection(store, live)
    (kept,) = backfill(store, _cfg(), _stops(), WEEK, WEEK)
    assert kept == live and kept.live and kept.selected == ["AAAUSDT"]


# --- review fix round 1 ---------------------------------------------------------------------


def _ingest(store: ResearchStore, symbol: str, period: str = "2024-01-07") -> None:
    """Record the archive file for ``period`` (a day, or a month if 7 characters) as ingested."""
    kind = "monthly" if len(period) == 7 else "daily"
    f = ArchiveFile(symbol, "1h", kind, period)  # type: ignore[arg-type]
    Manifest(store.root).append(
        ManifestEntry(
            url=f.url,
            symbol=symbol,
            interval="1h",
            kind=kind,
            period=period,
            status="ingested",
            zip_sha256="0" * 64,
            rows=24,
            first_open=None,
            last_open=None,
            detail="",
            recorded_at=AS_OF,
        )
    )


def test_archive_ready_needs_the_last_day_of_every_candidate(tmp_path: Path) -> None:
    """Ready when every candidate has a candle on the last complete day before as_of and that
    day's archive file is ingested."""
    store = ResearchStore(tmp_path)
    assert archive_ready(store, AS_OF).ready is False  # no store at all
    put_hourly(store, "ETHUSDT", START, AS_OF)
    assert archive_ready(store, AS_OF).ready is False  # candles, but Sunday not ingested
    _ingest(store, "ETHUSDT")
    status = archive_ready(store, AS_OF)
    assert status.ready is True and status.candidates == 1 and status.missing == []
    assert status.day == date(2024, 1, 7)
    put_hourly(store, "BTCUSDT", START, AS_OF - timedelta(days=1))  # no Sunday candle
    _ingest(store, "BTCUSDT")
    status = archive_ready(store, AS_OF)
    assert status.ready is False and status.missing == ["BTCUSDT"] and status.candidates == 2
    put_hourly(store, "BTCUSDT", AS_OF - timedelta(days=1), AS_OF)
    assert archive_ready(store, AS_OF).ready is True
    assert archive_ready(store, AS_OF + timedelta(days=1)).ready is False  # Monday not stored


def test_archive_ready_with_an_exchange_wide_missing_hour(tmp_path: Path) -> None:
    """A Sunday hour missing for every pair is the data-quality rule's job: still ready."""
    store = ResearchStore(tmp_path)
    hole = [AS_OF - timedelta(hours=10)]
    for sym in ("BTCUSDT", "ETHUSDT"):
        put_hourly(store, sym, START, AS_OF, skip=hole)
        _ingest(store, sym)
    status = archive_ready(store, AS_OF)
    assert status.ready is True and status.missing == []


def test_archive_ready_accepts_the_monthly_file(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    put_hourly(store, "BTCUSDT", START, AS_OF)
    _ingest(store, "BTCUSDT", "2024-01")
    assert archive_ready(store, AS_OF).ready is True


def test_archive_ready_ignores_refused_and_unknown_candles(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    put_hourly(store, "BTCUSDT", START, AS_OF)
    f = ArchiveFile("BTCUSDT", "1h", "daily", "2024-01-07")
    Manifest(store.root).append(
        ManifestEntry(
            url=f.url,
            symbol="BTCUSDT",
            interval="1h",
            kind="daily",
            period="2024-01-07",
            status="refused",
            zip_sha256=None,
            rows=0,
            first_open=None,
            last_open=None,
            detail="bad checksum",
            recorded_at=AS_OF,
        )
    )
    assert archive_ready(store, AS_OF).ready is False  # refused is not ingested
    late = ResearchStore(tmp_path / "late")
    put_hourly(late, "BTCUSDT", START, AS_OF)
    _ingest(late, "BTCUSDT")
    month = late.read_month("1h", "BTCUSDT", "2024-01")
    assert month is not None
    sunday = pd.to_datetime(month["open_time"], utc=True) >= AS_OF - timedelta(days=1)
    month.loc[sunday, "known_at"] = pd.Timestamp(AS_OF + timedelta(hours=2))
    late.write_klines("1h", "BTCUSDT", "2024-01", month)
    assert archive_ready(late, AS_OF).ready is False  # no Sunday candle known by as_of


def test_archive_ready_after_24h_with_95_percent_lists_stragglers(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for i in range(19):
        put_hourly(store, _sym(i), AS_OF - timedelta(days=3), AS_OF)
        _ingest(store, _sym(i))
    # Sunday's daily file not ingested yet (candles from an earlier file only)
    put_hourly(store, "LATEUSDT", AS_OF - timedelta(days=3), AS_OF - timedelta(hours=5))
    early = archive_ready(store, AS_OF, AS_OF + timedelta(hours=4))
    assert early.ready is False and early.missing == ["LATEUSDT"]
    edge = archive_ready(store, AS_OF, AS_OF + timedelta(hours=24))  # not yet > 24 h
    assert edge.ready is False
    late = archive_ready(store, AS_OF, AS_OF + timedelta(hours=25))
    assert late.ready is True and late.candidates == 20 and late.missing == ["LATEUSDT"]
    put_hourly(store, "LATE2USDT", AS_OF - timedelta(days=3), AS_OF - timedelta(hours=5))
    below = archive_ready(store, AS_OF, AS_OF + timedelta(days=3))  # 19 of 21 < 95%
    assert below.ready is False and below.missing == ["LATE2USDT", "LATEUSDT"]


def test_straggler_note_names_the_day(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT")
    sel = select_universe(store, AS_OF, _cfg(), _stops(), _live(["AAAUSDT"]))
    notes = report(sel, None, stragglers=["LATEUSDT"])["notes"]
    assert any(
        f"no ingested archive file for {AS_OF.date() - timedelta(days=1)}" in n for n in notes
    )


def test_report_lists_archive_stragglers(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT")
    sel = select_universe(store, AS_OF, _cfg(), _stops(), _live(["AAAUSDT"]))
    r = report(sel, None, stragglers=["LATEUSDT"])
    assert r["archive_stragglers"] == ["LATEUSDT"]
    assert any("LATE/USDT" in n and "straggler" in n.lower() for n in r["notes"])
    assert "LATE/USDT" in render_markdown(r)
    assert any("no ingested archive file for 2024-01-07" in n for n in r["notes"])
    assert report(sel, None)["archive_stragglers"] == []


def test_empty_live_selection_is_not_saved_or_published(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT")
    empty = select_universe(store, AS_OF, _cfg(), _stops(), _live([]))  # nothing trading
    assert empty.live and empty.selected == []
    with pytest.raises(UniverseError, match="empty"):
        save_selection(store, empty)
    with pytest.raises(UniverseError, match="empty"):
        publish_current(store, empty)
    assert not (tmp_path / "universe").exists()


def test_relisted_symbol_counts_from_relisting_in_selection(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    relisted = AS_OF - timedelta(days=200)
    put_hourly(store, "RELUSDT", START, AS_OF - timedelta(days=300))  # delisted
    put_hourly(store, "RELUSDT", relisted, AS_OF)  # relisted 200 days ago
    _eligible(store, "OKUSDT")
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    row = _row(sel, "RELUSDT")
    assert row.reasons == ["listing_age"] and row.metrics.listed_days == 200
    assert sel.selected == ["OKUSDT"]


def _random_walk(hours: int) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, hours)))
    opens = pd.date_range(START, periods=hours, freq="h")
    df = pd.DataFrame({"open_time": opens.astype("datetime64[ns, UTC]")})
    df["close_time"] = df["open_time"] + pd.Timedelta(hours=1)
    df["known_at"] = df["close_time"]
    prev = np.concatenate([[100.0], close[:-1]])
    df["open"] = prev
    df["close"] = close
    df["high"] = np.maximum(prev, close) * (1 + np.abs(rng.normal(0, 0.003, hours)))
    df["low"] = np.minimum(prev, close) * (1 - np.abs(rng.normal(0, 0.003, hours)))
    df["volume"] = 1000.0
    df["quote_volume"] = df["volume"] * close
    df["trades"] = 100
    df["taker_buy_base"] = 500.0
    df["taker_buy_quote"] = df["quote_volume"] / 2
    return df


def test_library_stops_on_full_history_equal_prefix_at_as_of() -> None:
    """Causality: the library stop series computed once over the whole history and sliced at
    ``as_of`` equals the series computed on the history that ends at ``as_of`` (same first
    candle). So selection and backfill may compute it once per pair.

    The 1R median still depends on where the stored history starts (more history, more
    warm-up); Task 10 records that in D-47/D-48."""
    from trading_system.research.universe.metrics import library_stop_distances
    from trading_system.strategies.registry import load_registry

    stops = library_stop_distances(load_registry(ROOT / "config" / "strategies"))
    df = _random_walk(6000)
    full = stops(df)
    assert len(full) > 20  # the check is not vacuous
    for cut in (3000, 4500, 5900):
        as_of = pd.Timestamp(df["known_at"].iloc[cut - 1])
        prefix = stops(df[df["known_at"] <= as_of].reset_index(drop=True))
        sliced = full[pd.DatetimeIndex(full.index) <= as_of]
        pd.testing.assert_series_equal(prefix, sliced, check_exact=True)


# --- backfill skips stored weeks, verify recomputes them ------------------------------------


def test_backfill_skips_stored_weeks_without_recomputing(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for i in range(3):
        _eligible(store, _sym(i), qv=QV + i * 1e4, end=AS_OF + timedelta(days=14))
    first = backfill(store, _cfg(), _stops(), WEEK, WEEK + timedelta(days=7))
    calls: list[int] = []

    def counting(k1h: pd.DataFrame) -> pd.Series:
        calls.append(1)
        return _stops()(k1h)

    again = backfill(store, _cfg(), counting, WEEK, WEEK + timedelta(days=14))
    assert again[:2] == first and len(again) == 3  # two skipped, one new
    assert calls  # only the new week was evaluated
    calls.clear()
    assert backfill(store, _cfg(), counting, WEEK, WEEK + timedelta(days=14)) == again
    assert calls == []  # everything stored: nothing recomputed


def test_backfill_still_verifies_stored_weeks_on_load(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT")
    (sel,) = backfill(store, _cfg(), _stops(), WEEK, WEEK)
    path = tmp_path / "universe" / f"week={sel.week}" / "data.parquet"
    table = pq.read_table(path)
    flipped = table.set_column(
        table.schema.get_field_index("selected"), "selected", [[False]]
    ).replace_schema_metadata(table.schema.metadata)
    pq.write_table(flipped, path)
    with pytest.raises(UniverseError, match="does not verify"):
        backfill(store, _cfg(), _stops(), WEEK, WEEK)


def test_verify_reports_changed_weeks_and_never_rewrites(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for i in range(3):
        _eligible(store, _sym(i), qv=QV + i * 1e4, end=AS_OF + timedelta(days=14))
    sels = backfill(store, _cfg(), _stops(), WEEK, WEEK + timedelta(days=14))
    assert verify(store, _cfg(), _stops(), WEEK, WEEK + timedelta(days=14)) == []
    files = {p: p.read_bytes() for p in tmp_path.glob("universe/**/*.parquet")}
    # the archive "changes" for one pair from the middle of the history
    put_hourly(store, _sym(0), START, AS_OF + timedelta(days=14), quote_volume=5e5)
    bad = verify(store, _cfg(), _stops(), WEEK, WEEK + timedelta(days=14))
    assert [m.week for m in bad] == [s.week for s in sels]
    assert all(m.stored_sha256 == s.sha256 for m, s in zip(bad, sels, strict=True))
    assert all(m.recomputed_sha256 != m.stored_sha256 for m in bad)
    assert {p: p.read_bytes() for p in tmp_path.glob("universe/**/*.parquet")} == files


def test_verify_ignores_weeks_not_stored_and_live_weeks(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT", end=AS_OF + timedelta(days=14))
    assert verify(store, _cfg(), _stops(), WEEK, WEEK + timedelta(days=14)) == []
    save_selection(store, select_universe(store, AS_OF, _cfg(), _stops(), _live(["AAAUSDT"])))
    assert verify(store, _cfg(), _stops(), WEEK, WEEK) == []  # a live week cannot be recomputed
    assert not list((tmp_path / "universe").glob("week=2024-01-15"))


# --- captured spread needs the pair's own coverage -----------------------------------------


def test_captured_spread_needs_per_symbol_coverage(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for s in ("WIDEUSDT", "SPARSEUSDT"):
        put_hourly(store, s, START, AS_OF, quote_volume=QV, range_pct=0.005)
    minutes = pd.date_range(AS_OF - timedelta(days=7), AS_OF, freq="min", inclusive="left")
    covered = minutes[: int(len(minutes) * 0.8)]
    out = tmp_path / "capture"
    (out / "minutes").mkdir(parents=True)
    (out / "book").mkdir(parents=True)
    frame = pd.DataFrame({"minute": covered.astype("datetime64[ns, UTC]")})
    frame["known_at"] = frame["minute"] + pd.Timedelta(minutes=1)
    frame.assign(expected=2, book_pairs=2, depth_pairs=2, complete=True).to_parquet(
        out / "minutes" / "data.parquet", index=False
    )
    full = frame.assign(symbol="WIDEUSDT", spread_bps_mean=2.0)
    sparse = frame.iloc[: len(frame) // 2].assign(symbol="SPARSEUSDT", spread_bps_mean=2.0)
    pd.concat([full, sparse]).to_parquet(out / "book" / "data.parquet", index=False)
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    assert _row(sel, "WIDEUSDT").metrics.spread_source == "capture"
    assert _row(sel, "SPARSEUSDT").metrics.spread_source == "corwin_schultz"
    assert _row(sel, "SPARSEUSDT").reasons == ["cost"]
    assert sel.selected == ["WIDEUSDT"]


# --- final review: volume gaps, one implementation, spec boundaries via select_universe -------


def _rewrite(store: ResearchStore, symbol: str, edit: Any) -> None:
    """Apply ``edit(frame)`` to every stored month of ``symbol``."""
    for month in store.months("1h", symbol):
        df = store.read_month("1h", symbol, month)
        assert df is not None
        store.write_klines("1h", symbol, month, edit(df))


def _hours(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["open_time"], utc=True).dt.hour


def test_exchange_wide_one_hour_gap_keeps_eligibility(tmp_path: Path) -> None:
    """One missing hourly candle (an archive gap for every pair) must not empty the universe
    for 30 days: the day still counts for volume; the gap is the data-quality rule's job."""
    gap = [AS_OF - timedelta(days=3, hours=-5)]  # Thursday 05:00, inside the volume window
    sels = []
    for name, skip in (("full", []), ("gap", gap)):
        store = ResearchStore(tmp_path / name)
        for i in range(5):
            put_hourly(store, _sym(i), START, AS_OF, quote_volume=QV + i * 1e4, skip=skip)
        put_hourly(store, "LOWVUSDT", START, AS_OF, quote_volume=5e5, skip=skip)
        sels.append(select_universe(store, AS_OF, _cfg(), _stops()))
    full, gapped = sels
    assert gapped.selected == full.selected == [_sym(i) for i in range(4, -1, -1)]
    assert [(r.symbol, r.reasons) for r in gapped.rows] == [
        (r.symbol, r.reasons) for r in full.rows
    ]
    assert _row(gapped, _sym(0)).metrics.missing_share == pytest.approx(1 / 8760)


def test_volume_boundary_through_selection(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    for s in ("EXACTUSDT", "BELOWUSDT"):
        put_hourly(store, s, START, AS_OF, quote_volume=1e6)

    def exact(df: pd.DataFrame) -> pd.DataFrame:  # 20 x 1M + 4 x 0 = 20,000,000 a day
        df.loc[_hours(df) >= 20, "quote_volume"] = 0.0
        return df

    def below(df: pd.DataFrame) -> pd.DataFrame:  # 19,999,999 a day
        df = exact(df)
        df.loc[_hours(df) == 0, "quote_volume"] = 999_999.0
        return df

    _rewrite(store, "EXACTUSDT", exact)
    _rewrite(store, "BELOWUSDT", below)
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    assert _row(sel, "EXACTUSDT").metrics.median_quote_volume == 20_000_000.0
    assert _row(sel, "EXACTUSDT").reasons == []
    assert _row(sel, "BELOWUSDT").metrics.median_quote_volume == 19_999_999.0
    assert _row(sel, "BELOWUSDT").reasons == ["volume"]
    assert sel.selected == ["EXACTUSDT"]


def _capture_spread(root: Path, symbols: list[str], bps: float) -> None:
    minutes = pd.date_range(AS_OF - timedelta(days=7), AS_OF, freq="min", inclusive="left")
    frame = pd.DataFrame({"minute": minutes.astype("datetime64[ns, UTC]")})
    frame["known_at"] = frame["minute"] + pd.Timedelta(minutes=1)
    (root / "capture" / "minutes").mkdir(parents=True)
    (root / "capture" / "book").mkdir(parents=True)
    n = len(symbols)
    frame.assign(expected=n, book_pairs=n, depth_pairs=n, complete=True).to_parquet(
        root / "capture" / "minutes" / "data.parquet", index=False
    )
    book = pd.concat([frame.assign(symbol=s, spread_bps_mean=bps) for s in symbols])
    book.to_parquet(root / "capture" / "book" / "data.parquet", index=False)


@pytest.mark.parametrize(("stop", "eligible"), [(0.032, True), (0.0319, False)])
def test_cost_boundary_through_selection(tmp_path: Path, stop: float, eligible: bool) -> None:
    store = ResearchStore(tmp_path)
    _eligible(store, "AAAUSDT")
    _capture_spread(tmp_path, ["AAAUSDT"], 2.0)  # 0.0002 spread: cost exactly 0.0032
    row = _row(select_universe(store, AS_OF, _cfg(), _stops(stop)), "AAAUSDT")
    assert row.metrics.spread_source == "capture"
    assert row.metrics.cost == pytest.approx(0.0032, abs=1e-15)
    assert row.metrics.stop_distance == stop
    assert row.reasons == ([] if eligible else ["cost"])


def _last_year_hours(*offsets: int) -> list[datetime]:
    """Open times ``offsets`` hours before AS_OF, kept more than 30 days back so the volume
    window is untouched."""
    return [AS_OF - timedelta(days=60) - timedelta(hours=o) for o in offsets]


@pytest.mark.parametrize(
    ("skip", "reasons"),
    [
        (_last_year_hours(0, 10, 20, 30, 40, 50, 60, 70), []),  # 8 missing of 8760
        (_last_year_hours(0, 10, 20, 30, 40, 50, 60, 70, 80), ["data_quality"]),  # 9
        (_last_year_hours(*range(100, 106)), []),  # a 6 h gap
        (_last_year_hours(*range(100, 107)), ["data_quality"]),  # a 7 h gap
    ],
)
def test_quality_boundaries_through_selection(
    tmp_path: Path, skip: list[datetime], reasons: list[str]
) -> None:
    store = ResearchStore(tmp_path)
    put_hourly(store, "AAAUSDT", START, AS_OF, quote_volume=QV, skip=skip)
    row = _row(select_universe(store, AS_OF, _cfg(), _stops()), "AAAUSDT")
    assert row.reasons == reasons


@pytest.mark.parametrize(("days", "reasons"), [(365, []), (364, ["listing_age"])])
def test_listing_boundary_through_selection(tmp_path: Path, days: int, reasons: list[str]) -> None:
    store = ResearchStore(tmp_path)
    put_hourly(store, "AAAUSDT", AS_OF - timedelta(days=days), AS_OF, quote_volume=QV)
    row = _row(select_universe(store, AS_OF, _cfg(), _stops()), "AAAUSDT")
    assert row.metrics.listed_days == days and row.reasons == reasons


def test_selection_metrics_equal_pair_metrics(tmp_path: Path) -> None:
    """One implementation: a selected pair's stored metrics are ``pair_metrics`` exactly."""
    from trading_system.research.universe.metrics import pair_metrics

    store = ResearchStore(tmp_path)
    put_hourly(store, "AAAUSDT", START, AS_OF, quote_volume=QV, range_pct=0.0001)
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    k = store.klines("1h", ["AAAUSDT"], START, AS_OF, AS_OF)
    assert _row(sel, "AAAUSDT").metrics == pair_metrics("AAAUSDT", k, AS_OF, _cfg(), _stops())


def test_sha256_hashes_decisions_and_rounded_metrics(tmp_path: Path) -> None:
    from dataclasses import replace

    from trading_system.research.universe.select import _sha256

    store = ResearchStore(tmp_path)
    for i in range(3):
        _eligible(store, _sym(i), qv=QV + i * 1e4)
    sel = select_universe(store, AS_OF, _cfg(), _stops())
    r0 = sel.rows[0]
    v = r0.metrics.median_quote_volume
    assert v is not None
    noisy = replace(r0, metrics=replace(r0.metrics, median_quote_volume=v * (1 + 1e-14)))
    assert _sha256([noisy, *sel.rows[1:]]) == sel.sha256  # float noise below 10 digits
    moved = replace(r0, metrics=replace(r0.metrics, median_quote_volume=v * (1 + 1e-6)))
    assert _sha256([moved, *sel.rows[1:]]) != sel.sha256
    flipped = replace(r0, selected=False, reasons=["rank"])
    assert _sha256([flipped, *sel.rows[1:]]) != sel.sha256
