from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from research.helpers import FakeFetch, put_hourly
from trading_system.research.config import UniverseConfig, load_research_data_config
from trading_system.research.data.fetch import FetchError
from trading_system.research.data.store import ResearchStore
from trading_system.research.universe.metrics import StopFn
from trading_system.research.universe.report import render_markdown, report
from trading_system.research.universe.select import (
    EXCHANGE_INFO_URL,
    UNIVERSE_CODE_VERSION,
    LiveInputs,
    UniverseError,
    UniverseSelection,
    backfill,
    candidates,
    fetch_live_inputs,
    load_selection,
    publish_current,
    save_selection,
    select_universe,
    universe_members,
    week_start,
)

ROOT = Path(__file__).resolve().parents[3]
START = datetime(2023, 1, 2, tzinfo=UTC)  # a Monday
AS_OF = datetime(2024, 1, 8, tzinfo=UTC)  # a Monday, 371 days after START
WEEK = AS_OF.date()
QV = 1e6  # hourly quote volume: 24M USDT a day, above the 20M threshold
TAGGED_AT = 1704067200000  # 2024-01-01 00:00 UTC in ms


def _cfg() -> UniverseConfig:
    return load_research_data_config(ROOT / "config" / "research" / "data.yaml").universe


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
    assert sel.code_version == UNIVERSE_CODE_VERSION == "9.0"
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
    with pytest.raises(UniverseError, match="past universe changed"):
        backfill(store, _cfg(), _stops(), WEEK, WEEK)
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
    live = select_universe(store, AS_OF, _cfg(), _stops(), _live([]))  # AAA not trading
    save_selection(store, live)
    (kept,) = backfill(store, _cfg(), _stops(), WEEK, WEEK)
    assert kept == live and kept.selected == []
