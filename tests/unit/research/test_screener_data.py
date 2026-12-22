"""Screener bases: point-in-time klines, warm-up rows, weekly universe eligibility and the
state columns (research-only ones only when asked for)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h

from research.helpers import put_hourly
from research.screenkit import save_week
from trading_system.features.state import build_state
from trading_system.integrations.freqtrade import pipeline as pl
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.research.data.store import ResearchStore
from trading_system.research.screener.data import (
    WARMUP_CANDLES,
    PairBase,
    bases_from_frames,
    load_bases,
    load_frames,
)

ROOT = Path(__file__).resolve().parents[3]
REGIME = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml")
H = timedelta(hours=1)
START = datetime(2025, 1, 6, tzinfo=UTC)  # a Monday
END = START + timedelta(days=14)
AS_OF = END + timedelta(days=1)


def _store(tmp_path: Path, symbols: tuple[str, ...] = ("ETHUSDT", "BTCUSDT")) -> ResearchStore:
    store = ResearchStore(tmp_path / "store")
    for k, s in enumerate(symbols):
        put_hourly(
            store,
            s,
            START - (WARMUP_CANDLES + 48) * H,
            END + 48 * H,
            quote_volume=1e7,
            range_pct=0.002,
            price=100.0 + k,
        )
    return store


def _wiggle(store: ResearchStore, symbol: str) -> None:
    """Rewrite ``symbol``'s stored closes as a random walk (flat closes have no return z)."""
    rng = np.random.default_rng(5)
    for month in store.months("1h", symbol):
        df = store.read_month("1h", symbol, month)
        assert df is not None
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(df))))
        df["close"] = close
        df["high"] = np.maximum(df["high"], close)
        df["low"] = np.minimum(df["low"], close)
        store.write_klines("1h", symbol, month, df)


def _load(store: ResearchStore, **kw: object) -> dict[str, PairBase]:
    args: dict[str, object] = {
        "symbols": ["ETHUSDT"],
        "start": START,
        "end": END,
        "as_of": AS_OF,
        "regime_cfg": REGIME,
        "state_columns": [],
    }
    args.update(kw)
    return load_bases(store, **args)  # type: ignore[arg-type]


def test_load_bases_hides_rows_after_as_of(tmp_path: Path) -> None:
    store = _store(tmp_path)
    save_week(store, START.date(), ["ETHUSDT"])
    as_of = START + 24 * H
    b = _load(store, as_of=as_of)["ETHUSDT"]
    # a candle is known at its close: the last one visible opened an hour before as_of
    assert b.frame["date"].max() == pd.Timestamp(as_of - H)
    full = _load(store)["ETHUSDT"]
    assert full.frame["date"].max() == pd.Timestamp(END - H)  # end is exclusive


def test_missing_universe_week_means_no_entries(tmp_path: Path) -> None:
    store = _store(tmp_path)
    save_week(store, START.date(), ["ETHUSDT"])  # the second week has no stored selection
    b = _load(store)["ETHUSDT"]
    dates = b.frame["date"]
    week1 = (dates >= pd.Timestamp(START)) & (dates < pd.Timestamp(START + timedelta(days=7)))
    week2 = dates >= pd.Timestamp(START + timedelta(days=7))
    assert b.eligible[week1.to_numpy()].all()
    assert not b.eligible[week2.to_numpy()].any()


def test_pair_not_selected_is_not_eligible(tmp_path: Path) -> None:
    store = _store(tmp_path)
    save_week(store, START.date(), ["BTCUSDT"])
    save_week(store, (START + timedelta(days=7)).date(), ["ETHUSDT"])
    b = _load(store)["ETHUSDT"]
    week2 = (b.frame["date"] >= pd.Timestamp(START + timedelta(days=7))).to_numpy()
    np.testing.assert_array_equal(b.eligible, week2)


def test_warmup_rows_not_tradeable(tmp_path: Path) -> None:
    store = _store(tmp_path)
    before = (START - timedelta(days=7)).date()
    for monday in (before, START.date(), (START + timedelta(days=7)).date()):
        save_week(store, monday, ["ETHUSDT"])
    b = _load(store)["ETHUSDT"]
    dates = b.frame["date"]
    assert dates.iloc[0] == pd.Timestamp(START - WARMUP_CANDLES * H)
    warm = (dates < pd.Timestamp(START)).to_numpy()
    assert warm.sum() == WARMUP_CANDLES
    assert not b.eligible[warm].any()  # selected that week, but warm-up only
    assert b.eligible[~warm].all()
    assert b.symbol == "ETHUSDT"
    for column in ("atr14", "regime_label", "regime_confidence", "quote_vol_24h", "h4_ema50"):
        assert column in b.frame.columns


def test_reference_feeds_ref_ret_z(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _wiggle(store, "BTCUSDT")
    b = _load(store, symbols=["ETHUSDT", "BTCUSDT"])
    assert set(b) == {"ETHUSDT", "BTCUSDT"}
    assert b["ETHUSDT"].frame["ref_ret_z"].notna().any()
    # the reference itself is analysed without one, as ConductorStrategy analyses BTC/USDT
    assert b["BTCUSDT"].frame["ref_ret_z"].isna().all()
    # without BTCUSDT in the store the reference is absent, not invented
    alone = _store(tmp_path / "alone", ("ETHUSDT",))
    assert _load(alone)["ETHUSDT"].frame["ref_ret_z"].isna().all()


def test_symbol_without_candles_is_left_out(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert set(_load(store, symbols=["ETHUSDT", "XRPUSDT"])) == {"ETHUSDT"}


def test_load_bases_refuses_bad_ranges(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="start"):
        _load(store, start=END, end=START)
    with pytest.raises(ValueError, match="as_of"):
        _load(store, as_of=START)
    with pytest.raises(ValueError, match="timezone"):
        _load(store, start=START.replace(tzinfo=None))


def test_confirmable_state_columns_joined(tmp_path: Path) -> None:
    store = _store(tmp_path)
    b = _load(store, state_columns=["st_vol_state", "st_rs_btc_168"])["ETHUSDT"]
    assert {"st_vol_state", "st_rs_btc_168"} <= set(b.frame.columns)
    plain = _load(store)["ETHUSDT"]
    assert not [c for c in plain.frame.columns if str(c).startswith("st_")]


def test_research_only_columns_only_when_requested(tmp_path: Path) -> None:
    store = _store(tmp_path)
    cols = ["st_taker_buy_share_1h", "st_taker_buy_share_24"]
    b = _load(store, state_columns=cols)["ETHUSDT"]
    assert b.frame["st_taker_buy_share_1h"].dropna().eq(0.5).all()
    assert b.frame["st_taker_buy_share_24"].notna().any()
    assert "st_macro_window" not in b.frame.columns


def test_calendar_columns_need_events(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError, match=r"need an events feed \(D-57\): st_macro_window"):
        _load(store, state_columns=["st_macro_window"])
    starts = START + 30 * H
    events = pd.DataFrame(
        {
            "known_at": [START - timedelta(days=3), AS_OF + H],
            "starts_at": [starts, START + 60 * H],
            "category": ["macro", "exchange"],
        }
    )
    b = _load(store, state_columns=["st_macro_window", "st_event_window"], events=events)
    f = b["ETHUSDT"].frame.set_index("date")
    assert f.loc[pd.Timestamp(starts - H), "st_macro_window"] == 1.0
    assert f["st_macro_window"].sum() == 5.0  # closes within 2 h either side
    assert f["st_event_window"].sum() == 0.0  # known only after as_of


def _capture(root: Path, symbol: str, spread_bps: float, known_late: bool = False) -> None:
    minutes = pd.date_range(START, START + 2 * H, freq="min", inclusive="left", tz="UTC")
    frame = pd.DataFrame({"minute": minutes.astype("datetime64[ns, UTC]"), "symbol": symbol})
    frame["known_at"] = frame["minute"] + pd.Timedelta(minutes=1)
    if known_late:
        frame["known_at"] = pd.Timestamp(AS_OF + H)
    (root / "capture" / "book").mkdir(parents=True, exist_ok=True)
    (root / "capture" / "depth").mkdir(parents=True, exist_ok=True)
    frame.assign(spread_bps_mean=spread_bps).to_parquet(
        root / "capture" / "book" / f"{symbol}.parquet", index=False
    )
    frame.assign(bid_depth_0_5pct_usdt=1000.0, ask_depth_0_5pct_usdt=500.0).to_parquet(
        root / "capture" / "depth" / f"{symbol}.parquet", index=False
    )


def test_capture_columns_from_store(tmp_path: Path) -> None:
    store = _store(tmp_path)
    cols = ["st_cap_spread_bps", "st_cap_depth_usdt"]
    empty = _load(store, state_columns=cols)["ETHUSDT"].frame
    assert empty[cols].isna().all().all()  # no capture data: NaN (conditions fail closed)
    _capture(store.root, "ETHUSDT", 3.0)
    _capture(store.root, "SOLUSDT", 9.0)
    f = _load(store, state_columns=cols)["ETHUSDT"].frame.set_index("date")
    assert f.loc[pd.Timestamp(START), "st_cap_spread_bps"] == pytest.approx(3.0)
    assert f.loc[pd.Timestamp(START + H), "st_cap_depth_usdt"] == pytest.approx(1500.0)
    assert f["st_cap_spread_bps"].notna().sum() == 2


def test_universe_columns_use_stored_members(tmp_path: Path) -> None:
    symbols = ("AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "BTCUSDT")
    store = _store(tmp_path, symbols)
    for monday in (START.date(), (START + timedelta(days=7)).date()):
        save_week(store, monday, list(symbols[:5]))
    cols = ["st_xs_mom_rank_168", "st_breadth_h4_ema50", "st_avg_corr_168"]
    bases = _load(store, symbols=list(symbols[:5]), state_columns=cols)
    f = bases["AAAUSDT"].frame
    assert set(cols) <= set(f.columns)
    tradeable = (f["date"] >= pd.Timestamp(START)).to_numpy()
    # five members in the stored weeks: the cross-section exists there
    assert f.loc[tradeable, "st_xs_mom_rank_168"].notna().any()
    # warm-up rows belong to no stored week: no members, NaN
    assert f.loc[~tradeable, "st_xs_mom_rank_168"].isna().all()


def test_unknown_state_column_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="unknown state feature"):
        _load(store, state_columns=["st_nope"])


# --- frames (parity and tests) ---------------------------------------------------------------


def test_bases_from_frames_matches_the_pipeline() -> None:
    df = synthetic_1h(1500, 3, taker=False)
    ref = synthetic_1h(1500, 4, taker=False)
    bases = bases_from_frames(
        {"ETH/USDT": df, "BTC/USDT": ref}, REGIME, ["st_vol_state"], reference="BTC/USDT"
    )
    b = bases["ETH/USDT"]
    assert b.eligible.all() and len(b.eligible) == len(df)
    want = pl.classify(pl.build_features(df, pl.resample_4h(df), ref), REGIME)
    for column in ("ref_ret_z", "regime_label", "h4_ema50"):
        pd.testing.assert_series_equal(b.frame[column], want[column], check_names=False)
    state = build_state(df, reference_1h=ref, columns=["st_vol_state"])["st_vol_state"]
    np.testing.assert_array_equal(b.frame["st_vol_state"].to_numpy(), state.to_numpy())
    # the reference pair has no reference of its own (pipeline: BTC/USDT gets none)
    btc = pl.classify(pl.build_features(ref, pl.resample_4h(ref), None), REGIME)
    for column in ("ref_ret_z", "regime_label"):
        pd.testing.assert_series_equal(
            bases["BTC/USDT"].frame[column], btc[column], check_names=False
        )


def test_bases_from_frames_refusals() -> None:
    df = synthetic_1h(300, 3, taker=False)
    with pytest.raises(ValueError, match="reference"):
        bases_from_frames({"ETH/USDT": df}, REGIME, [])  # BTC/USDT is the default reference
    with pytest.raises(ValueError, match="research-only"):
        bases_from_frames({"ETH/USDT": df}, REGIME, ["st_macro_window"], reference=None)
    unsorted = pd.concat([df.iloc[10:], df.iloc[:10]], ignore_index=True)
    with pytest.raises(ValueError, match="ascending"):
        bases_from_frames({"ETH/USDT": unsorted}, REGIME, [], reference=None)
    dup = pd.concat([df, df.iloc[-1:]], ignore_index=True)
    with pytest.raises(ValueError, match="ascending"):
        bases_from_frames({"ETH/USDT": dup}, REGIME, [], reference=None)


def test_pair_base_checks_lengths() -> None:
    df = synthetic_1h(10, 1, taker=False)
    with pytest.raises(ValueError, match="eligible"):
        PairBase("ETH/USDT", df, np.ones(9, dtype=bool))


# --- parity frames ---------------------------------------------------------------------------


def test_load_frames_reads_warmup_and_range_by_pair(tmp_path: Path) -> None:
    store = _store(tmp_path)
    frames = load_frames(store, ["ETH/USDT", "BTC/USDT", "XRP/USDT"], START, END)
    assert list(frames) == ["ETH/USDT", "BTC/USDT"]  # no candles stored: left out
    eth = frames["ETH/USDT"]
    assert list(eth.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert eth["date"].iloc[0] == pd.Timestamp(START - WARMUP_CANDLES * H)
    assert eth["date"].iloc[-1] == pd.Timestamp(END - H)
    assert len(eth) == WARMUP_CANDLES + 14 * 24
    assert str(eth["date"].dtype) == "datetime64[ns, UTC]"
    assert eth["close"].iloc[0] == pytest.approx(100.0)


def test_load_frames_hides_candles_known_after_end(tmp_path: Path) -> None:
    store = _store(tmp_path)
    frames = load_frames(store, ["ETH/USDT"], START, END)
    assert frames["ETH/USDT"]["date"].max() < pd.Timestamp(END)


def test_load_frames_refuses_bad_ranges(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="before"):
        load_frames(store, ["ETH/USDT"], END, START)
    with pytest.raises(ValueError, match="timezone"):
        load_frames(store, ["ETH/USDT"], datetime(2025, 1, 6), END)  # noqa: DTZ001
