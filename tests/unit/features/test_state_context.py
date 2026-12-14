"""Context features: BTC reference, universe cross-section and calendar windows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h, synthetic_panel

from trading_system.features import indicators as ind
from trading_system.features.state import build_state
from trading_system.features.state.context import calendar_features
from trading_system.features.state.cross import cross_section
from trading_system.features.state.registry import CONFIRMABLE_SCOPES, FEATURES

REF_COLUMNS = ["st_btc_trend_state", "st_btc_vol_state", "st_rs_btc_168"]
XS_COLUMNS = ["st_xs_mom_rank_168", "st_breadth_h4_ema50", "st_avg_corr_168"]
SYMBOLS = ["A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT", "F/USDT"]


def _same(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> None:
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-9, atol=1e-12)


def _panel(symbols: list[str], n: int, seed: int = 3) -> dict[str, pd.DataFrame]:
    raw = synthetic_panel(symbols, n, seed)
    return {s: build_state(df, columns=["st_ret_1", "st_ret_168"]) for s, df in raw.items()}


def _members(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(
        [pd.DataFrame({"date": df["date"], "symbol": s}) for s, df in panel.items()],
        ignore_index=True,
    )


# --- reference ------------------------------------------------------------------------


def test_reference_features_are_registered_as_reference_scope() -> None:
    for column in REF_COLUMNS:
        assert FEATURES[column].scope == "reference"
        assert FEATURES[column].scope in CONFIRMABLE_SCOPES
    for column in XS_COLUMNS:
        assert FEATURES[column].scope == "universe"
        assert FEATURES[column].scope not in CONFIRMABLE_SCOPES
    for column in ("st_macro_window", "st_event_window"):
        assert FEATURES[column].scope == "research_data"


def test_btc_state_and_relative_strength() -> None:
    df, ref = synthetic_1h(3000, 1), synthetic_1h(3000, 2)
    out = build_state(df, reference_1h=ref, columns=[*REF_COLUMNS, "st_ret_168"])
    btc = build_state(ref, columns=["st_ema_stack_4h", "st_vol_state", "st_ret_168"])
    _same(out["st_btc_trend_state"], btc["st_ema_stack_4h"])
    _same(out["st_btc_vol_state"], btc["st_vol_state"])
    _same(out["st_rs_btc_168"], out["st_ret_168"] - btc["st_ret_168"])
    assert out["st_btc_trend_state"].notna().any() and out["st_btc_vol_state"].notna().any()
    # BTC against itself
    own = build_state(ref, reference_1h=ref, columns=REF_COLUMNS)
    assert (own["st_rs_btc_168"].dropna() == 0.0).all()
    assert own["st_rs_btc_168"].notna().sum() == len(ref) - 168


def test_reference_missing_gives_nan() -> None:
    df = synthetic_1h(3000, 1)
    out = build_state(df, columns=REF_COLUMNS)
    for column in REF_COLUMNS:
        assert out[column].isna().all()
    # a reference with other dates only fills the rows it covers
    ref = synthetic_1h(3000, 2, start="2024-02-01")
    part = build_state(df, reference_1h=ref, columns=["st_rs_btc_168"])
    first_ref_row = int((ref["date"].iloc[0] - df["date"].iloc[0]) / pd.Timedelta(hours=1))
    assert part["st_rs_btc_168"].iloc[: first_ref_row + 168].isna().all()
    assert part["st_rs_btc_168"].iloc[first_ref_row + 168 :].notna().all()


# --- universe cross-section -------------------------------------------------------------


def test_xs_rank_ties_and_min_members() -> None:
    n = 400
    raw = synthetic_panel(SYMBOLS[:5], n, 3)
    raw["B/USDT"] = raw["A/USDT"].copy()  # identical -> tied ranks
    panel = {s: build_state(d, columns=["st_ret_1", "st_ret_168"]) for s, d in raw.items()}
    out = cross_section(panel, _members(panel))
    assert set(out) == set(panel)
    t = 300
    vals = np.array([panel[s]["st_ret_168"].iloc[t] for s in panel])
    ranks = pd.Series(vals).rank(method="average").to_numpy()
    expected = (ranks - 1.0) / (len(vals) - 1.0)
    got = np.array([out[s]["st_xs_mom_rank_168"].iloc[t] for s in panel])
    _same(got, expected)
    assert got[0] == got[1]
    assert got.min() >= 0.0 and got.max() <= 1.0
    assert out["A/USDT"]["date"].equals(panel["A/USDT"]["date"])
    # four members: everything NaN
    four = {s: panel[s] for s in list(panel)[:4]}
    out4 = cross_section(four, _members(four))
    for frame in out4.values():
        assert frame[XS_COLUMNS].isna().all().all()


def test_breadth_uses_closed_4h_only() -> None:
    n = 400
    raw = synthetic_panel(SYMBOLS[:5], n, 4)
    panel = {s: build_state(d, columns=["st_ret_1", "st_ret_168"]) for s, d in raw.items()}
    out = cross_section(panel, _members(panel))
    first_valid = out["A/USDT"]["st_breadth_h4_ema50"].first_valid_index()
    assert first_valid == 199  # 50 complete 4h candles
    for t in (203, 240, 241, 242, 243, 244, 300):
        flags = []
        for d in raw.values():
            h4 = d.set_index("date")["close"].resample("4h", label="left", closed="left").last()
            ema = ind.ema(h4, 50)
            close_time = d["date"].iloc[t] + pd.Timedelta(hours=1)
            k = int((close_time - h4.index[0]) / pd.Timedelta(hours=4)) - 1  # last closed bucket
            flags.append(float(h4.iloc[k] > ema.iloc[k]))
        assert out["A/USDT"]["st_breadth_h4_ema50"].iloc[t] == pytest.approx(np.mean(flags))
    # the forming 4h candle never moves the value: rows 240..243 of a 4h bucket share it
    series = out["A/USDT"]["st_breadth_h4_ema50"]
    assert series.iloc[240] == series.iloc[241] == series.iloc[242]


def test_avg_corr_identity() -> None:
    n, t = 400, 350
    same = synthetic_1h(n, 5)
    ident = {s: build_state(same.copy(), columns=["st_ret_1", "st_ret_168"]) for s in SYMBOLS[:5]}
    out = cross_section(ident, _members(ident))
    assert out["A/USDT"]["st_avg_corr_168"].iloc[t] == pytest.approx(1.0, abs=1e-9)
    assert out["A/USDT"]["st_avg_corr_168"].iloc[:168].isna().all()
    assert out["A/USDT"]["st_avg_corr_168"].iloc[168:].notna().all()

    symbols = [f"S{i}/USDT" for i in range(8)]
    panel = _panel(symbols, n, seed=6)
    out = cross_section(panel, _members(panel))
    value = float(out["S0/USDT"]["st_avg_corr_168"].iloc[t])
    returns = np.column_stack([panel[s]["st_ret_1"].to_numpy()[t - 167 : t + 1] for s in symbols])
    corr = np.corrcoef(returns.T)
    off = corr[~np.eye(len(symbols), dtype=bool)].mean()
    assert value == pytest.approx(off, abs=1e-9)
    assert abs(value) < 0.1


def test_non_members_excluded() -> None:
    n, t = 400, 320
    panel = _panel(SYMBOLS, n)
    members = _members(panel)
    gone = members[
        ~((members["symbol"] == "F/USDT") & (members["date"] == panel["F/USDT"]["date"].iloc[t]))
    ]
    full = cross_section(panel, gone)
    five = {s: panel[s] for s in SYMBOLS[:5]}
    ref = cross_section(five, _members(five))
    for s in SYMBOLS[:5]:
        for column in XS_COLUMNS:
            _same(
                [full[s][column].iloc[t]],
                [ref[s][column].iloc[t]],
            )
    assert np.isnan(full["F/USDT"]["st_xs_mom_rank_168"].iloc[t])
    assert full["F/USDT"]["st_xs_mom_rank_168"].iloc[t - 1] >= 0.0
    assert full["F/USDT"]["st_xs_mom_rank_168"].iloc[t + 1] >= 0.0


# --- calendar ---------------------------------------------------------------------------


_H = pd.Timedelta(hours=1)
_OLD = pd.Timedelta(days=3)


@pytest.mark.parametrize(
    ("starts", "known", "rows"),
    [
        (2 * _H, None, range(20, 25)),  # start == close + 2 h: candle 20 still in
        (2 * _H + pd.Timedelta(seconds=1), None, range(21, 25)),  # +1 s: candle 20 out
        (-2 * _H, None, range(16, 21)),  # start == close - 2 h: candle 20 in
        (-2 * _H - pd.Timedelta(seconds=1), None, range(16, 20)),  # -1 s: candle 20 out
        (0 * _H, pd.Timedelta(minutes=1), range(21, 23)),  # known after candle 20 closed
        (0 * _H, pd.Timedelta(0), range(20, 23)),  # known_at == close counts
        (0 * _H, pd.Timedelta(hours=10), range(30, 30)),  # known after the window: never
    ],
)
@pytest.mark.parametrize(
    ("category", "column", "other"),
    [
        ("macro", "st_macro_window", "st_event_window"),
        ("exchange", "st_event_window", "st_macro_window"),
    ],
)
def test_calendar_window_bounds_and_known_at(
    starts: pd.Timedelta,
    known: pd.Timedelta | None,
    rows: range,
    category: str,
    column: str,
    other: str,
) -> None:
    df = synthetic_1h(48, 1, taker=False)
    c = (df["date"] + _H).iloc[20]  # candle 20 closes at c
    events = pd.DataFrame(
        {
            "known_at": [c - _OLD if known is None else c + known],
            "starts_at": [c + starts],
            "category": [category],
        }
    )
    out = calendar_features(df, events)
    assert out.index.equals(df.index)
    assert list(out.columns) == ["st_macro_window", "st_event_window"]
    assert set(np.flatnonzero(out[column].to_numpy() == 1.0)) == set(rows)
    assert set(out[column].unique()) <= {0.0, 1.0}
    assert (out[other] == 0.0).all()


def test_calendar_empty_events_and_bad_category() -> None:
    df = synthetic_1h(30, 1, taker=False)
    empty = pd.DataFrame({"known_at": [], "starts_at": [], "category": []})
    out = calendar_features(df, empty)
    assert (out == 0.0).all().all()
    bad = pd.DataFrame(
        {
            "known_at": [df["date"].iloc[0]],
            "starts_at": [df["date"].iloc[5]],
            "category": ["weather"],
        }
    )
    with pytest.raises(ValueError, match="category"):
        calendar_features(df, bad)


def test_duplicate_dates_raise_naming_the_symbol() -> None:
    df, ref = synthetic_1h(300, 1), synthetic_1h(300, 2)
    dup_ref = pd.concat([ref, ref.iloc[[5]]], ignore_index=True)
    with pytest.raises(ValueError, match="reference"):
        build_state(df, reference_1h=dup_ref, columns=["st_rs_btc_168"])
    panel = _panel(SYMBOLS[:5], 300)
    members = _members(panel)
    panel["C/USDT"] = pd.concat([panel["C/USDT"], panel["C/USDT"].iloc[[7]]], ignore_index=True)
    with pytest.raises(ValueError, match="C/USDT"):
        cross_section(panel, members)
