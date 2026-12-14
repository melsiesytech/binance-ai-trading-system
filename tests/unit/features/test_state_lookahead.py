from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h

from trading_system.features.state import build_state
from trading_system.features.state.context import calendar_features
from trading_system.features.state.cross import cross_section
from trading_system.features.state.liquidity import capture_features
from trading_system.features.state.registry import CONFIRMABLE_SCOPES, FEATURES
from trading_system.features.state.volume import taker_features

CAUSAL = [c for c, f in FEATURES.items() if f.scope in CONFIRMABLE_SCOPES]


@lru_cache(maxsize=8)
def _data(n: int, seed: int) -> pd.DataFrame:
    return synthetic_1h(n, seed)


@lru_cache(maxsize=64)
def _row(n: int, seed: int, t: int | None) -> pd.DataFrame:
    df = _data(n, seed)
    ref = _data(n, seed + 100)  # BTC stand-in: another series on the same dates
    cut = slice(None) if t is None else slice(0, t + 1)
    return build_state(df[cut], reference_1h=ref[cut])


def _boundary_cuts(warmup: int, n: int) -> list[int]:
    """Cuts t at 4h/1d bucket boundaries, where (t+1) % 24 or (t+1) % 4 is 0 or 1: the last
    candle of a bucket (its close completes the bucket) and the first of the next. Only cuts
    past the feature's warm-up (first valid row is ``warmup - 1``) and before the last row."""
    cuts: list[int] = []
    for period in (24, 4):
        first_boundary = -(-warmup // period) * period  # smallest multiple >= warmup
        for k in range(3):
            for offset in (0, 1):
                t = first_boundary + k * period + offset - 1
                if warmup - 1 <= t < n - 1:
                    cuts.append(t)
    assert all((t + 1) % 24 in (0, 1) or (t + 1) % 4 in (0, 1) for t in cuts)
    return cuts


@pytest.mark.parametrize("column", CAUSAL)
def test_state_feature_is_causal(column: str) -> None:
    warmup = FEATURES[column].warmup
    n = 4000 if warmup < 3000 else 6000
    seed = 11
    rng = np.random.default_rng(7)
    random_cuts = (int(t) for t in rng.integers(min(warmup, n - 700), n - 1, 5))
    cuts = sorted(set(random_cuts) | set(_boundary_cuts(warmup, n)))
    full = _row(n, seed, None)[column]
    for t in cuts:
        part = _row(n, seed, t)[column]
        a, b = float(part.iloc[t]), float(full.iloc[t])
        assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, rel=1e-9, abs=1e-12)


RESEARCH = [c for c, f in FEATURES.items() if f.scope == "research_data"]


@lru_cache(maxsize=2)
def _capture_minutes(n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One capture minute per candle minute (with gaps), each known when its minute ends."""
    df = _data(n, seed)
    rng = np.random.default_rng(seed)
    minutes = pd.DatetimeIndex(
        [d + pd.Timedelta(minutes=int(m)) for d in df["date"] for m in rng.choice(60, 3, False)]
    )
    book = pd.DataFrame(
        {
            "minute": minutes,
            "spread_bps_mean": rng.uniform(1.0, 9.0, len(minutes)),
            "known_at": minutes + pd.Timedelta(minutes=1),
        }
    )
    depth = pd.DataFrame(
        {
            "minute": minutes,
            "bid_depth_0_5pct_usdt": rng.uniform(1e4, 9e4, len(minutes)),
            "ask_depth_0_5pct_usdt": rng.uniform(1e4, 9e4, len(minutes)),
            "known_at": minutes + pd.Timedelta(seconds=20),
        }
    )
    return book, depth


@lru_cache(maxsize=2)
def _events(n: int, seed: int) -> pd.DataFrame:
    """Events, some announced only after the candle they start in (late ``known_at``)."""
    df = _data(n, seed)
    rng = np.random.default_rng(seed + 1)
    starts = df["date"].iloc[rng.integers(0, n, 60)].reset_index(drop=True)
    starts = starts + pd.to_timedelta(rng.integers(0, 60, 60), unit="m")
    return pd.DataFrame(
        {
            "known_at": starts - pd.to_timedelta(rng.integers(-180, 600, 60), unit="m"),
            "starts_at": starts,
            "category": rng.choice(["macro", "exchange"], 60),
        }
    )


def _research_frame(n: int, seed: int, t: int | None) -> pd.DataFrame:
    """taker, capture and calendar columns using only what was known at the close of ``t``."""
    df = _data(n, seed)
    book, depth = _capture_minutes(n, seed)
    events = _events(n, seed)
    if t is not None:
        df = df[: t + 1]
        close = df["date"].iloc[-1] + pd.Timedelta(hours=1)
        book, depth = book[book["known_at"] <= close], depth[depth["known_at"] <= close]
        events = events[events["known_at"] <= close]
    return pd.concat(
        [taker_features(df), capture_features(df, book, depth), calendar_features(df, events)],
        axis=1,
    )


@lru_cache(maxsize=64)
def _research_row(n: int, seed: int, t: int | None) -> pd.DataFrame:
    return _research_frame(n, seed, t)


@pytest.mark.parametrize("column", RESEARCH)
def test_research_data_feature_is_causal(column: str) -> None:
    warmup = FEATURES[column].warmup
    n, seed = 1500, 11
    rng = np.random.default_rng(7)
    cuts = sorted({int(t) for t in rng.integers(warmup, n - 1, 5)} | set(_boundary_cuts(warmup, n)))
    full = _research_row(n, seed, None)[column]
    for t in cuts:
        a = float(_research_row(n, seed, t)[column].iloc[t])
        b = float(full.iloc[t])
        assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, rel=1e-9, abs=1e-12)
    assert full.notna().any()


def test_research_data_features_are_registered_and_not_confirmable() -> None:
    assert set(RESEARCH) == {
        "st_taker_buy_share_1h",
        "st_taker_buy_share_24",
        "st_cap_spread_bps",
        "st_cap_depth_usdt",
        "st_macro_window",
        "st_event_window",
    }
    assert not set(RESEARCH) & set(CAUSAL)


def test_calendar_is_causal() -> None:
    n, seed = 1500, 11
    full = _research_row(n, seed, None)
    assert full["st_macro_window"].sum() > 0 and full["st_event_window"].sum() > 0
    for column in ("st_macro_window", "st_event_window"):
        for t in (100, 101, 399, 400, 777, 1000, 1400):
            assert _research_row(n, seed, t)[column].iloc[t] == full[column].iloc[t]


XS = ["st_xs_mom_rank_168", "st_breadth_h4_ema50", "st_avg_corr_168"]


@lru_cache(maxsize=1)
def _panel() -> dict[str, pd.DataFrame]:
    raw = {f"S{i}/USDT": synthetic_1h(900, 40 + i) for i in range(6)}
    return {s: build_state(d, columns=["st_ret_1", "st_ret_168"]) for s, d in raw.items()}


def _members(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(
        [pd.DataFrame({"date": d["date"], "symbol": s}) for s, d in panel.items()],
        ignore_index=True,
    )


def test_cross_section_is_causal() -> None:
    panel = _panel()
    members = _members(panel)
    full = cross_section(panel, members)
    # 4h and 1d bucket boundaries (last candle of a bucket and the first of the next) and others
    for t in (199, 200, 203, 204, 335, 336, 383, 384, 500, 667, 668, 859):
        cut_panel = {s: d.iloc[: t + 1].reset_index(drop=True) for s, d in panel.items()}
        last = panel["S0/USDT"]["date"].iloc[t]
        part = cross_section(cut_panel, members[members["date"] <= last])
        for s in panel:
            for column in XS:
                a, b = float(part[s][column].iloc[t]), float(full[s][column].iloc[t])
                assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, rel=1e-9, abs=1e-12)
            rows = part[s][XS].to_numpy()
            np.testing.assert_allclose(rows, full[s][XS].to_numpy()[: t + 1], rtol=1e-9, atol=1e-12)
    assert full["S0/USDT"]["st_avg_corr_168"].notna().any()
