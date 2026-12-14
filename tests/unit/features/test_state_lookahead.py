from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h

from trading_system.features.state import build_state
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
    return build_state(df if t is None else df[: t + 1])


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


def _research_frame(n: int, seed: int, t: int | None) -> pd.DataFrame:
    """taker and capture columns using only what was known at the close of candle ``t``."""
    df = _data(n, seed)
    book, depth = _capture_minutes(n, seed)
    if t is not None:
        df = df[: t + 1]
        close = df["date"].iloc[-1] + pd.Timedelta(hours=1)
        book, depth = book[book["known_at"] <= close], depth[depth["known_at"] <= close]
    return pd.concat([taker_features(df), capture_features(df, book, depth)], axis=1)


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
    }
    assert not set(RESEARCH) & set(CAUSAL)
