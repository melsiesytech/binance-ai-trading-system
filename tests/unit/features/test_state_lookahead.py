from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from features.statekit import synthetic_1h

from trading_system.features.state import build_state
from trading_system.features.state.registry import CONFIRMABLE_SCOPES, FEATURES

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
