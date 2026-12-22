from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from trading_system.evidence.overfit import (
    deflated_sharpe_probability,
    effective_trials,
    pbo_cscv,
    probabilistic_sharpe,
)


def test_psr_known_value() -> None:
    # Normal returns (skew 0, kurtosis 3): the variance term is 1 + (3 - 1) / 4 * 0.1**2.
    got = probabilistic_sharpe(0.1, 250, 0.0, 3.0)
    expected = stats.norm.cdf(0.1 * math.sqrt(249) / math.sqrt(1 + 0.5 * 0.1**2))
    assert got == pytest.approx(expected, abs=1e-9)
    # Within 1e-3 of the brief's simplified value norm.cdf(0.1 * sqrt(249)).
    assert got == pytest.approx(stats.norm.cdf(0.1 * math.sqrt(249)), abs=1e-3)


def test_psr_with_benchmark_and_fat_tails() -> None:
    sr, n, skew, kurt, bench = 0.15, 300, -0.5, 6.0, 0.05
    denom = math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    expected = stats.norm.cdf((sr - bench) * math.sqrt(n - 1) / denom)
    assert probabilistic_sharpe(sr, n, skew, kurt, sr_benchmark=bench) == pytest.approx(
        expected, abs=1e-12
    )


def test_dsr_equals_psr_for_one_trial() -> None:
    dsr = deflated_sharpe_probability(0.1, 250, 0.0, 3.0, n_trials=1, sr_variance=0.0)
    assert dsr == pytest.approx(probabilistic_sharpe(0.1, 250, 0.0, 3.0), abs=1e-12)


def test_dsr_falls_with_more_trials() -> None:
    values = [
        deflated_sharpe_probability(0.1, 250, 0.0, 3.0, n_trials=n, sr_variance=0.001)
        for n in (1, 2, 5, 10, 50, 100)
    ]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))


def test_dsr_rejects_bad_trials() -> None:
    with pytest.raises(ValueError):
        deflated_sharpe_probability(0.1, 250, 0.0, 3.0, n_trials=0, sr_variance=0.001)


def test_effective_trials_identical_columns_is_one() -> None:
    base = np.random.default_rng(1).normal(size=500)
    daily = pd.DataFrame({f"v{i}": base for i in range(10)})
    assert effective_trials(daily) == 1


def test_effective_trials_constant_columns_is_one() -> None:
    daily = pd.DataFrame({f"v{i}": np.zeros(100) for i in range(5)})
    assert effective_trials(daily) == 1


def test_effective_trials_independent_noise_is_n() -> None:
    rng = np.random.default_rng(2)
    daily = pd.DataFrame(rng.normal(size=(2_000, 10)), columns=[f"v{i}" for i in range(10)])
    assert effective_trials(daily) == 10


def test_effective_trials_single_column_and_empty() -> None:
    assert effective_trials(pd.DataFrame({"a": [1.0, 2.0, 3.0]})) == 1
    with pytest.raises(ValueError):
        effective_trials(pd.DataFrame())


def test_pbo_noise_near_half() -> None:
    rng = np.random.default_rng(3)
    daily = pd.DataFrame(rng.normal(size=(1_000, 20)), columns=[f"v{i}" for i in range(20)])
    assert 0.3 <= pbo_cscv(daily) <= 0.7


def test_pbo_true_edge_low() -> None:
    rng = np.random.default_rng(4)
    values = rng.normal(size=(1_000, 20))
    # Deliberate +0.3/day drift (controller instruction): the brief's 3σ/√days edge is too weak
    # to give a reliably low PBO.
    values[:, 0] += 0.3
    daily = pd.DataFrame(values, columns=[f"v{i}" for i in range(20)])
    assert pbo_cscv(daily) <= 0.1


def test_pbo_needs_even_splits() -> None:
    daily = pd.DataFrame(np.random.default_rng(5).normal(size=(100, 4)))
    with pytest.raises(ValueError):
        pbo_cscv(daily, splits=15)
    with pytest.raises(ValueError):
        pbo_cscv(daily, splits=0)


def test_pbo_needs_two_columns() -> None:
    with pytest.raises(ValueError):
        pbo_cscv(pd.DataFrame({"a": np.zeros(100)}), splits=4)


def _reference_pbo(values: np.ndarray, splits: int) -> float:
    import itertools

    size = values.shape[0] // splits
    blocks = [values[k * size : (k + 1) * size] for k in range(splits)]

    def sharpe(b: np.ndarray) -> np.ndarray:
        return np.asarray(b.mean(axis=0) / b.std(axis=0, ddof=1))

    logits = []
    for chosen in itertools.combinations(range(splits), splits // 2):
        train = np.vstack([blocks[k] for k in chosen])
        test = np.vstack([blocks[k] for k in range(splits) if k not in chosen])
        best = int(np.argmax(sharpe(train)))
        rank = float(stats.rankdata(sharpe(test))[best])
        w = rank / (values.shape[1] + 1)
        logits.append(math.log(w / (1 - w)))
    return float(np.mean(np.array(logits) <= 0.0))


def test_pbo_fast_matches_reference() -> None:
    values = np.random.default_rng(6).normal(size=(400, 6))
    values[:, 1] += 0.05
    assert pbo_cscv(pd.DataFrame(values), splits=8) == _reference_pbo(values, 8)


def test_pbo_is_fast() -> None:
    import time

    daily = pd.DataFrame(np.random.default_rng(7).normal(size=(1_000, 20)))
    start = time.perf_counter()
    pbo_cscv(daily)
    assert (
        time.perf_counter() - start < 2.0
    )  # generous for loaded CI; the old loop took ~1.5 s per 16-split call


def test_pbo_rejects_nan() -> None:
    values = np.random.default_rng(8).normal(size=(100, 4))
    values[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        pbo_cscv(pd.DataFrame(values), splits=4)


def test_effective_trials_rejects_nan() -> None:
    values = np.random.default_rng(9).normal(size=(100, 4))
    values[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        effective_trials(pd.DataFrame(values))


def test_pbo_drops_remainder_rows() -> None:
    values = np.random.default_rng(10).normal(size=(1_003, 5))
    assert pbo_cscv(pd.DataFrame(values), splits=16) == pbo_cscv(
        pd.DataFrame(values[:992]), splits=16
    )


def test_pbo_fewer_rows_than_splits_raises() -> None:
    with pytest.raises(ValueError, match="at least 16 rows"):
        pbo_cscv(pd.DataFrame(np.random.default_rng(11).normal(size=(10, 3))), splits=16)


def test_effective_trials_cut_is_a_parameter() -> None:
    daily = pd.DataFrame(np.random.default_rng(3).normal(size=(500, 6)))
    assert effective_trials(daily) > 1
    assert effective_trials(daily, cut=0.99) == 1


def test_effective_trials_parameter_sweep_vs_distinct_ideas() -> None:
    rng = np.random.default_rng(7)
    days = pd.date_range("2024-01-01", periods=250, freq="D", tz="UTC")
    base = rng.normal(0.0, 1.0, len(days))
    # 60 variants of one idea: tiny parameter changes, near-identical daily R
    sweep = pd.DataFrame(
        {f"v{k}": base + rng.normal(0.0, 0.02, len(days)) for k in range(60)}, index=days
    )
    assert effective_trials(sweep) <= 3
    # 10 independent ideas
    ideas = pd.DataFrame(
        {f"s{k}": np.random.default_rng(100 + k).normal(0.0, 1.0, len(days)) for k in range(10)},
        index=days,
    )
    assert 8 <= effective_trials(ideas) <= 10
