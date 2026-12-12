"""Overfitting statistics: probabilistic and deflated Sharpe, effective trials, PBO (CSCV)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm, rankdata

EULER_GAMMA = 0.5772156649
CLUSTER_CUT = 0.5


def probabilistic_sharpe(
    sr: float, n_obs: int, skew: float, kurtosis: float, sr_benchmark: float = 0.0
) -> float:
    """Probability that the true Sharpe ratio exceeds `sr_benchmark` (Bailey & López de Prado).

    `sr` is per observation (not annualised); `kurtosis` is non-excess (normal = 3).
    """
    if n_obs < 2:
        raise ValueError(f"need at least 2 observations, got {n_obs}")
    variance = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr**2
    if variance <= 0.0:
        raise ValueError(f"non-positive Sharpe variance term {variance}")
    z = (sr - sr_benchmark) * math.sqrt(n_obs - 1) / math.sqrt(variance)
    return float(norm.cdf(z))


def deflated_sharpe_probability(
    sr: float, n_obs: int, skew: float, kurtosis: float, n_trials: int, sr_variance: float
) -> float:
    """PSR against the expected maximum Sharpe of `n_trials` unskilled trials.

    `sr_variance` is the variance of the Sharpe ratios across the trials. One trial uses a
    zero benchmark.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be at least 1, got {n_trials}")
    if sr_variance < 0.0:
        raise ValueError(f"sr_variance must be non-negative, got {sr_variance}")
    if n_trials == 1:
        benchmark = 0.0
    else:
        benchmark = math.sqrt(sr_variance) * (
            (1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n_trials)
            + EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        )
    return probabilistic_sharpe(sr, n_obs, skew, kurtosis, sr_benchmark=float(benchmark))


def _correlation(daily: pd.DataFrame) -> np.ndarray:
    rho: np.ndarray = np.array(daily.corr(), dtype=float)
    values = daily.to_numpy(dtype=float)
    for i, j in zip(*np.where(np.isnan(rho)), strict=True):
        rho[i, j] = 1.0 if np.array_equal(values[:, i], values[:, j]) else 0.0
    np.fill_diagonal(rho, 1.0)
    return rho


def effective_trials(daily: pd.DataFrame, cut: float = CLUSTER_CUT) -> int:
    """Number of clusters of variants' daily R series (columns = variants).

    Distance sqrt((1 - rho) / 2), average linkage, cut at ``cut`` (default 0.5).
    """
    if daily.shape[1] == 0:
        raise ValueError("need at least one variant column")
    if daily.isna().any().any():
        raise ValueError("daily contains NaN; zero-fill missing days before calling")
    if daily.shape[1] == 1:
        return 1
    rho = _correlation(daily)
    dist = np.sqrt(np.clip((1.0 - rho) / 2.0, 0.0, None))
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    tree = linkage(squareform(dist, checks=False), "average")
    labels = fcluster(tree, t=cut, criterion="distance")
    return len(set(labels.tolist()))


def _sharpe_from_moments(total: np.ndarray, total_sq: np.ndarray, n: int) -> np.ndarray:
    """Sample (ddof=1) Sharpe per column from sums, sums of squares and the row count."""
    mean = total / n
    var = np.clip((total_sq - n * mean**2) / (n - 1), 0.0, None) if n > 1 else np.zeros_like(mean)
    std = np.sqrt(var)
    # Cancellation noise on constant columns must read as zero spread, as in a direct std.
    flat = std <= 1e-7 * np.sqrt(np.clip(total_sq / n, 0.0, None))
    out = np.zeros_like(mean)
    np.divide(mean, std, out=out, where=~flat & (std > 0))
    return out


def pbo_cscv(daily: pd.DataFrame, splits: int = 16) -> float:
    """Probability of backtest overfitting by combinatorially symmetric cross-validation.

    Rows are cut into `splits` contiguous equal blocks (remainder rows at the end dropped).
    For each choice of half the blocks as in-sample, the in-sample best column's
    out-of-sample relative rank w = rank / (n_cols + 1) (rank 1 = worst) gives a logit
    ln(w / (1 - w)); PBO is the share of logits <= 0. NaN input is rejected (zero-fill first).
    """
    n_cols = daily.shape[1]
    if n_cols < 2:
        raise ValueError(f"need at least 2 variant columns, got {n_cols}")
    if splits < 2 or splits % 2:
        raise ValueError(f"splits must be an even number >= 2, got {splits}")
    size = daily.shape[0] // splits
    if size < 1:
        raise ValueError(f"need at least {splits} rows, got {daily.shape[0]}")
    if daily.isna().any().any():
        raise ValueError("daily contains NaN; zero-fill missing days before calling")
    values = daily.to_numpy(dtype=float)[: size * splits]
    blocks = values.reshape(splits, size, n_cols)
    sums = blocks.sum(axis=1)
    sums_sq = (blocks**2).sum(axis=1)
    half = splits // 2
    combos = np.array(list(itertools.combinations(range(splits), half)), dtype=np.intp)
    in_sum = sums[combos].sum(axis=1)
    in_sq = sums_sq[combos].sum(axis=1)
    n_half = size * half
    train = _sharpe_from_moments(in_sum, in_sq, n_half)
    test = _sharpe_from_moments(sums.sum(axis=0) - in_sum, sums_sq.sum(axis=0) - in_sq, n_half)
    best = np.argmax(train, axis=1)
    ranks = rankdata(test, method="average", axis=1)
    rank = ranks[np.arange(len(combos)), best]
    omega = rank / (n_cols + 1)
    logits = np.log(omega / (1.0 - omega))
    return float(np.mean(logits <= 0.0))
