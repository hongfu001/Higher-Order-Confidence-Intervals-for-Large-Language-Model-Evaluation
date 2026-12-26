"""One-sided Pooled, Armwise and VarAdapt baselines."""

import math

import numpy as np
from scipy import stats


def _bennett_cutoff(variance, level):
    target = math.log(1 / level)

    def h(x):
        return (1 + x) * np.log1p(x) - x

    lo, hi = np.zeros_like(variance), np.ones_like(variance)
    while (too_small := variance * h(hi / variance) < target).any():
        hi = np.where(too_small, hi * 2, hi)
    for _ in range(100):
        mid = (lo + hi) / 2
        enough = variance * h(mid / variance) >= target
        hi = np.where(enough, mid, hi)
        lo = np.where(enough, lo, mid)
    return hi


def _clopper_pearson(x, n, level):
    lo = np.where(x == 0, 0.0, stats.beta.ppf(level, np.maximum(x, 1), n - x + 1))
    hi = np.where(x == n, 1.0, stats.beta.ppf(1 - level, x + 1, np.maximum(n - x, 1)))
    return lo, hi


def variance_adaptive(s, counts, q, n, t, alpha):
    """VarAdapt with the smaller of the Bennett and Berry–Esseen cutoffs."""
    eta = 0.2 * alpha
    l1, u1 = _clopper_pearson(counts @ (q >= 1).astype(float), t, eta / 4)
    l2, u2 = _clopper_pearson(counts @ (q == 2).astype(float), t, eta / 4)
    lower = n * np.clip((l1 + l2) / 3, 0, 0.5)
    upper = n * np.clip((u1 + u2) / 3, 0, 0.5)
    empty = (l1 + l2) / 3 > 0.5

    bennett = _bennett_cutoff(upper, alpha - eta)
    normal = np.full(s.shape, np.inf)
    positive = lower > 0
    beta = np.where(positive, alpha - eta - 0.56 / np.sqrt(np.where(positive, lower, 1)), -1)
    good = beta > 0
    normal[good] = np.sqrt(upper[good]) * stats.norm.ppf(1 - beta[good])
    cutoff = np.where(empty, 2 * n, np.minimum(bennett, normal))
    return (s - cutoff) / n


def monotone_lower(n, level):
    """Mattner–Tasto lower endpoints indexed by the observed count."""
    result = np.zeros(n + 1)
    result[1] = level / n
    x = np.arange(2, n + 1)
    result[2:] = stats.beta.ppf(level, x, n - x + 1)
    return result
