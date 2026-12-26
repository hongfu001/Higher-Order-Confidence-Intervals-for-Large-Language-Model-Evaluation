"""Sampling laws shared by the Table 1 and Table 2 reproductions."""

import itertools

import numpy as np
from scipy import stats
from scipy.signal import fftconvolve


def gain(groups):
    """Fixed-benchmark gain of model 1 over model 0."""
    n = sum(size for size, _, _ in groups)
    return sum(size * (b1 - b0) for size, b0, b1 in groups) / n


def _binomial_sum(parts):
    pmf = np.array([1.0])
    for n, p in parts:
        if n:
            pmf = fftconvolve(pmf, stats.binom.pmf(np.arange(n + 1), n, p))
    pmf = np.clip(pmf, 0, None)
    return pmf / pmf.sum()


def primary_count(groups):
    """Probability mass function of S + N, where S sums paired differences."""
    parts = []
    for size, b0, b1 in groups:
        parts.extend(((size, b1), (size, 1 - b0)))
    return _binomial_sum(parts)


def count_design(groups, followups):
    """Laws of correct model-1 and incorrect model-0 counts for the baselines."""
    n = sum(size for size, _, _ in groups)
    extra = 3 * followups
    mean1 = sum(size * b1 for size, _, b1 in groups) / n
    mean0 = sum(size * b0 for size, b0, _ in groups) / n
    arm1 = [(size, b1) for size, _, b1 in groups] + [(extra, mean1)]
    arm0 = [(size, 1 - b0) for size, b0, _ in groups] + [(extra, 1 - mean0)]
    return n + extra, _binomial_sum(arm1), _binomial_sum(arm0)


def followup_law(groups):
    """Joint law of H, G and Q from one random problem with three fresh pairs."""
    n = sum(size for size, _, _ in groups)
    law = {}
    for size, b0, b1 in groups:
        for outcomes in itertools.product((0, 1), repeat=6):
            c1, c0 = outcomes[:3], outcomes[3:]
            p = size / n
            for x in c1:
                p *= b1 if x else 1 - b1
            for x in c0:
                p *= b0 if x else 1 - b0

            differences = [x - y for x, y in zip(c1, c0)]
            mean = sum(differences) / 3
            h = sum((x - mean) ** 2 for x in differences) / 2
            g = 1.5 * sum((x - mean) ** 3 for x in differences)
            q = int(len(set(c1)) > 1) + int(len(set(c0)) > 1)
            key = (round(h, 12), round(g, 12), q)
            law[key] = law.get(key, 0.0) + p

    keys = sorted(law)
    probs = np.array([law[key] for key in keys])
    return np.array(keys, dtype=float), probs / probs.sum()
