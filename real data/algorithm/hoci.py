"""The one-sided HOCI lower bound."""

import math

import numpy as np
from scipy import stats


def lower_bound(s, jitter, counts, h, g, n, t, alpha):
    """Apply the lattice, skewness and variance-estimation corrections."""
    sum_h, sum_h2, sum_g = counts @ h, counts @ (h * h), counts @ g
    hbar, gbar = sum_h / t, sum_g / t
    tau2 = np.maximum(sum_h2 - t * hbar ** 2, 0) / (t - 1)
    v = np.maximum(hbar, 1 / t)
    z = stats.norm.ppf(1 - alpha)
    critical = (z - gbar * (1 - z ** 2) / (6 * math.sqrt(n) * v ** 1.5)
                + z * (1 + z ** 2) / (8 * t) * tau2 / v ** 2)
    return (s + jitter) / n - critical * np.sqrt(v / n)
