"""Paired tests for two systems scored on the same questions."""
import math  # binomial coefficients

import numpy as np  # arrays


def mcnemar(x, y):
    """Two-sided exact McNemar p-value for paired 0/1 vectors; also returns (x-only wins, y-only wins)."""
    b, c = int(np.sum((x == 1) & (y == 0))), int(np.sum((x == 0) & (y == 1)))
    n = b + c
    if n == 0:
        return 1.0, b, c
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail), b, c


def bootstrap_means(d, n_boot, rng):
    """Means of n_boot resamples (with replacement) of the per-question differences d."""
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    return d[idx].mean(1)
