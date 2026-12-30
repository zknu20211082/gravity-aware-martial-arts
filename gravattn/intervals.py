"""Half-widths of split conformal intervals for repeated measurements."""

import numpy as np


def weighted_quantile(residual, weight, level):
    """Smallest residual with cumulative weight of at least level.

    The remaining weight is placed at infinity, so the result can be infinite.
    """
    order = np.argsort(residual)
    k = np.searchsorted(np.cumsum(weight[order]), level - 1e-12)
    return float(residual[order][k]) if k < len(residual) else np.inf


def pooled(residual, alpha):
    """Treat every calibration clip as one exchangeable observation."""
    residual = np.asarray(residual)
    n = len(residual)
    return weighted_quantile(residual, np.full(n, 1 / (n + 1)), 1 - alpha)


def hierarchical(residual, group, alpha):
    """Hierarchical conformal prediction: a clip of participant i has weight 1 / ((n + 1) N_i)."""
    residual = np.asarray(residual)
    names, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    weight = 1 / ((len(names) + 1) * counts[inverse])
    return weighted_quantile(residual, weight, 1 - alpha)
