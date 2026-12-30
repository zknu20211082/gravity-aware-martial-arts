"""Participant-level tests and intervals."""

import itertools

import numpy as np

N_BOOTSTRAP = 20000


def sign_flip_test(d):
    """Two-sided sign-flip test of a zero mean.

    All sign assignments are enumerated for up to 16 participants. Larger samples use 200,000
    random assignments.
    """
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n <= 16:
        signs = np.array(list(itertools.product((1, -1), repeat=n)))
    else:
        signs = np.random.default_rng(0).choice((1, -1), (200000, n))
    extreme = (np.abs(signs @ d) / n >= abs(d.mean()) - 1e-12).sum()
    return extreme / len(signs) if n <= 16 else (extreme + 1) / (len(signs) + 1)


def bootstrap_ci(d, n_resamples=N_BOOTSTRAP):
    """Percentile interval of the mean. Every contrast uses the same resamples."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    index = np.random.default_rng(0).integers(0, len(d), (n_resamples, len(d)))
    return np.quantile(d[index].mean(1), [0.025, 0.975])


def benjamini_hochberg(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.empty_like(q)
    adjusted[order] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1)
    return adjusted


def contrast(name, d):
    """Mean difference with interval, P value, sign count and standardized effect size."""
    d = np.asarray(d, float)
    lo, hi = bootstrap_ci(d)
    return {
        "contrast": name,
        "mean": np.nanmean(d),
        "lo": lo,
        "hi": hi,
        "p": sign_flip_test(d),
        "positive": int((d > 0).sum()),
        "n": int(np.isfinite(d).sum()),
        "dz": np.nanmean(d) / np.nanstd(d, ddof=1),
    }
