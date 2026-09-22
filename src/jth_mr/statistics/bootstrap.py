"""Paired bootstrap confidence intervals (Phase 22, D13).

The query/candidate is always the statistical unit here: callers pass one value per
query (e.g., one RBO value per query for a given MR), never per-job values, to avoid
pseudo-replication from within-list rank dependence.
"""

from __future__ import annotations

import numpy as np


def bootstrap_mean_ci(
    values: list[float],
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap CI for the mean of `values` (one value per query)."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return {"estimate": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan"), "n": 0}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    resample_means = arr[idx].mean(axis=1)

    alpha = 1 - ci
    lower = float(np.percentile(resample_means, 100 * alpha / 2))
    upper = float(np.percentile(resample_means, 100 * (1 - alpha / 2)))
    return {"estimate": float(arr.mean()), "ci_lower": lower, "ci_upper": upper, "n": n}


def paired_bootstrap_diff_ci(
    values_a: list[float],
    values_b: list[float],
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap CI for mean(a) - mean(b), resampling QUERY INDICES jointly
    (paired) so the a/b correspondence per query is preserved in every resample.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("paired_bootstrap_diff_ci requires values_a and values_b to be the same length (paired).")
    n = len(a)
    if n == 0:
        return {"estimate": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan"), "n": 0}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)

    alpha = 1 - ci
    lower = float(np.percentile(diffs, 100 * alpha / 2))
    upper = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    return {"estimate": float(a.mean() - b.mean()), "ci_lower": lower, "ci_upper": upper, "n": n}
