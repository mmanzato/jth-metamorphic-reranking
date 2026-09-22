"""Paired significance testing (Phase 22, D13): a sign-flip permutation test on paired
per-query differences. Query is the statistical unit throughout (D13).
"""

from __future__ import annotations

import numpy as np


def paired_permutation_test(
    values_a: list[float],
    values_b: list[float],
    n_permutations: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired permutation test (sign-flip) for H0: mean(a - b) == 0.

    Under H0, the sign of each paired difference is exchangeable, so the null
    distribution of the mean difference is approximated by randomly flipping each
    pair's sign `n_permutations` times.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("paired_permutation_test requires values_a and values_b to be the same length (paired).")
    n = len(a)
    diff = a - b
    observed = float(diff.mean())

    if n == 0:
        return {"observed_diff": float("nan"), "p_value": float("nan"), "n": 0}

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
    perm_means = (signs * diff).mean(axis=1)
    p_value = float((np.abs(perm_means) >= abs(observed) - 1e-12).mean())

    return {"observed_diff": observed, "p_value": p_value, "n": n, "n_permutations": n_permutations}
