"""Paired significance testing (Phase 22, D13): a sign-flip permutation test on paired
per-query differences. Query is the statistical unit throughout (D13).

D20 correction (2026-09-23, see docs/METHODOLOGICAL_DECISIONS.md): the p-value is now
computed as the finite-sample-corrected `(b + 1) / (B + 1)` (Davison & Hinkley, 1997,
*Bootstrap Methods and Their Application*, §4.2; also North, Curtis & Sham, 2002, *"A
Note on the Calculation of Empirical P Values from Monte Carlo Procedures"*, AJHG),
where `b` is the number of permuted statistics at least as extreme as the observed one
and `B` is the number of permutations. This treats the observed statistic itself as one
member of its own reference distribution, which is what a permutation test actually
estimates, and guarantees `p_value > 0` (the previous `b / B` formula could -- and did,
for MR_JOB_ORDER in the pilot -- report an exact `0.0`, which overstates the precision
achievable with a finite number of permutations and is not a valid probability
estimate: the true p-value is provably >= 1/(B+1), never exactly 0).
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
    pair's sign `n_permutations` times. The returned `p_value` is `(b + 1) / (B + 1)`
    (D20) and is therefore always in `[1/(B+1), 1]`, never exactly 0.
    """
    a = np.asarray(values_a, dtype=float)
    b_arr = np.asarray(values_b, dtype=float)
    if len(a) != len(b_arr):
        raise ValueError("paired_permutation_test requires values_a and values_b to be the same length (paired).")
    n = len(a)
    diff = a - b_arr
    observed = float(diff.mean())

    if n == 0:
        return {"observed_diff": float("nan"), "p_value": float("nan"), "n": 0, "n_permutations": n_permutations}

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
    perm_means = (signs * diff).mean(axis=1)

    n_at_least_as_extreme = int((np.abs(perm_means) >= abs(observed) - 1e-12).sum())
    p_value = (n_at_least_as_extreme + 1) / (n_permutations + 1)  # D20: (b+1)/(B+1)

    return {
        "observed_diff": observed,
        "p_value": p_value,
        "n": n,
        "n_permutations": n_permutations,
        "min_achievable_p_value": 1.0 / (n_permutations + 1),
    }


def format_p_value(p_value: float, n_permutations: int | None = None) -> str:
    """Display-precision formatting that never prints an exact zero (D20).

    If `n_permutations` is given and `p_value` equals the minimum value achievable
    with that many permutations (i.e. `b == 0`), renders as `"p < <min>"` instead of a
    misleadingly precise decimal. Full machine-readable precision is always preserved
    separately in CSV output -- this function is for human-readable presentation only.
    """
    if p_value != p_value:  # NaN
        return "NaN"
    if n_permutations is not None:
        min_p = 1.0 / (n_permutations + 1)
        if p_value <= min_p + 1e-15:
            return f"p < {min_p:.4g}"
    if p_value < 0.0001:
        return "p < 0.0001"
    return f"p = {p_value:.4f}"
