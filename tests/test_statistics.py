"""Tests for src/jth_mr/statistics/* (Phase 30: bootstrap reproducibility)."""

from __future__ import annotations

import numpy as np
import pytest

from jth_mr.statistics.bootstrap import bootstrap_mean_ci, paired_bootstrap_diff_ci
from jth_mr.statistics.hypothesis_tests import format_p_value, paired_permutation_test
from jth_mr.statistics.multiple_testing import benjamini_hochberg


def test_bootstrap_mean_ci_is_reproducible_given_same_seed():
    values = [0.1, 0.5, 0.9, 0.3, 0.7, 0.2, 0.8]
    r1 = bootstrap_mean_ci(values, n_resamples=500, seed=42)
    r2 = bootstrap_mean_ci(values, n_resamples=500, seed=42)
    assert r1 == r2


def test_bootstrap_mean_ci_different_seed_can_differ():
    values = [0.1, 0.5, 0.9, 0.3, 0.7, 0.2, 0.8]
    r1 = bootstrap_mean_ci(values, n_resamples=500, seed=1)
    r2 = bootstrap_mean_ci(values, n_resamples=500, seed=2)
    assert r1["estimate"] == r2["estimate"]  # point estimate is seed-independent
    assert r1["ci_lower"] != r2["ci_lower"] or r1["ci_upper"] != r2["ci_upper"]


def test_bootstrap_ci_contains_the_estimate():
    values = [0.2, 0.4, 0.6, 0.8, 1.0]
    r = bootstrap_mean_ci(values, n_resamples=2000, seed=42)
    assert r["ci_lower"] <= r["estimate"] <= r["ci_upper"]


def test_paired_bootstrap_diff_ci_requires_equal_length():
    import pytest
    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci([1, 2, 3], [1, 2])


def test_paired_permutation_test_no_difference_gives_high_p_value():
    values = [0.5] * 20
    result = paired_permutation_test(values, values, n_permutations=1000, seed=42)
    assert result["observed_diff"] == 0.0
    assert result["p_value"] == 1.0


def test_paired_permutation_test_clear_difference_gives_low_p_value():
    a = [1.0] * 30
    b = [0.0] * 30
    result = paired_permutation_test(a, b, n_permutations=2000, seed=42)
    assert result["p_value"] < 0.01


def test_benjamini_hochberg_rejects_clearly_significant():
    p_values = [0.001, 0.002, 0.5, 0.8]
    result = benjamini_hochberg(p_values, alpha=0.05)
    assert result["rejected"][0] is True
    assert result["rejected"][1] is True
    assert result["rejected"][2] is False


def test_benjamini_hochberg_empty_input():
    result = benjamini_hochberg([], alpha=0.05)
    assert result["rejected"] == []


def test_permutation_pvalue_never_zero():
    """D20: even when the observed statistic is more extreme than every single one of
    B permuted statistics, p_value must be (0+1)/(B+1), never exactly 0.0.
    """
    # Constant, maximal-magnitude difference -> observed is (almost certainly) more
    # extreme than all sign-flip permutations except the identity flip itself.
    a = [1.0] * 40
    b = [0.0] * 40
    result = paired_permutation_test(a, b, n_permutations=5000, seed=7)
    assert result["p_value"] > 0.0
    assert result["p_value"] >= 1.0 / (5000 + 1) - 1e-12
    assert result["p_value"] == pytest.approx(1.0 / 5001)


def test_permutation_pvalue_formula_is_b_plus_1_over_B_plus_1():
    a = [1.0] * 40
    b = [0.0] * 40
    n_perm = 3000
    result = paired_permutation_test(a, b, n_permutations=n_perm, seed=7)
    # b (count of permutations at least as extreme) recoverable from the formula:
    b_count = round(result["p_value"] * (n_perm + 1) - 1)
    assert b_count >= 0
    assert result["p_value"] == pytest.approx((b_count + 1) / (n_perm + 1))


def test_format_p_value_never_prints_exact_zero():
    formatted = format_p_value(0.0, n_permutations=10000)
    assert formatted.startswith("p < ")
    assert formatted not in ("p = 0", "p = 0.0000", "p < 0", "p < 0.0000")
    assert "0.0000" not in format_p_value(1.0 / 10001, n_permutations=10000)
    assert format_p_value(0.5, n_permutations=10000).startswith("p = 0.5")


def test_bh_adjusted_pvalues_valid():
    """Raw p-values from paired_permutation_test are always > 0 (D20); their BH
    adjustment must always be > 0 and <= 1.
    """
    rng = np.random.default_rng(0)
    raw_p_values = []
    for _ in range(10):
        a = rng.normal(0, 1, size=20).tolist()
        b = rng.normal(0, 1, size=20).tolist()
        result = paired_permutation_test(a, b, n_permutations=500, seed=1)
        assert result["p_value"] > 0.0
        raw_p_values.append(result["p_value"])

    fdr = benjamini_hochberg(raw_p_values, alpha=0.05)
    for adjusted in fdr["adjusted_p_values"]:
        assert adjusted > 0.0
        assert adjusted <= 1.0

