"""Tests for src/jth_mr/metrics/robustness.py (Phase 30)."""

from __future__ import annotations

import random

import pytest

from jth_mr.metrics.robustness import (
    jaccard_at_k,
    kendall_tau,
    mean_absolute_rank_displacement,
    rank_biased_overlap,
    target_dropout,
)

JOBS_20 = [f"J{i:02d}" for i in range(1, 21)]


def test_rbo_identical_rankings_equals_one():
    """Regression test: caught during pilot sanity-checking that the un-extrapolated
    base RBO formula caps out at 1-p^l (~0.878 for p=0.9, l=20) instead of 1.0 for two
    byte-identical rankings. See docs/METHODOLOGICAL_DECISIONS.md D12.
    """
    assert rank_biased_overlap(JOBS_20, JOBS_20, p=0.9) == pytest.approx(1.0)


def test_rbo_reversed_ranking_is_low():
    reversed_ranking = list(reversed(JOBS_20))
    rbo = rank_biased_overlap(JOBS_20, reversed_ranking, p=0.9)
    assert 0.0 <= rbo < 0.5


def test_rbo_top_weighted():
    """A swap near the top should hurt RBO more than an equivalent swap near the
    bottom (top-weighting is the whole point of RBO).
    """
    top_swap = list(JOBS_20)
    top_swap[0], top_swap[1] = top_swap[1], top_swap[0]

    bottom_swap = list(JOBS_20)
    bottom_swap[-1], bottom_swap[-2] = bottom_swap[-2], bottom_swap[-1]

    rbo_top = rank_biased_overlap(JOBS_20, top_swap, p=0.9)
    rbo_bottom = rank_biased_overlap(JOBS_20, bottom_swap, p=0.9)
    assert rbo_top < rbo_bottom


def test_rbo_requires_same_item_set():
    with pytest.raises(ValueError):
        rank_biased_overlap(JOBS_20, JOBS_20[:-1] + ["J99"], p=0.9)


def test_kendall_tau_identical_is_one():
    assert kendall_tau(JOBS_20, JOBS_20) == pytest.approx(1.0)


def test_kendall_tau_reversed_is_negative_one():
    assert kendall_tau(JOBS_20, list(reversed(JOBS_20))) == pytest.approx(-1.0)


def test_jaccard_at_k_identical_top_k():
    assert jaccard_at_k(JOBS_20, JOBS_20, k=5) == 1.0


def test_jaccard_at_k_disjoint_top_k():
    shuffled = JOBS_20[10:] + JOBS_20[:10]
    j = jaccard_at_k(JOBS_20, shuffled, k=5)
    assert j == 0.0


def test_mard_identical_is_zero():
    assert mean_absolute_rank_displacement(JOBS_20, JOBS_20) == 0.0


def test_mard_reversed_is_large():
    mard = mean_absolute_rank_displacement(JOBS_20, list(reversed(JOBS_20)))
    assert mard > 5.0


def test_target_dropout_detected():
    source = JOBS_20  # target at position 3 (index 2) -> in top 5
    transformed = list(JOBS_20)
    transformed.remove("J03")
    transformed.append("J03")  # now at the very end -> not in top 10
    assert target_dropout(source, transformed, "J03", k=5) is True
    assert target_dropout(source, transformed, "J03", k=10) is True


def test_target_dropout_not_triggered_when_target_stays_in_top_k():
    source = JOBS_20
    transformed = list(JOBS_20)
    rng = random.Random(1)
    tail = transformed[5:]
    rng.shuffle(tail)
    transformed = transformed[:5] + tail  # top 5 order preserved
    assert target_dropout(source, transformed, "J03", k=5) is False


def test_rbo_p09_cumulative_weight_math():
    """D19 correction: for p=0.9, cumulative weight through depth 10 is ~65% (NOT the
    previously mis-stated ~86%, which was actually the depth-20 figure), and through
    depth 20 is ~88%. Cumulative weight through depth d is `1 - p^d`.
    """
    p = 0.9
    weight_at_10 = 1 - p**10
    weight_at_20 = 1 - p**20

    assert weight_at_10 == pytest.approx(0.6513, abs=1e-4)
    assert weight_at_20 == pytest.approx(0.8784, abs=1e-4)
    # The old, wrong claim ("~86% by depth 10") must not hold:
    assert weight_at_10 != pytest.approx(0.86, abs=0.01)
    # Depth-20 weight must exceed depth-10 weight (monotonically increasing coverage).
    assert weight_at_20 > weight_at_10

