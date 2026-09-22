"""Tests for src/jth_mr/metrics/effectiveness.py."""

from __future__ import annotations

import math

from jth_mr.metrics.effectiveness import effectiveness_summary, hit_rate_at_k, ndcg_at_k, reciprocal_rank

RANKING = [f"J{i:02d}" for i in range(1, 21)]


def test_hit_rate_at_k_hit():
    assert hit_rate_at_k(RANKING, "J03", k=5) == 1.0


def test_hit_rate_at_k_miss():
    assert hit_rate_at_k(RANKING, "J15", k=5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(RANKING, "J01") == 1.0
    assert reciprocal_rank(RANKING, "J04") == 0.25
    assert reciprocal_rank(RANKING, "J99") == 0.0


def test_ndcg_at_k_rank_one_is_one():
    assert ndcg_at_k(RANKING, "J01", k=10) == 1.0


def test_ndcg_at_k_matches_formula():
    # target at rank 3 -> 1/log2(3+1) = 0.5
    assert math.isclose(ndcg_at_k(RANKING, "J03", k=10), 0.5)


def test_ndcg_at_k_outside_k_is_zero():
    assert ndcg_at_k(RANKING, "J15", k=10) == 0.0


def test_effectiveness_summary_shape():
    summary = effectiveness_summary(RANKING, "J01", ks=[1, 5, 10])
    assert set(summary.keys()) == {"hit_rate_at_1", "hit_rate_at_5", "hit_rate_at_10", "mrr", "ndcg_at_10"}
    assert summary["hit_rate_at_1"] == 1.0
    assert summary["mrr"] == 1.0
