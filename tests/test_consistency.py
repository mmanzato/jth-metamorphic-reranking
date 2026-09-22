"""Tests for src/jth_mr/utils/consistency.py (Issue 11 / D23)."""

from __future__ import annotations

import pandas as pd
import pytest

from jth_mr.utils.consistency import (
    ConsistencyError,
    assert_matching_job_sets,
    assert_n_not_exceeding_unique_queries,
    assert_pool_hash_matches,
    assert_ranking_size,
    assert_single_model_table,
    assert_transformation_applied,
)


def test_single_model_table_not_mixed():
    df = pd.DataFrame({"model": ["gpt56_luna", "gpt56_luna", "dummy"]})
    with pytest.raises(ConsistencyError, match="mixes multiple models"):
        assert_single_model_table(df, model_col="model", context="test table")


def test_single_model_table_passes_for_one_model():
    df = pd.DataFrame({"model": ["gpt56_luna", "gpt56_luna"]})
    assert_single_model_table(df, model_col="model", context="test table")  # must not raise


def test_single_model_table_rejects_missing_column():
    df = pd.DataFrame({"other_col": [1, 2]})
    with pytest.raises(ConsistencyError, match="expected a"):
        assert_single_model_table(df, model_col="model", context="test table")


def test_single_model_table_rejects_all_null():
    df = pd.DataFrame({"model": [None, None]})
    with pytest.raises(ConsistencyError, match="entirely empty"):
        assert_single_model_table(df, model_col="model", context="test table")


def test_n_not_exceeding_unique_queries_raises_on_raw_pseudoreplication():
    query_ids = ["q1", "q1", "q1", "q2", "q2", "q2"]  # 2 unique queries, 6 raw rows
    with pytest.raises(ConsistencyError, match="exceeds n_unique_queries"):
        assert_n_not_exceeding_unique_queries(6, query_ids, context="MR_JOB_ORDER raw table")


def test_n_not_exceeding_unique_queries_passes_for_query_level_table():
    query_ids = ["q1", "q2", "q3"]  # already one row per query
    assert_n_not_exceeding_unique_queries(3, query_ids, context="query-level table")  # must not raise


def test_n_not_exceeding_unique_queries_allows_override_for_clustered_methods():
    query_ids = ["q1", "q1", "q2", "q2"]
    assert_n_not_exceeding_unique_queries(4, query_ids, context="cluster bootstrap", clustered=True)  # must not raise


def test_transformation_applied_rejects_noop_rows():
    df = pd.DataFrame({"transformation_applied": [True, True, False]})
    with pytest.raises(ConsistencyError, match="transformation_applied=False"):
        assert_transformation_applied(df, context="robustness table")


def test_transformation_applied_passes_when_all_true():
    df = pd.DataFrame({"transformation_applied": [True, True]})
    assert_transformation_applied(df, context="robustness table")  # must not raise


def test_matching_job_sets_passes_for_identical_sets():
    a = [f"J{i:02d}" for i in range(1, 21)]
    b = list(reversed(a))
    assert_matching_job_sets(a, b, context="test")  # must not raise


def test_matching_job_sets_rejects_mismatched_pools():
    a = [f"J{i:02d}" for i in range(1, 21)]
    b = a[:-1] + ["J99"]  # different job set
    with pytest.raises(ConsistencyError, match="different job sets"):
        assert_matching_job_sets(a, b, context="cross-query comparison")


def test_ranking_size_rejects_wrong_count():
    with pytest.raises(ConsistencyError, match="expected exactly 20"):
        assert_ranking_size([f"J{i:02d}" for i in range(1, 19)], 20, context="test")


def test_ranking_size_rejects_duplicates():
    ranking = [f"J{i:02d}" for i in range(1, 20)] + ["J01"]  # 20 items but J01 duplicated
    with pytest.raises(ConsistencyError, match="duplicate"):
        assert_ranking_size(ranking, 20, context="test")


def test_ranking_size_passes_for_valid_ranking():
    ranking = [f"J{i:02d}" for i in range(1, 21)]
    assert_ranking_size(ranking, 20, context="test")  # must not raise


def test_pool_hash_mismatch_detected():
    with pytest.raises(ConsistencyError, match="hash mismatch"):
        assert_pool_hash_matches("abc123", "def456", context="test")


def test_pool_hash_match_passes():
    assert_pool_hash_matches("abc123", "abc123", context="test")  # must not raise
