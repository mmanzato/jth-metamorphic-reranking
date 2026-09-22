"""Tests for src/jth_mr/statistics/clustering.py (D21 / Issue 3 & 4)."""

from __future__ import annotations

import pandas as pd

from jth_mr.statistics.bootstrap import bootstrap_mean_ci
from jth_mr.statistics.clustering import aggregate_to_query_level, cluster_summary


def _mr_job_order_raw() -> pd.DataFrame:
    """30 queries x 3 MR_JOB_ORDER variants each = 90 raw rows, mirroring the pilot's
    actual shape (3 seeds x 30 queries).
    """
    rows = []
    for q in range(30):
        for variant, rbo in zip(["seed101", "seed202", "seed303"], [0.7, 0.8, 0.9]):
            rows.append({"query_id": f"q{q}", "mr_name": "MR_JOB_ORDER", "variant": variant, "rbo": rbo})
    return pd.DataFrame(rows)


def test_job_order_variants_clustered_by_query():
    """MR_JOB_ORDER's 90 raw rows (30 queries x 3 variants) must collapse to exactly
    30 rows after query-level aggregation -- one independent statistical unit per
    query, never per raw permutation variant (D21).
    """
    raw = _mr_job_order_raw()
    assert len(raw) == 90

    ql = aggregate_to_query_level(raw, value_cols=["rbo"], query_col="query_id", extra_group_cols=["mr_name"])
    assert len(ql) == 30  # n_queries, not n_raw_variants
    assert (ql["n_raw_variants"] == 3).all()
    # Each query's aggregated RBO is the mean of its 3 variants: (0.7+0.8+0.9)/3
    assert ql["rbo"].round(6).eq(0.8).all()


def test_cluster_summary_reports_n_queries_separately_from_n_raw_rows():
    raw = _mr_job_order_raw()
    summary = cluster_summary(raw, query_col="query_id", extra_group_cols=["mr_name"])
    assert summary["n_queries"] == 30
    assert summary["n_raw_rows"] == 90
    assert summary["variants_per_query"] == 3
    assert summary["variants_per_query_is_uniform"] is True


def test_repeat_control_clustered_by_query():
    """3 replicates per query produce 3 pairwise comparisons (1-2, 1-3, 2-3) per
    query; these must also collapse to one row per query before any inference.
    """
    rows = []
    for q in range(10):
        for pair, rbo in zip(["1-2", "1-3", "2-3"], [1.0, 0.95, 0.9]):
            rows.append({"query_id": f"q{q}", "replicate_pair": pair, "rbo": rbo})
    raw = pd.DataFrame(rows)
    assert len(raw) == 30  # 10 queries x 3 pairs

    ql = aggregate_to_query_level(raw, value_cols=["rbo"], query_col="query_id")
    assert len(ql) == 10  # n_queries, not n_raw_pairs
    assert (ql["n_raw_variants"] == 3).all()


def test_clustered_bootstrap_uses_query_as_unit():
    """A bootstrap CI computed on the raw (pseudo-replicated) 90-row table is narrower
    than one computed on the properly-aggregated 30-row (query-level) table for the
    same underlying data with per-query noise -- demonstrating that skipping D21's
    aggregation step understates uncertainty (pseudo-replication).
    """
    import numpy as np
    rng = np.random.default_rng(0)
    # Each query has a "true" RBO drawn once, then 3 noisy raw variant observations
    # around it -- the noise is fake, but common in this repeated-measures shape.
    query_true = rng.uniform(0.6, 0.95, size=30)
    raw_rows = []
    for i, true_rbo in enumerate(query_true):
        for _ in range(3):
            raw_rows.append({"query_id": f"q{i}", "rbo": float(np.clip(true_rbo + rng.normal(0, 0.02), 0, 1))})
    raw_df = pd.DataFrame(raw_rows)
    assert len(raw_df) == 90

    ql_df = aggregate_to_query_level(raw_df, value_cols=["rbo"], query_col="query_id")
    assert len(ql_df) == 30

    raw_ci = bootstrap_mean_ci(raw_df["rbo"].tolist(), n_resamples=2000, seed=42)
    ql_ci = bootstrap_mean_ci(ql_df["rbo"].tolist(), n_resamples=2000, seed=42)

    raw_width = raw_ci["ci_upper"] - raw_ci["ci_lower"]
    ql_width = ql_ci["ci_upper"] - ql_ci["ci_lower"]
    # The raw (pseudo-replicated, n=90) CI is narrower because it treats 3 correlated
    # observations per query as if they were 3 independent ones -- exactly the bug
    # D21 fixes. The query-level (n=30) CI correctly reflects only between-query
    # variance.
    assert raw_width < ql_width
    # Point estimates should still be very close (same underlying data, just
    # different variance estimates).
    assert abs(raw_ci["estimate"] - ql_ci["estimate"]) < 0.02
