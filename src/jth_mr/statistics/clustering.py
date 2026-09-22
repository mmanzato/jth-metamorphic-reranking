"""Query-level clustering (D21): the primary statistical unit for every inferential
test in this project is the query/candidate, never a raw per-variant or per-replicate
observation.

Some metamorphic relations (MR_JOB_ORDER: 3 permutation variants per query) and the
exact-repeat control (3 replicate pairs per query) produce MULTIPLE raw rows per query.
These rows are repeated measurements of the same underlying query, not independent
draws -- averaging them to one row per query before any bootstrap/permutation test
prevents pseudo-replication (understated variance, inflated apparent significance).
"""

from __future__ import annotations

import pandas as pd


def aggregate_to_query_level(
    df: pd.DataFrame,
    value_cols: list[str],
    query_col: str = "query_id",
    extra_group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Collapse `df` to one row per (query_col[, extra_group_cols]) by averaging each
    of `value_cols` over all raw rows sharing that key.

    `extra_group_cols` lets a single call aggregate several MRs at once (group by
    query AND mr_name, for example) while still guaranteeing exactly one row per
    query within each group. Adds an `n_raw_variants` column recording how many raw
    rows were averaged into each output row -- this must always be reported alongside
    any query-level estimate (D21).
    """
    group_cols = [query_col] + (extra_group_cols or [])
    agg = df.groupby(group_cols, dropna=False)[value_cols].mean()
    counts = df.groupby(group_cols, dropna=False).size().rename("n_raw_variants")
    result = agg.join(counts).reset_index()
    return result


def cluster_summary(df: pd.DataFrame, query_col: str = "query_id",
                     extra_group_cols: list[str] | None = None) -> dict:
    """Report the n_queries / variants_per_query / n_raw_rows distinction that must
    accompany every clustered statistic (D21): e.g. for MR_JOB_ORDER,
    n_queries=30, variants_per_query=3 (if uniform), n_raw_rank_comparisons=90.
    """
    group_cols = [query_col] + (extra_group_cols or [])
    per_query_counts = df.groupby(group_cols, dropna=False).size()
    n_queries = df[group_cols].drop_duplicates().shape[0]
    n_raw_rows = int(len(df))
    variants_per_query = sorted(per_query_counts.unique().tolist())
    return {
        "n_queries": int(n_queries),
        "n_raw_rows": n_raw_rows,
        "variants_per_query_distinct_values": variants_per_query,
        "variants_per_query_is_uniform": len(variants_per_query) == 1,
        "variants_per_query": variants_per_query[0] if len(variants_per_query) == 1 else None,
    }
