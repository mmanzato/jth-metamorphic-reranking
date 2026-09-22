"""Pipeline consistency assertions (Issue 11 / D23).

These guard against exactly the failure modes found during the 2026-09-23 correction
phase: tables silently mixing providers/models, inferential statistics run on more
observations than there are independent queries, and comparisons between rankings that
do not actually share a query/model/strategy/pool. Every assertion here raises
`ConsistencyError` (never silently warns) so a violation cannot slip into a published
table.
"""

from __future__ import annotations

import pandas as pd


class ConsistencyError(Exception):
    """A pipeline invariant was violated. Must not be caught and ignored -- fix the
    upstream data or the code that produced it.
    """


def assert_single_model_table(df: pd.DataFrame, model_col: str = "model", context: str = "") -> None:
    """(Issue 11 #1/#2) A table that is not explicitly a multi-model comparison must
    contain exactly one distinct value in `model_col`.
    """
    if model_col not in df.columns:
        raise ConsistencyError(f"{context}: expected a '{model_col}' column to verify single-model provenance.")
    distinct = df[model_col].dropna().unique()
    if len(distinct) == 0:
        raise ConsistencyError(f"{context}: '{model_col}' column is entirely empty -- cannot verify provenance.")
    if len(distinct) > 1:
        raise ConsistencyError(
            f"{context}: table mixes multiple models {sorted(distinct)} in column '{model_col}'. "
            f"A single-model table must contain exactly one model_id; if this is meant to be a "
            f"multi-model comparison table, call the explicit multi-model path instead."
        )


def assert_n_not_exceeding_unique_queries(
    n_observations: int, query_ids: list | pd.Series, context: str = "", clustered: bool = False,
) -> None:
    """(Issue 11 #3) Inferential statistics (CI, p-value) must not use n larger than
    the number of unique queries, unless `clustered=True` is explicitly passed by a
    method that has already accounted for the clustering (e.g. a cluster bootstrap
    resampling whole queries, or an aggregated-to-query-level table, in which case
    `n_observations` IS the unique-query count by construction and this check is
    trivially satisfied).
    """
    n_unique = len(set(query_ids))
    if n_observations > n_unique and not clustered:
        raise ConsistencyError(
            f"{context}: n_observations={n_observations} exceeds n_unique_queries={n_unique}. "
            f"Raw per-variant/per-replicate rows are not independent statistical units (D21) -- "
            f"aggregate to query level first, or pass clustered=True from a method that already "
            f"accounts for the clustering (e.g. a cluster bootstrap)."
        )


def assert_transformation_applied(df: pd.DataFrame, context: str = "") -> None:
    """(Issue 11 #4) No row with `transformation_applied == False` (or missing) may be
    present in a table feeding a statistical summary of metamorphic robustness.
    """
    if "transformation_applied" not in df.columns:
        return  # column absent means the caller never attached audit provenance; not this function's job to require it
    bad = df[~df["transformation_applied"].fillna(False)]
    if len(bad):
        raise ConsistencyError(
            f"{context}: {len(bad)} row(s) have transformation_applied=False (no-op or "
            f"not-applicable metamorphic conditions) and must be excluded before statistical "
            f"summary -- see artifacts/audit/invalid_existing_mr_cases.csv (D18)."
        )


def assert_matching_job_sets(source_ranking: list[str], transformed_ranking: list[str],
                              context: str = "") -> None:
    """(Issue 11 #5/#6/#8) A transformed ranking must cover EXACTLY the same job_id set
    as its query's source ranking (same candidate pool, same run family, same model --
    a mismatch here means two rankings from different queries/models/pools are being
    compared, which must never happen).
    """
    source_set = set(source_ranking)
    transformed_set = set(transformed_ranking)
    if source_set != transformed_set:
        raise ConsistencyError(
            f"{context}: source and transformed rankings cover different job sets "
            f"(source has {len(source_set)}, transformed has {len(transformed_set)}, "
            f"symmetric difference size {len(source_set ^ transformed_set)}). This must never "
            f"happen for a legitimate same-query, same-model comparison -- check that the two "
            f"rankings were not accidentally drawn from different queries, models, or candidate pools."
        )


def assert_ranking_size(ranking: list[str], expected_size: int, context: str = "") -> None:
    """(Issue 11 #7) Every ranking must contain exactly `expected_size` UNIQUE job ids
    (the candidate pool size, e.g. 20)."""
    if len(ranking) != expected_size:
        raise ConsistencyError(f"{context}: ranking has {len(ranking)} items, expected exactly {expected_size}.")
    if len(set(ranking)) != len(ranking):
        raise ConsistencyError(f"{context}: ranking contains duplicate job ids.")


def assert_pool_hash_matches(recorded_hash: str, recomputed_hash: str, context: str = "") -> None:
    """(Issue 11 #6) The candidate-pool content hash recorded for a query must match
    across the source condition and every MR condition derived from it.
    """
    if recorded_hash != recomputed_hash:
        raise ConsistencyError(
            f"{context}: candidate-pool hash mismatch (recorded={recorded_hash}, "
            f"recomputed={recomputed_hash}). The source and transformed conditions for this "
            f"query do not share the same candidate pool."
        )
