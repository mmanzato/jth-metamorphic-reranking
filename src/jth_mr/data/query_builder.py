"""Query construction for the candidate -> job task (Phase 7).

For each test candidate, constructs at most one experimental query: the candidate's
earliest eligible TEST-split process. Computes cold-start group and profile
completeness using only information available strictly before the query time.
"""

from __future__ import annotations

import pandas as pd

from jth_mr.features.human_features import profile_completeness


def prior_interactions(full_history: pd.DataFrame, candidate_id: str, query_time: pd.Timestamp) -> int:
    """prior_interactions(u, t) = number of processes involving u with
    process_start_time < t, computed over the FULL history (not just the train split),
    because this reflects what is chronologically knowable at time t regardless of
    which split a given process nominally belongs to (Phase 7).
    """
    mask = (full_history["candidate_id"] == candidate_id) & (full_history["process_start_time"] < query_time)
    return int(mask.sum())


def cold_start_group(n_prior: int, cold: int = 0, low_history_max: int = 2) -> str:
    if n_prior <= cold:
        return "cold"
    if n_prior <= low_history_max:
        return "low_history"
    return "warm"


def build_candidate_to_job_queries(
    full_history: pd.DataFrame,
    test_split: pd.DataFrame,
    candidates_canonical: pd.DataFrame,
    core_fields: list[str],
    cold_start_thresholds: dict[str, int],
) -> pd.DataFrame:
    """Build one query per candidate: their earliest eligible TEST-split process.

    Returns a DataFrame with columns: query_id, candidate_id, target_job_id,
    query_time, last_stage_reached, stage_depth, n_prior_interactions,
    cold_start_group, profile_completeness.
    """
    test_sorted = test_split.sort_values("process_start_time", kind="mergesort")
    earliest_per_candidate = test_sorted.drop_duplicates(subset=["candidate_id"], keep="first")

    cand_by_id = candidates_canonical.set_index("candidate_id")

    rows = []
    for _, row in earliest_per_candidate.iterrows():
        cid = row["candidate_id"]
        qtime = row["process_start_time"]
        n_prior = prior_interactions(full_history, cid, qtime)
        group = cold_start_group(
            n_prior,
            cold=cold_start_thresholds["cold"],
            low_history_max=cold_start_thresholds["low_history_max"],
        )
        if cid in cand_by_id.index:
            cand_row = cand_by_id.loc[cid]
            field_values = {f: cand_row.get(f"{f}_set", None) for f in core_fields}
        else:
            field_values = {f: None for f in core_fields}
        completeness = profile_completeness(field_values, core_fields)

        rows.append({
            "query_id": f"q_{cid}",
            "candidate_id": cid,
            "target_job_id": row["job_id"],
            "target_application_id": row["application_id"],
            "query_time": qtime,
            "last_stage_reached": row["last_stage_reached"],
            "stage_depth": row["stage_depth"],
            "n_prior_interactions": n_prior,
            "cold_start_group": group,
            "profile_completeness": completeness,
        })

    return pd.DataFrame(rows)
