#!/usr/bin/env python3
"""Build temporally-eligible Top-20 candidate pools for every TEST query (Phase 9).

For each test query (candidate_id, query_time): eligible jobs are those with
job.create_date <= query_time, scored by the trained retriever, Top-20 selected. The
held-out target job is NEVER forcibly inserted. Each pool is saved with a content hash
BEFORE any LLM sees it. Recall@20 and the two evaluation populations (A: all queries,
B: queries where the target naturally landed in the Top-20) are computed and recorded.

Usage:
    python scripts/05_build_candidate_pools.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.data.preprocess import add_process_start_time, add_stage_depth, load_history_raw, read_canonical_parquet  # noqa: E402
from jth_mr.data.query_builder import build_candidate_to_job_queries  # noqa: E402
from jth_mr.data.schemas import CORE_LIST_FIELDS  # noqa: E402
from jth_mr.retrieval.eligibility import JobEligibilityIndex  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.hashing import short_hash  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.manifests import ManifestWriter, new_run_id  # noqa: E402

logger = get_logger("scripts.05_build_candidate_pools")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)

    processed_dir = root / paths_cfg["processed_data_dir"]
    raw_dir = root / paths_cfg["raw_data_dir"]
    pools_dir = root / paths_cfg["candidate_pools_dir"]
    pools_dir.mkdir(parents=True, exist_ok=True)

    candidates = read_canonical_parquet(processed_dir / "candidates.parquet")
    jobs = read_canonical_parquet(processed_dir / "jobs.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    logger.info("Loading full history (for prior-interaction counts) and recomputing process_start_time...")
    full_history = load_history_raw(raw_dir / "history.csv")
    full_history = add_process_start_time(full_history)
    full_history = add_stage_depth(full_history)

    logger.info("Building candidate->job queries (one per test candidate: earliest eligible TEST process)...")
    queries = build_candidate_to_job_queries(
        full_history=full_history,
        test_split=test_df,
        candidates_canonical=candidates,
        core_fields=CORE_LIST_FIELDS,
        cold_start_thresholds=exp_cfg["cold_start_thresholds"],
    )
    logger.info("Built %d queries.", len(queries))

    logger.info("Loading trained retriever...")
    with (root / "artifacts" / "models" / "logistic_retriever.pkl").open("rb") as fh:
        retriever = pickle.load(fh)

    eligibility = JobEligibilityIndex(jobs)
    k = exp_cfg["retriever"]["candidate_pool_size"]

    pool_records = []
    n_target_ineligible = 0
    n_hits = 0
    for row in queries.itertuples(index=False):
        eligible = eligibility.eligible_job_ids(row.query_time).tolist()
        if row.target_job_id not in eligible:
            n_target_ineligible += 1
        top_k = retriever.top_k(row.candidate_id, row.query_time, eligible, candidates, jobs, k=k)
        in_top_k = row.target_job_id in top_k
        n_hits += int(in_top_k)

        pool_hash = short_hash({"query_id": row.query_id, "job_ids": sorted(top_k)})
        pool_records.append({
            "query_id": row.query_id,
            "candidate_id": row.candidate_id,
            "target_job_id": row.target_job_id,
            "query_time": str(row.query_time),
            "n_eligible_jobs": len(eligible),
            "pool_job_ids": top_k,
            "pool_size": len(top_k),
            "target_in_pool": in_top_k,
            "target_temporally_eligible": row.target_job_id in eligible,
            "pool_hash": pool_hash,
        })

    pools_df = pd.DataFrame(pool_records)
    queries_with_pools = queries.merge(
        pools_df[["query_id", "target_in_pool", "target_temporally_eligible", "n_eligible_jobs", "pool_hash"]],
        on="query_id",
    )

    # Only pools with exactly `k` unique jobs are usable (Phase 9 hard requirement).
    bad_pools = pools_df[pools_df["pool_size"] != k]
    if len(bad_pools):
        logger.warning("%d queries produced a pool with != %d jobs (likely too few temporally-eligible jobs); "
                        "these are excluded from both evaluation populations.", len(bad_pools), k)
    valid_pools = pools_df[pools_df["pool_size"] == k]

    population_a = queries_with_pools[queries_with_pools["query_id"].isin(valid_pools["query_id"])]
    population_b = population_a[population_a["target_in_pool"]]

    logger.info("Population A (end-to-end, valid pools): %d queries", len(population_a))
    logger.info("Population B (re-ranking-conditioned, target in Top-%d): %d queries", k, len(population_b))
    recall_at_k = len(population_b) / len(population_a) if len(population_a) else 0.0
    logger.info("Retriever Recall@%d over Population A queries: %.4f", k, recall_at_k)

    with pd.option_context("mode.chained_assignment", None):
        pools_out = pools_df.copy()
        pools_out["pool_job_ids"] = pools_out["pool_job_ids"].apply(json.dumps)
    pools_out.to_parquet(pools_dir / "candidate_pools.parquet", index=False)
    queries_with_pools.to_parquet(processed_dir / "test_queries.parquet", index=False)

    manifest = {
        "candidate_pool_size": k,
        "n_queries_total": int(len(queries)),
        "n_queries_target_temporally_ineligible": int(n_target_ineligible),
        "n_valid_pools": int(len(valid_pools)),
        "n_bad_pools": int(len(bad_pools)),
        "population_a_size": int(len(population_a)),
        "population_b_size": int(len(population_b)),
        "recall_at_k": recall_at_k,
        "cold_start_thresholds": exp_cfg["cold_start_thresholds"],
    }
    run_id = new_run_id("pools")
    mw = ManifestWriter(run_id, "build_candidate_pools", root / paths_cfg["manifests_dir"], root, root / paths_cfg["vendor_jth_dir"])
    mw.mark_start()
    mw.update(manifest)
    mw.mark_end()
    manifest_path = mw.write()
    logger.info("Manifest written to %s", manifest_path)
    logger.info("Candidate pools written to %s", pools_dir / "candidate_pools.parquet")
    logger.info("Test queries (with pool flags) written to %s", processed_dir / "test_queries.parquet")


if __name__ == "__main__":
    main()
