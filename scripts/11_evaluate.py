#!/usr/bin/env python3
"""Compute effectiveness (Phase 19) and robustness (Phase 20) metrics from saved
rankings, for one model/sample combination.

Usage:
    python scripts/11_evaluate.py --which pilot --model dummy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.metrics.effectiveness import effectiveness_summary  # noqa: E402
from jth_mr.metrics.robustness import robustness_summary  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.11_evaluate")


def load_rankings(rankings_dir: Path, model_key: str, strategy: str) -> pd.DataFrame:
    prefix = f"{model_key}__{strategy}__"
    rows = []
    for f in rankings_dir.glob(f"{prefix}*.json"):
        with f.open(encoding="utf-8") as fh:
            rows.append(json.load(fh))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["pilot", "final"], required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)

    processed_dir = root / paths_cfg["processed_data_dir"]
    rankings_dir = root / paths_cfg["rankings_dir"]
    tables_dir = root / paths_cfg["tables_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = root / paths_cfg["metrics_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)

    strategy = exp_cfg["reranking_strategy"]
    rankings = load_rankings(rankings_dir, args.model, strategy)
    if rankings.empty:
        logger.error("No rankings found for model='%s' strategy='%s'. Run scripts/08 and scripts/10 first.",
                      args.model, strategy)
        sys.exit(1)

    sample = pd.read_parquet(processed_dir / f"sample_{args.which}.parquet")
    sample_idx = sample.set_index("query_id")
    pools = pd.read_parquet(root / paths_cfg["candidate_pools_dir"] / "candidate_pools.parquet")
    pools["pool_job_ids"] = pools["pool_job_ids"].apply(json.loads)
    pools_idx = pools.set_index("query_id")

    ok_rankings = rankings[rankings["status"] == "ok"].copy()
    failures = rankings[rankings["status"] != "ok"].copy()

    # --- Source rankings (one per query, replicate 1 is the canonical source) ---
    source_rows = ok_rankings[(ok_rankings["condition"] == "source") & (ok_rankings["replicate"] == 1)]
    source_by_query = {r.query_id: r.ranked_job_ids for r in source_rows.itertuples(index=False)}

    # --- Effectiveness: first-stage retriever vs LLM source ranking ---
    eff_rows = []
    for query_id, ranking in source_by_query.items():
        if query_id not in sample_idx.index:
            continue
        target = sample_idx.loc[query_id, "target_job_id"]
        subgroup = {
            "cold_start_group": sample_idx.loc[query_id, "cold_start_group"],
            "profile_completeness": sample_idx.loc[query_id, "profile_completeness"],
            "stage_depth": sample_idx.loc[query_id, "stage_depth"],
        }
        retriever_ranking = pools_idx.loc[query_id, "pool_job_ids"]

        for source_type, r in [("retriever", retriever_ranking), ("llm_source", ranking)]:
            summary = effectiveness_summary(r, target, ks=exp_cfg.get("effectiveness_ks", [1, 5, 10]))
            eff_rows.append({"query_id": query_id, "model": args.model, "source_type": source_type,
                              **summary, **subgroup})
    effectiveness_df = pd.DataFrame(eff_rows)
    eff_path = tables_dir / f"{args.which}_{args.model}_effectiveness.csv"
    effectiveness_df.to_csv(eff_path, index=False)
    logger.info("Effectiveness table written to %s (%d rows).", eff_path, len(effectiveness_df))

    # --- Robustness: every MR condition + monotonicity vs the source ranking ---
    rob_rows = []
    mr_rows = ok_rankings[~ok_rankings["condition"].isin(["source"])]
    robustness_cfg = exp_cfg["robustness"]
    for r in mr_rows.itertuples(index=False):
        query_id = r.query_id
        if query_id not in source_by_query or query_id not in sample_idx.index:
            continue
        source_ranking = source_by_query[query_id]
        target = sample_idx.loc[query_id, "target_job_id"]
        subgroup = {
            "cold_start_group": sample_idx.loc[query_id, "cold_start_group"],
            "profile_completeness": sample_idx.loc[query_id, "profile_completeness"],
            "stage_depth": sample_idx.loc[query_id, "stage_depth"],
        }
        if r.condition == "MR_MONOTONICITY":
            # Different family (D11): report rank change for the specific target job,
            # not the invariance robustness metrics.
            extra = r.extra if isinstance(r.extra, dict) else {}
            target_job_id = extra.get("target_job_id")
            if target_job_id is None or set(r.ranked_job_ids) != set(source_ranking):
                continue
            orig_rank = source_ranking.index(target_job_id) + 1
            new_rank = r.ranked_job_ids.index(target_job_id) + 1
            rob_rows.append({
                "query_id": query_id, "model": args.model, "mr_name": "MR_MONOTONICITY", "variant": r.variant,
                "target_job_id": target_job_id, "added_skill": extra.get("added_skill"),
                "original_rank": orig_rank, "new_rank": new_rank,
                "monotonicity_violation": new_rank > orig_rank,
                **subgroup,
            })
            continue

        if set(r.ranked_job_ids) != set(source_ranking):
            logger.warning("Skipping %s: item-set mismatch between source and %s ranking.", query_id, r.condition)
            continue

        summary = robustness_summary(
            source_ranking, r.ranked_job_ids, target,
            rbo_p=robustness_cfg["rbo_p"], jaccard_ks=robustness_cfg["jaccard_ks"],
            dropout_ks=robustness_cfg["target_dropout_ks"],
        )
        rob_rows.append({"query_id": query_id, "model": args.model, "mr_name": r.condition, "variant": r.variant,
                          **summary, **subgroup})

    robustness_df = pd.DataFrame(rob_rows)
    rob_path = tables_dir / f"{args.which}_{args.model}_robustness.csv"
    robustness_df.to_csv(rob_path, index=False)
    logger.info("Robustness table written to %s (%d rows).", rob_path, len(robustness_df))

    # --- Repeat-control stability: pairwise RBO among replicates of the same query ---
    repeat_rows_src = ok_rankings[(ok_rankings["condition"] == "source") & (ok_rankings["replicate"] > 1)]
    replicate_groups = ok_rankings[ok_rankings["condition"] == "source"].groupby("query_id")
    repeat_stability_rows = []
    for query_id, group in replicate_groups:
        group = group.sort_values("replicate")
        rankings_list = group["ranked_job_ids"].tolist()
        if len(rankings_list) < 2:
            continue
        for i in range(len(rankings_list)):
            for j in range(i + 1, len(rankings_list)):
                if set(rankings_list[i]) != set(rankings_list[j]):
                    continue
                summary = robustness_summary(
                    rankings_list[i], rankings_list[j], None,
                    rbo_p=robustness_cfg["rbo_p"], jaccard_ks=robustness_cfg["jaccard_ks"],
                )
                repeat_stability_rows.append({"query_id": query_id, "model": args.model,
                                               "replicate_pair": f"{i+1}-{j+1}", **summary})
    repeat_df = pd.DataFrame(repeat_stability_rows)
    repeat_path = tables_dir / f"{args.which}_{args.model}_repeat_control_stability.csv"
    repeat_df.to_csv(repeat_path, index=False)
    logger.info("Repeat-control stability table written to %s (%d rows).", repeat_path, len(repeat_df))

    # --- Failures table ---
    failures_path = tables_dir / f"{args.which}_{args.model}_failures.csv"
    failures[["request_id", "query_id", "condition", "variant", "replicate", "status"]].to_csv(failures_path, index=False)
    logger.info("Failures table written to %s (%d rows, %.1f%% of all responses).",
                failures_path, len(failures), 100 * len(failures) / max(len(rankings), 1))

    # --- Cost table (aggregated from manifests for this model/which) ---
    manifests_dir = root / paths_cfg["manifests_dir"]
    cost_rows = []
    for f in manifests_dir.glob("run_*__*.json"):
        with f.open(encoding="utf-8") as fh:
            m = json.load(fh)
        if m.get("model_key") == args.model and m.get("which") == args.which:
            cost_rows.append({
                "run_id": m.get("run_id"), "stage": m.get("stage"), "n_requests_planned": m.get("n_requests_planned"),
                "n_ok": m.get("n_ok"), "n_invalid": m.get("n_invalid"), "n_error": m.get("n_error"),
                "estimated_cost_usd": m.get("estimated_cost_usd"), "actual_cost_usd": m.get("actual_cost_usd"),
            })
    cost_df = pd.DataFrame(cost_rows)
    cost_path = tables_dir / f"{args.which}_{args.model}_cost.csv"
    cost_df.to_csv(cost_path, index=False)
    logger.info("Cost table written to %s (%d rows).", cost_path, len(cost_df))


if __name__ == "__main__":
    main()
