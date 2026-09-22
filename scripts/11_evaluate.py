#!/usr/bin/env python3
"""Compute effectiveness (Phase 19) and robustness (Phase 20) metrics from saved
rankings, for one model/sample combination.

Correction phase (2026-09-23, D18/D21/D23): only MR conditions marked PASSED in the
re-audited `metamorphic_audit_{which}.csv` (produced by scripts/14_reaudit_prompts.py)
are used in robustness statistics -- NOT_APPLICABLE and FAILED (no-op) conditions are
recorded but excluded (D18). Robustness is written at TWO granularities: a raw
per-variant table (every valid comparison, for transparency/audit) and a query-level
table (one row per query x MR, averaged over that MR's variants for that query -- D21)
-- ALL inferential statistics (scripts/12) must use the query-level table, never the
raw one. Every output table is single-model (asserted) and traceable via a `model`
column plus the manifest this script itself writes.

Usage:
    python scripts/11_evaluate.py --which pilot --model gpt56_luna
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
from jth_mr.statistics.clustering import aggregate_to_query_level, cluster_summary  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.consistency import (  # noqa: E402
    ConsistencyError,
    assert_matching_job_sets,
    assert_ranking_size,
    assert_single_model_table,
)
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.manifests import ManifestWriter, new_run_id  # noqa: E402

logger = get_logger("scripts.11_evaluate")


def load_rankings(rankings_dir: Path, model_key: str, strategy: str) -> pd.DataFrame:
    prefix = f"{model_key}__{strategy}__"
    rows = []
    for f in rankings_dir.glob(f"{prefix}*.json"):
        with f.open(encoding="utf-8") as fh:
            rows.append(json.load(fh))
    return pd.DataFrame(rows)


def load_valid_mr_conditions(tables_dir: Path, which: str) -> pd.DataFrame | None:
    """The re-audited condition table (D18): one row per (query_id, mr_name, variant)
    with a `status` in {PASSED, NOT_APPLICABLE, FAILED}. Returns None (with a warning)
    if scripts/14_reaudit_prompts.py has not been run yet for this sample -- callers
    should fail loudly rather than silently include unaudited/no-op conditions.
    """
    path = tables_dir / f"metamorphic_audit_{which}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "status" not in df.columns:
        return None
    return df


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
    audit_dir = root / "artifacts" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    strategy = exp_cfg["reranking_strategy"]
    rankings = load_rankings(rankings_dir, args.model, strategy)
    if rankings.empty:
        logger.error("No cached rankings found for model='%s' strategy='%s'. This script reuses only "
                      "already-cached responses -- it makes no API calls.", args.model, strategy)
        sys.exit(1)
    logger.info("Loaded %d cached rankings for model='%s' (zero new API calls).", len(rankings), args.model)

    valid_mr_df = load_valid_mr_conditions(tables_dir, args.which)
    if valid_mr_df is None:
        logger.error("metamorphic_audit_%s.csv has no 'status' column -- run scripts/14_reaudit_prompts.py "
                      "--which %s first (D18). Refusing to compute robustness without it.", args.which, args.which)
        sys.exit(1)
    valid_keys = set(
        (r.query_id, r.mr_name, r.variant)
        for r in valid_mr_df[valid_mr_df["status"] == "PASSED"].itertuples(index=False)
    )
    n_not_applicable = int((valid_mr_df["status"] == "NOT_APPLICABLE").sum())
    n_failed = int((valid_mr_df["status"] == "FAILED").sum())
    logger.info("Re-audited MR conditions: %d PASSED, %d NOT_APPLICABLE, %d FAILED (excluded from analysis; D18).",
                len(valid_keys), n_not_applicable, n_failed)

    sample = pd.read_parquet(processed_dir / f"sample_{args.which}.parquet")
    sample_idx = sample.set_index("query_id")
    pools = pd.read_parquet(root / paths_cfg["candidate_pools_dir"] / "candidate_pools.parquet")
    pools["pool_job_ids"] = pools["pool_job_ids"].apply(json.loads)
    pools_idx = pools.set_index("query_id")
    pool_size = exp_cfg["retriever"]["candidate_pool_size"]

    ok_rankings = rankings[rankings["status"] == "ok"].copy()
    failures = rankings[rankings["status"] != "ok"].copy()

    # --- Source rankings (one per query, replicate 1 is the canonical source) ---
    source_rows = ok_rankings[(ok_rankings["condition"] == "source") & (ok_rankings["replicate"] == 1)]
    source_by_query: dict[str, list[str]] = {}
    for r in source_rows.itertuples(index=False):
        assert_ranking_size(r.ranked_job_ids, pool_size, context=f"source ranking for {r.query_id}")
        source_by_query[r.query_id] = r.ranked_job_ids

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
        assert_ranking_size(retriever_ranking, pool_size, context=f"retriever pool for {query_id}")
        assert_matching_job_sets(retriever_ranking, ranking, context=f"retriever vs LLM source ranking for {query_id}")

        for source_type, r in [("retriever", retriever_ranking), ("llm_source", ranking)]:
            summary = effectiveness_summary(r, target, ks=exp_cfg.get("effectiveness_ks", [1, 5, 10]))
            eff_rows.append({"query_id": query_id, "model": args.model, "provider": "n/a", "strategy": strategy,
                              "source_type": source_type, **summary, **subgroup})
    effectiveness_df = pd.DataFrame(eff_rows)
    try:
        assert_single_model_table(effectiveness_df, context="effectiveness table")
    except ConsistencyError as exc:
        logger.error(str(exc))
        sys.exit(1)
    eff_path = tables_dir / f"{args.which}_{args.model}_effectiveness.csv"
    effectiveness_df.to_csv(eff_path, index=False)
    logger.info("Effectiveness table written to %s (%d rows, n_queries=%d).",
                eff_path, len(effectiveness_df), effectiveness_df["query_id"].nunique())

    # --- Robustness: every PASSED MR condition (D18) + monotonicity vs the source ranking ---
    rob_rows = []
    mono_rows = []
    excluded_rows = []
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
            # never mixed into invariance robustness metrics. Not subject to the D18
            # no-op check (it is not a permutation MR).
            extra = r.extra if isinstance(r.extra, dict) else {}
            target_job_id = extra.get("target_job_id")
            if target_job_id is None or set(r.ranked_job_ids) != set(source_ranking):
                continue
            assert_ranking_size(r.ranked_job_ids, pool_size, context=f"monotonicity ranking for {query_id}")
            orig_rank = source_ranking.index(target_job_id) + 1
            new_rank = r.ranked_job_ids.index(target_job_id) + 1
            mono_rows.append({
                "query_id": query_id, "model": args.model, "mr_name": "MR_MONOTONICITY", "variant": r.variant,
                "target_job_id": target_job_id, "added_skill": extra.get("added_skill"),
                "original_rank": orig_rank, "new_rank": new_rank,
                "monotonicity_violation": new_rank > orig_rank,
                **subgroup,
            })
            continue

        key = (query_id, r.condition, r.variant)
        if key not in valid_keys:
            excluded_rows.append({"query_id": query_id, "mr_name": r.condition, "variant": r.variant,
                                   "reason": "not PASSED in re-audit (D18)"})
            continue

        assert_ranking_size(r.ranked_job_ids, pool_size, context=f"{r.condition}/{r.variant} ranking for {query_id}")
        assert_matching_job_sets(source_ranking, r.ranked_job_ids,
                                  context=f"source vs {r.condition}/{r.variant} for {query_id}")

        summary = robustness_summary(
            source_ranking, r.ranked_job_ids, target,
            rbo_p=robustness_cfg["rbo_p"], jaccard_ks=robustness_cfg["jaccard_ks"],
            dropout_ks=robustness_cfg["target_dropout_ks"],
        )
        rob_rows.append({"query_id": query_id, "model": args.model, "mr_name": r.condition, "variant": r.variant,
                          **summary, **subgroup})

    robustness_raw_df = pd.DataFrame(rob_rows)
    try:
        assert_single_model_table(robustness_raw_df, context="robustness (raw, per-variant) table")
    except ConsistencyError as exc:
        logger.error(str(exc))
        sys.exit(1)
    rob_raw_path = tables_dir / f"{args.which}_{args.model}_robustness_raw.csv"
    robustness_raw_df.to_csv(rob_raw_path, index=False)
    logger.info("Robustness RAW (per-variant) table written to %s (%d rows -- one per valid MR variant "
                "comparison; NOT the inferential-statistics unit, see D21).", rob_raw_path, len(robustness_raw_df))

    if excluded_rows:
        excl_path = audit_dir / f"excluded_from_analysis_{args.which}_{args.model}.csv"
        pd.DataFrame(excluded_rows).to_csv(excl_path, index=False)
        logger.info("%d cached ranking(s) excluded from analysis (no-op/not-applicable MR, D18) -> %s",
                    len(excluded_rows), excl_path)

    # --- D21: query-level aggregation is the actual analysis input ---
    value_cols = [c for c in robustness_raw_df.columns
                  if c not in ("query_id", "model", "mr_name", "variant", "cold_start_group",
                               "profile_completeness", "stage_depth")]
    if len(robustness_raw_df):
        query_level_df = aggregate_to_query_level(robustness_raw_df, value_cols, query_col="query_id",
                                                    extra_group_cols=["mr_name", "model"])
        # Re-attach subgroup columns (one value per query; take the first since they
        # are constant within a query).
        subgroup_lookup = robustness_raw_df.drop_duplicates("query_id").set_index("query_id")[
            ["cold_start_group", "profile_completeness", "stage_depth"]]
        query_level_df = query_level_df.join(subgroup_lookup, on="query_id")
    else:
        query_level_df = pd.DataFrame()
    ql_path = tables_dir / f"{args.which}_{args.model}_robustness_query_level.csv"
    query_level_df.to_csv(ql_path, index=False)
    logger.info("Robustness QUERY-LEVEL table written to %s (%d rows = n_queries x n_MRs; THIS is the "
                "inferential-statistics input, D21).", ql_path, len(query_level_df))

    for mr_name in sorted(robustness_raw_df["mr_name"].unique()) if len(robustness_raw_df) else []:
        summary = cluster_summary(robustness_raw_df[robustness_raw_df["mr_name"] == mr_name], query_col="query_id")
        logger.info("  %-28s n_queries=%d  variants_per_query=%s  n_raw_rows=%d",
                    mr_name, summary["n_queries"], summary["variants_per_query_distinct_values"], summary["n_raw_rows"])

    mono_df = pd.DataFrame(mono_rows)
    mono_path = tables_dir / f"{args.which}_{args.model}_monotonicity.csv"
    mono_df.to_csv(mono_path, index=False)
    logger.info("Monotonicity table written to %s (%d rows, separate family, D11).", mono_path, len(mono_df))

    # --- Repeat-control stability: pairwise RBO among replicates of the same query ---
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
    repeat_raw_df = pd.DataFrame(repeat_stability_rows)
    repeat_raw_path = tables_dir / f"{args.which}_{args.model}_repeat_control_stability_raw.csv"
    repeat_raw_df.to_csv(repeat_raw_path, index=False)
    logger.info("Repeat-control stability RAW (per-pair) table written to %s (%d rows).",
                repeat_raw_path, len(repeat_raw_df))

    if len(repeat_raw_df):
        repeat_value_cols = [c for c in repeat_raw_df.columns if c not in ("query_id", "model", "replicate_pair")]
        repeat_query_level_df = aggregate_to_query_level(repeat_raw_df, repeat_value_cols, query_col="query_id",
                                                           extra_group_cols=["model"])
    else:
        repeat_query_level_df = pd.DataFrame()
    repeat_ql_path = tables_dir / f"{args.which}_{args.model}_repeat_control_query_level.csv"
    repeat_query_level_df.to_csv(repeat_ql_path, index=False)
    logger.info("Repeat-control stability QUERY-LEVEL table written to %s (%d rows = n_queries; "
                "THIS is the inferential-statistics input, D21).", repeat_ql_path, len(repeat_query_level_df))

    # --- Failures table ---
    failures_path = tables_dir / f"{args.which}_{args.model}_failures.csv"
    cols = [c for c in ["request_id", "query_id", "condition", "variant", "replicate", "status"] if c in failures.columns]
    failures[cols].to_csv(failures_path, index=False)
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
    logger.info("Cost table written to %s (%d rows, total actual cost $%.4f).",
                cost_path, len(cost_df), cost_df["actual_cost_usd"].fillna(0).sum() if len(cost_df) else 0.0)

    # --- Evaluation-run manifest (provenance, D23) ---
    source_response_run_ids = sorted({
        m.get("run_id") for m in (
            json.load(f.open(encoding="utf-8")) for f in manifests_dir.glob("run_*__*.json")
        )
        if m.get("model_key") == args.model and m.get("which") == args.which
    })

    run_id = new_run_id("evaluate")
    mw = ManifestWriter(run_id, "evaluate", root / paths_cfg["manifests_dir"], root, root / paths_cfg["vendor_jth_dir"])
    mw.mark_start()
    mw.update({
        "which": args.which, "model_key": args.model, "strategy": strategy,
        "n_cached_rankings_loaded": len(rankings), "n_new_api_calls": 0,
        "n_queries_effectiveness": int(effectiveness_df["query_id"].nunique()) if len(effectiveness_df) else 0,
        "n_mr_conditions_passed": len(valid_keys), "n_mr_conditions_not_applicable": n_not_applicable,
        "n_mr_conditions_failed_excluded": n_failed,
        "source_response_run_ids": source_response_run_ids,
    })
    mw.mark_end()
    manifest_path = mw.write()
    logger.info("Evaluation manifest (provenance) written to %s", manifest_path)


if __name__ == "__main__":
    main()
