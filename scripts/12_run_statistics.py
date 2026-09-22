#!/usr/bin/env python3
"""Statistical analysis of the robustness results (Phase 22, D13, D21).

For each metamorphic relation: paired bootstrap CI for mean RBO and mean MARD, and a
paired permutation test comparing MR robustness against the exact-repeat-control
baseline (excess instability), with Benjamini-Hochberg FDR correction across the
family of MRs tested. D21 correction (2026-09-23): every statistic here is computed
on the QUERY-LEVEL tables written by scripts/11_evaluate.py (one row per query, or per
query x MR), never on the raw per-variant/per-replicate rows -- MR_JOB_ORDER's 3
permutations per query and the repeat-control's 3 replicate pairs per query are
repeated measurements of the same query, not independent statistical units.

Usage:
    python scripts/12_run_statistics.py --which pilot --model gpt56_luna
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.statistics.bootstrap import bootstrap_mean_ci  # noqa: E402
from jth_mr.statistics.hypothesis_tests import format_p_value, paired_permutation_test  # noqa: E402
from jth_mr.statistics.multiple_testing import benjamini_hochberg  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.consistency import ConsistencyError, assert_n_not_exceeding_unique_queries  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.12_run_statistics")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["pilot", "final"], required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    stats_cfg = exp_cfg["statistics"]

    tables_dir = root / paths_cfg["tables_dir"]
    stats_dir = root / paths_cfg["statistics_dir"]
    stats_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{args.which}_{args.model}"
    ql_path = tables_dir / f"{prefix}_robustness_query_level.csv"
    repeat_ql_path = tables_dir / f"{prefix}_repeat_control_query_level.csv"
    if not ql_path.exists() or not repeat_ql_path.exists():
        logger.error("Query-level tables not found (%s, %s). Run scripts/11_evaluate.py --which %s --model %s first.",
                      ql_path, repeat_ql_path, args.which, args.model)
        sys.exit(1)

    robustness_ql = pd.read_csv(ql_path)
    repeat_ql = pd.read_csv(repeat_ql_path)

    if robustness_ql.empty:
        logger.error("No robustness data found in %s.", ql_path)
        sys.exit(1)

    # D21 sanity check: the query-level table must have at most one row per
    # (query_id, mr_name) -- i.e. it really is already clustered.
    dup = robustness_ql.duplicated(subset=["query_id", "mr_name"]).sum()
    if dup:
        logger.error("%d duplicate (query_id, mr_name) rows in the query-level table -- "
                      "aggregation in scripts/11_evaluate.py is broken.", dup)
        sys.exit(1)

    repeat_control_rbo_mean = repeat_ql["rbo"].mean() if len(repeat_ql) else float("nan")
    logger.info("Repeat-control baseline mean RBO: %.4f (n_queries=%d, query-level -- D21).",
                repeat_control_rbo_mean, len(repeat_ql))

    mr_names = sorted(robustness_ql["mr_name"].unique())

    ci_results = []
    p_values = []
    for mr_name in mr_names:
        mr_data = robustness_ql[robustness_ql["mr_name"] == mr_name]
        n_queries = mr_data["query_id"].nunique()

        # D21: assert we are indeed operating at the query level (n <= n_unique_queries
        # trivially, since this table has exactly one row per query already).
        try:
            assert_n_not_exceeding_unique_queries(len(mr_data), mr_data["query_id"], context=f"{mr_name} query-level table")
        except ConsistencyError as exc:
            logger.error(str(exc))
            sys.exit(1)

        rbo_ci = bootstrap_mean_ci(mr_data["rbo"].tolist(), n_resamples=stats_cfg["bootstrap_samples"],
                                    ci=stats_cfg["bootstrap_ci"], seed=exp_cfg["random_seed"])
        mard_ci = bootstrap_mean_ci(mr_data["mard"].tolist(), n_resamples=stats_cfg["bootstrap_samples"],
                                     ci=stats_cfg["bootstrap_ci"], seed=exp_cfg["random_seed"])

        # Paired test vs. the repeat-control baseline RBO, paired by query_id (D21):
        # both sides are already one value per query, so this pairs cleanly whenever
        # a query has both an MR observation and a repeat-control observation.
        common_queries = sorted(set(mr_data["query_id"]) & set(repeat_ql["query_id"]))
        if common_queries:
            mr_vals = mr_data.set_index("query_id").loc[common_queries, "rbo"]
            rc_vals = repeat_ql.set_index("query_id").loc[common_queries, "rbo"]
            test = paired_permutation_test(mr_vals.tolist(), rc_vals.tolist(),
                                            n_permutations=stats_cfg["bootstrap_samples"], seed=exp_cfg["random_seed"])
        else:
            test = {"observed_diff": float("nan"), "p_value": float("nan"), "n": 0,
                    "n_permutations": stats_cfg["bootstrap_samples"], "min_achievable_p_value": float("nan")}

        # n_raw_variants comes from the RAW table (pre-aggregation); recover it here
        # from the per-row n_raw_variants column already carried through aggregation.
        n_raw_variants_total = int(mr_data["n_raw_variants"].sum()) if "n_raw_variants" in mr_data.columns else n_queries

        ci_results.append({
            "mr_name": mr_name,
            "n_queries": int(n_queries),
            "n_raw_variant_rows": n_raw_variants_total,
            "variants_per_query": round(n_raw_variants_total / n_queries, 2) if n_queries else None,
            "rbo_mean": rbo_ci["estimate"], "rbo_median": float(mr_data["rbo"].median()),
            "rbo_std": float(mr_data["rbo"].std(ddof=1)) if n_queries > 1 else 0.0,
            "rbo_ci_lower": rbo_ci["ci_lower"], "rbo_ci_upper": rbo_ci["ci_upper"],
            "mard_mean": mard_ci["estimate"], "mard_median": float(mr_data["mard"].median()),
            "mard_std": float(mr_data["mard"].std(ddof=1)) if n_queries > 1 else 0.0,
            "mard_ci_lower": mard_ci["ci_lower"], "mard_ci_upper": mard_ci["ci_upper"],
            "excess_rbo_loss_vs_repeat_control": repeat_control_rbo_mean - rbo_ci["estimate"],
            "paired_test_n_queries": test["n"], "paired_test_observed_diff": test["observed_diff"],
            "raw_p_value": test["p_value"],
            "raw_p_value_display": format_p_value(test["p_value"], test.get("n_permutations")) if test["p_value"] == test["p_value"] else "NaN",
        })
        p_values.append(test["p_value"])

    # FDR correction across the family of MR-vs-repeat-control comparisons. Only
    # valid (non-NaN, strictly positive per D20) raw p-values are corrected.
    valid_idx = [i for i, p in enumerate(p_values) if p == p]
    valid_p = [p_values[i] for i in valid_idx]
    if any(p <= 0 for p in valid_p):
        logger.error("A raw p-value <= 0 was produced -- D20 requires all permutation-test p-values to be "
                      "strictly positive. This indicates a bug in paired_permutation_test().")
        sys.exit(1)
    fdr = benjamini_hochberg(valid_p, alpha=stats_cfg["fdr_alpha"])
    for j, i in enumerate(valid_idx):
        ci_results[i]["adjusted_p_value"] = fdr["adjusted_p_values"][j]
        ci_results[i]["fdr_rejected"] = fdr["rejected"][j]

    results_df = pd.DataFrame(ci_results)
    out_path = stats_dir / f"{args.which}_{args.model}_mr_statistics.csv"
    results_df.to_csv(out_path, index=False)
    logger.info("Statistics table written to %s", out_path)

    display_cols = ["mr_name", "n_queries", "n_raw_variant_rows", "variants_per_query",
                     "rbo_mean", "rbo_ci_lower", "rbo_ci_upper", "excess_rbo_loss_vs_repeat_control",
                     "raw_p_value_display", "adjusted_p_value", "fdr_rejected"]
    logger.info("\n%s", results_df[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
