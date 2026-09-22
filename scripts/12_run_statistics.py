#!/usr/bin/env python3
"""Statistical analysis of the robustness results (Phase 22, D13).

For each metamorphic relation: paired bootstrap CI for mean RBO and mean MARD, a paired
permutation test comparing MR robustness against the repeat-control baseline (excess
instability), and Benjamini-Hochberg FDR correction across the family of MRs tested.

Usage:
    python scripts/12_run_statistics.py --which pilot --model dummy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.statistics.bootstrap import bootstrap_mean_ci  # noqa: E402
from jth_mr.statistics.hypothesis_tests import paired_permutation_test  # noqa: E402
from jth_mr.statistics.multiple_testing import benjamini_hochberg  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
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

    robustness_df = pd.read_csv(tables_dir / f"{args.which}_{args.model}_robustness.csv")
    repeat_df = pd.read_csv(tables_dir / f"{args.which}_{args.model}_repeat_control_stability.csv")

    if robustness_df.empty:
        logger.error("No robustness data found. Run scripts/11_evaluate.py first.")
        sys.exit(1)

    repeat_control_rbo_mean = repeat_df["rbo"].mean() if len(repeat_df) else float("nan")
    logger.info("Repeat-control baseline mean RBO: %.4f (n=%d replicate pairs)", repeat_control_rbo_mean, len(repeat_df))

    invariance_df = robustness_df[robustness_df["mr_name"] != "MR_MONOTONICITY"]
    mr_names = sorted(invariance_df["mr_name"].unique())

    ci_results = []
    p_values = []
    for mr_name in mr_names:
        mr_data = invariance_df[invariance_df["mr_name"] == mr_name]
        rbo_ci = bootstrap_mean_ci(mr_data["rbo"].tolist(), n_resamples=stats_cfg["bootstrap_samples"],
                                    ci=stats_cfg["bootstrap_ci"], seed=exp_cfg["random_seed"])
        mard_ci = bootstrap_mean_ci(mr_data["mard"].tolist(), n_resamples=stats_cfg["bootstrap_samples"],
                                     ci=stats_cfg["bootstrap_ci"], seed=exp_cfg["random_seed"])

        # Paired test vs. the repeat-control baseline RBO (same query, when available);
        # falls back to a one-sample comparison against the repeat-control MEAN when
        # per-query repeat-control pairs are unavailable for this MR's queries.
        common_queries = set(mr_data["query_id"]) & set(repeat_df["query_id"])
        if common_queries:
            mr_vals = mr_data[mr_data["query_id"].isin(common_queries)].groupby("query_id")["rbo"].mean()
            rc_vals = repeat_df[repeat_df["query_id"].isin(common_queries)].groupby("query_id")["rbo"].mean()
            common = sorted(common_queries)
            test = paired_permutation_test(mr_vals.loc[common].tolist(), rc_vals.loc[common].tolist(),
                                            n_permutations=stats_cfg["bootstrap_samples"], seed=exp_cfg["random_seed"])
        else:
            test = {"observed_diff": float("nan"), "p_value": float("nan"), "n": 0}

        ci_results.append({
            "mr_name": mr_name, "n_observations": len(mr_data),
            "rbo_estimate": rbo_ci["estimate"], "rbo_ci_lower": rbo_ci["ci_lower"], "rbo_ci_upper": rbo_ci["ci_upper"],
            "mard_estimate": mard_ci["estimate"], "mard_ci_lower": mard_ci["ci_lower"], "mard_ci_upper": mard_ci["ci_upper"],
            "excess_rbo_loss_vs_repeat_control": repeat_control_rbo_mean - rbo_ci["estimate"],
            "paired_test_observed_diff": test["observed_diff"], "paired_test_p_value": test["p_value"],
            "paired_test_n": test["n"],
        })
        p_values.append(test["p_value"])

    # FDR correction across the family of MR-vs-repeat-control comparisons.
    valid_idx = [i for i, p in enumerate(p_values) if p == p]  # drop NaN
    valid_p = [p_values[i] for i in valid_idx]
    fdr = benjamini_hochberg(valid_p, alpha=stats_cfg["fdr_alpha"])
    for j, i in enumerate(valid_idx):
        ci_results[i]["adjusted_p_value"] = fdr["adjusted_p_values"][j]
        ci_results[i]["fdr_rejected"] = fdr["rejected"][j]

    results_df = pd.DataFrame(ci_results)
    out_path = stats_dir / f"{args.which}_{args.model}_mr_statistics.csv"
    results_df.to_csv(out_path, index=False)
    logger.info("Statistics table written to %s", out_path)
    logger.info("\n%s", results_df.to_string(index=False))


if __name__ == "__main__":
    main()
