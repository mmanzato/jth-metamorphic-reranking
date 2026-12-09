#!/usr/bin/env python3
"""Formal GPT-5.6 Luna vs. Qwen3-14B cross-model robustness comparison (final
500-query experiment only).

Reuses every existing metric/statistical procedure unmodified
(`paired_bootstrap_diff_ci`, `paired_permutation_test`, `benjamini_hochberg`, the
query-level tables already written by scripts/11/12/19) -- this script only combines
two already-computed, already-frozen per-model result sets. It makes no API calls and
regenerates no upstream artifact.

The primary cross-model quantity, per MR, is the model-specific EXCESS RBO loss,
computed per query:

    Delta_m,MR(query) = RBO_repeat,m(query) - RBO_MR,m(query)

so that each model is judged against its own intrinsic exact-repeat noise before any
cross-model comparison is made (never GPT's repeat baseline for Qwen or vice versa).
Because `RBO_repeat,m(query)` is only defined for the pre-specified n=100 primary
exact-repeat subset (D25/the current task's requirement #7), Delta is only defined,
per MR, for queries in the intersection of (a) that 100-query subset and (b) queries
where the MR was applicable (PASSED the D18 audit) for that query. This intersection
is recomputed per MR and is typically smaller than 100 -- reported as `n_queries` in
the output, never silently padded.

The cross-model test is a PAIRED comparison (same queries evaluated by both models):

    H0: mean_query( Delta_Qwen,MR(query) - Delta_GPT,MR(query) ) == 0

using the project's existing paired bootstrap CI and paired sign-flip permutation
test, applied to this delta-of-deltas quantity exactly as they are already applied to
raw metric differences elsewhere (D13/D20) -- no new statistical method. Benjamini-
Hochberg FDR (alpha=0.05) is applied across the 7 MR-level tests, per the task's
explicit instruction.

Usage:
    python scripts/20_cross_model_comparison.py --which final \\
        --model-a gpt56_luna --model-b qwen3_14b_mlx_4bit_constrained_v3
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from jth_mr.statistics.bootstrap import bootstrap_mean_ci, paired_bootstrap_diff_ci  # noqa: E402
from jth_mr.statistics.hypothesis_tests import format_p_value, paired_permutation_test  # noqa: E402
from jth_mr.statistics.multiple_testing import benjamini_hochberg  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.repeat_control import load_primary_repeat_control_ids  # noqa: E402

logger = get_logger("scripts.20_cross_model_comparison")


def _unused_official_repeat_control_ids(all_query_ids: list[str], n_repeat: int, seed: int) -> set[str]:
    """D47: superseded by `jth_mr.utils.repeat_control.load_primary_repeat_control_ids`
    (see FINAL_CROSS_MODEL_INTEGRITY_AUDIT.md / FINAL_70TEST_CORRECTION_REPORT.md).
    This function derived the population from a model's own effectiveness-table
    query IDs rather than the frozen model-independent population -- correct
    whenever that table happens to have all 500 rows, silently wrong otherwise
    (as found for Gemini 3.8 Flash). Kept only as a documented historical
    reference; no longer called anywhere in this file.
    """
    n_repeat = min(n_repeat, len(all_query_ids))
    rng = random.Random(seed)
    return set(rng.sample(sorted(all_query_ids), n_repeat))


def per_query_delta(repeat_ql: pd.DataFrame, robustness_ql: pd.DataFrame, mr: str,
                     repeat_ids: set[str]) -> pd.Series:
    repeat_subset = repeat_ql[repeat_ql["query_id"].isin(repeat_ids)].set_index("query_id")["rbo"]
    mr_subset = robustness_ql[robustness_ql["mr_name"] == mr].set_index("query_id")["rbo"]
    common = sorted(set(repeat_subset.index) & set(mr_subset.index))
    return pd.Series({q: repeat_subset[q] - mr_subset[q] for q in common})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["pilot", "final"], required=True)
    parser.add_argument("--model-a", required=True, help="e.g. gpt56_luna")
    parser.add_argument("--model-b", required=True, help="e.g. qwen3_14b_mlx_4bit_constrained_v3")
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    stats_cfg = exp_cfg["statistics"]
    seed = exp_cfg["random_seed"]
    n_repeat = exp_cfg["repeat_control"]["final_queries"]

    tables_dir = root / paths_cfg["tables_dir"]
    out_dir = tables_dir

    def load(model: str, suffix: str) -> pd.DataFrame:
        return pd.read_csv(tables_dir / f"{args.which}_{model}_{suffix}.csv")

    eff_a, eff_b = load(args.model_a, "effectiveness"), load(args.model_b, "effectiveness")
    repeat_a, repeat_b = load(args.model_a, "repeat_control_query_level"), load(args.model_b, "repeat_control_query_level")
    rob_a, rob_b = load(args.model_a, "robustness_query_level"), load(args.model_b, "robustness_query_level")
    mono_a, mono_b = load(args.model_a, "monotonicity"), load(args.model_b, "monotonicity")

    repeat_ids = load_primary_repeat_control_ids(root=root, which=args.which, n=n_repeat, seed=seed)
    logger.info("Primary exact-repeat subset (D47 canonical helper): n=%d (frozen design, seed=%d) -- "
                "used for BOTH models' baselines.", len(repeat_ids), seed)

    mr_names = sorted(set(rob_a["mr_name"].unique()) & set(rob_b["mr_name"].unique()))
    logger.info("MR family (present for both models): %s", mr_names)

    # ================================================================
    # Table X3 -- per-model excess RBO loss by MR (for reference/side-by-side)
    # ================================================================
    x3_rows = []
    repeat_rbo_a = bootstrap_mean_ci(repeat_a[repeat_a.query_id.isin(repeat_ids)]["rbo"].tolist(),
                                      n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
    repeat_rbo_b = bootstrap_mean_ci(repeat_b[repeat_b.query_id.isin(repeat_ids)]["rbo"].tolist(),
                                      n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
    for mr in mr_names:
        mr_rbo_a = rob_a[rob_a.mr_name == mr]["rbo"]
        mr_rbo_b = rob_b[rob_b.mr_name == mr]["rbo"]
        x3_rows.append({
            "mr_name": mr,
            f"{args.model_a}_exact_repeat_rbo": repeat_rbo_a["estimate"],
            f"{args.model_b}_exact_repeat_rbo": repeat_rbo_b["estimate"],
            f"{args.model_a}_mr_rbo": float(mr_rbo_a.mean()),
            f"{args.model_b}_mr_rbo": float(mr_rbo_b.mean()),
            f"{args.model_a}_excess_rbo_loss": repeat_rbo_a["estimate"] - float(mr_rbo_a.mean()),
            f"{args.model_b}_excess_rbo_loss": repeat_rbo_b["estimate"] - float(mr_rbo_b.mean()),
        })
    x3_df = pd.DataFrame(x3_rows)
    x3_path = out_dir / f"{args.which}_x3_gpt_vs_qwen_excess_rbo_loss.csv"
    x3_df.to_csv(x3_path, index=False)
    logger.info("Table X3 (per-model excess RBO loss by MR) written to %s", x3_path)
    logger.info("\n%s", x3_df.to_string(index=False))

    # ================================================================
    # Table X4 -- paired cross-model excess-loss difference (the primary quantity)
    # ================================================================
    x4_rows = []
    raw_p = []
    for mr in mr_names:
        delta_a = per_query_delta(repeat_a, rob_a, mr, repeat_ids)
        delta_b = per_query_delta(repeat_b, rob_b, mr, repeat_ids)
        common_q = sorted(set(delta_a.index) & set(delta_b.index))
        a_vals = delta_a.loc[common_q].tolist()  # GPT (model-a) deltas
        b_vals = delta_b.loc[common_q].tolist()  # Qwen (model-b) deltas

        diff_ci = paired_bootstrap_diff_ci(b_vals, a_vals, n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
        test = paired_permutation_test(b_vals, a_vals, n_permutations=stats_cfg["bootstrap_samples"], seed=seed)
        row = {
            "mr_name": mr, "n_queries": len(common_q),
            f"{args.model_a}_mean_delta": float(np.mean(a_vals)) if a_vals else float("nan"),
            f"{args.model_b}_mean_delta": float(np.mean(b_vals)) if b_vals else float("nan"),
            "diff_mean_b_minus_a": diff_ci["estimate"], "diff_ci_lower": diff_ci["ci_lower"],
            "diff_ci_upper": diff_ci["ci_upper"], "raw_p_value": test["p_value"],
            "raw_p_value_display": format_p_value(test["p_value"], test.get("n_permutations")),
        }
        x4_rows.append(row)
        raw_p.append(test["p_value"])

    fdr = benjamini_hochberg(raw_p, alpha=stats_cfg["fdr_alpha"])
    for i, row in enumerate(x4_rows):
        row["adjusted_p_value"] = fdr["adjusted_p_values"][i]
        row["fdr_rejected"] = fdr["rejected"][i]
    x4_df = pd.DataFrame(x4_rows)
    x4_path = out_dir / f"{args.which}_x4_paired_cross_model_excess_loss_diff.csv"
    x4_df.to_csv(x4_path, index=False)
    logger.info("Table X4 (paired cross-model excess-loss difference, model-b minus model-a) written to %s", x4_path)
    logger.info("\n%s", x4_df[["mr_name", "n_queries", "diff_mean_b_minus_a", "diff_ci_lower", "diff_ci_upper",
                                "raw_p_value_display", "adjusted_p_value", "fdr_rejected"]].to_string(index=False))

    # ================================================================
    # Secondary/descriptive -- MR-ordering consistency (Spearman/Kendall over the 7
    # MR excess-loss values; descriptive only, n=7)
    # ================================================================
    a_losses = [row[f"{args.model_a}_excess_rbo_loss"] for row in x3_rows]
    b_losses = [row[f"{args.model_b}_excess_rbo_loss"] for row in x3_rows]
    spearman = scipy_stats.spearmanr(a_losses, b_losses)
    kendall = scipy_stats.kendalltau(a_losses, b_losses)
    ordering_df = pd.DataFrame([{
        "n_mrs": len(mr_names),
        "spearman_rho": float(spearman.correlation), "spearman_p_value": float(spearman.pvalue),
        "kendall_tau": float(kendall.correlation), "kendall_p_value": float(kendall.pvalue),
        "note": "descriptive only, n=7 -- not FDR-corrected, not a primary inferential claim",
    }])
    ordering_path = out_dir / f"{args.which}_mr_ordering_consistency_gpt_vs_qwen.csv"
    ordering_df.to_csv(ordering_path, index=False)
    logger.info("MR-ordering consistency (descriptive, n=7): Spearman rho=%.3f (p=%.4f), Kendall tau=%.3f (p=%.4f)",
                spearman.correlation, spearman.pvalue, kendall.correlation, kendall.pvalue)

    # ================================================================
    # Table X1 -- effectiveness side-by-side
    # ================================================================
    def eff_means(eff: pd.DataFrame, source_type: str) -> dict:
        d = eff[eff.source_type == source_type]
        return {m: float(d[m].mean()) for m in ["hit_rate_at_1", "hit_rate_at_5", "hit_rate_at_10", "mrr", "ndcg_at_10"]}

    x1_rows = [
        {"model": args.model_a, "source_type": "retriever", **eff_means(eff_a, "retriever")},
        {"model": args.model_a, "source_type": "llm_source", **eff_means(eff_a, "llm_source")},
        {"model": args.model_b, "source_type": "retriever", **eff_means(eff_b, "retriever")},
        {"model": args.model_b, "source_type": "llm_source", **eff_means(eff_b, "llm_source")},
    ]
    x1_df = pd.DataFrame(x1_rows)
    x1_path = out_dir / f"{args.which}_x1_gpt_vs_qwen_effectiveness.csv"
    x1_df.to_csv(x1_path, index=False)
    logger.info("Table X1 (effectiveness side-by-side) written to %s", x1_path)

    # ================================================================
    # Table X2 -- raw robustness (RBO by MR) side-by-side
    # ================================================================
    x2_rows = []
    for mr in mr_names:
        x2_rows.append({
            "mr_name": mr,
            f"{args.model_a}_rbo_mean": float(rob_a[rob_a.mr_name == mr]["rbo"].mean()),
            f"{args.model_a}_n_queries": int(rob_a[rob_a.mr_name == mr]["query_id"].nunique()),
            f"{args.model_b}_rbo_mean": float(rob_b[rob_b.mr_name == mr]["rbo"].mean()),
            f"{args.model_b}_n_queries": int(rob_b[rob_b.mr_name == mr]["query_id"].nunique()),
        })
    x2_df = pd.DataFrame(x2_rows)
    x2_path = out_dir / f"{args.which}_x2_gpt_vs_qwen_raw_robustness.csv"
    x2_df.to_csv(x2_path, index=False)
    logger.info("Table X2 (raw robustness by MR side-by-side) written to %s", x2_path)

    # ================================================================
    # Effectiveness-vs-robustness summary (model-level, not collapsed to one score)
    # ================================================================
    mono_rate_a = float(mono_a["monotonicity_violation"].mean())
    mono_rate_b = float(mono_b["monotonicity_violation"].mean())
    job_order_loss_a = next(r[f"{args.model_a}_excess_rbo_loss"] for r in x3_rows if r["mr_name"] == "MR_JOB_ORDER")
    job_order_loss_b = next(r[f"{args.model_b}_excess_rbo_loss"] for r in x3_rows if r["mr_name"] == "MR_JOB_ORDER")
    mean_excess_a = float(np.mean([r[f"{args.model_a}_excess_rbo_loss"] for r in x3_rows]))
    mean_excess_b = float(np.mean([r[f"{args.model_b}_excess_rbo_loss"] for r in x3_rows]))
    summary_df = pd.DataFrame([
        {"model": args.model_a, "source_ndcg_at_10": eff_means(eff_a, "llm_source")["ndcg_at_10"],
         "source_hit_rate_at_10": eff_means(eff_a, "llm_source")["hit_rate_at_10"],
         "exact_repeat_rbo": repeat_rbo_a["estimate"], "mean_excess_rbo_loss": mean_excess_a,
         "mr_job_order_excess_loss": job_order_loss_a, "monotonicity_violation_rate": mono_rate_a},
        {"model": args.model_b, "source_ndcg_at_10": eff_means(eff_b, "llm_source")["ndcg_at_10"],
         "source_hit_rate_at_10": eff_means(eff_b, "llm_source")["hit_rate_at_10"],
         "exact_repeat_rbo": repeat_rbo_b["estimate"], "mean_excess_rbo_loss": mean_excess_b,
         "mr_job_order_excess_loss": job_order_loss_b, "monotonicity_violation_rate": mono_rate_b},
    ])
    summary_path = out_dir / f"{args.which}_effectiveness_vs_robustness_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Effectiveness-vs-robustness summary written to %s", summary_path)
    logger.info("\n%s", summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
