#!/usr/bin/env python3
"""Final-experiment deep analysis (post-metamorphic-stage): RQ1 formal effectiveness
comparison, RQ5 frozen-subgroup robustness (D24), monotonicity statistics (D11,
analyzed strictly separately from invariance RBO), and publication tables/figures 5-9.

Does not change any frozen metric implementation, MR definition, or statistical
procedure (D1-D24) -- it only orchestrates the already-validated functions
(effectiveness_summary, robustness_summary, bootstrap_mean_ci,
paired_permutation_test, benjamini_hochberg, aggregate_to_query_level) over views not
previously scripted for a --which=final run. Reads only already-cached rankings and
already-written query-level tables; makes no API calls.

Usage:
    python scripts/18_final_deep_analysis.py --which final --model gpt56_luna
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from jth_mr.statistics.bootstrap import bootstrap_mean_ci, paired_bootstrap_diff_ci  # noqa: E402
from jth_mr.statistics.hypothesis_tests import format_p_value, paired_permutation_test  # noqa: E402
from jth_mr.statistics.multiple_testing import benjamini_hochberg  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.18_final_deep_analysis")


# --- D24: frozen RQ5 primary subgroup definitions -----------------------------------
def history_group(cold_start_group: str) -> str:
    return "cold" if cold_start_group == "cold" else "non_cold"


def completeness_group(profile_completeness: float) -> str:
    return "complete" if profile_completeness == 1.0 else "incomplete"


def stage_group(stage_depth: int) -> str:
    return "shallow" if stage_depth <= 2 else "advanced"


def add_rq5_groups(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["history_group"] = out["cold_start_group"].apply(history_group)
    out["completeness_group"] = out["profile_completeness"].apply(completeness_group)
    out["stage_group"] = out["stage_depth"].apply(stage_group)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["pilot", "final"], required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    stats_cfg = exp_cfg["statistics"]
    seed = exp_cfg["random_seed"]

    tables_dir = root / paths_cfg["tables_dir"]
    stats_dir = root / paths_cfg["statistics_dir"]
    figures_dir = root / paths_cfg["figures_dir"]
    prefix = f"{args.which}_{args.model}"

    # ================================================================
    # RQ1 -- formal paired effectiveness comparison (LLM - Retriever)
    # ================================================================
    eff = pd.read_csv(tables_dir / f"{prefix}_effectiveness.csv")
    metrics = ["hit_rate_at_1", "hit_rate_at_5", "hit_rate_at_10", "mrr", "ndcg_at_10"]

    retr = eff[eff.source_type == "retriever"].set_index("query_id")
    llm = eff[eff.source_type == "llm_source"].set_index("query_id")
    common = sorted(set(retr.index) & set(llm.index))
    logger.info("RQ1: %d paired queries (retriever vs. LLM source).", len(common))

    rq1_rows = []
    raw_p_rq1 = []
    for m in metrics:
        a = llm.loc[common, m].tolist()
        b = retr.loc[common, m].tolist()
        diff_ci = paired_bootstrap_diff_ci(a, b, n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
        test = paired_permutation_test(a, b, n_permutations=stats_cfg["bootstrap_samples"], seed=seed)
        rq1_rows.append({
            "metric": m, "n_queries": len(common),
            "llm_mean": float(np.mean(a)), "retriever_mean": float(np.mean(b)),
            "diff_mean": diff_ci["estimate"], "diff_ci_lower": diff_ci["ci_lower"], "diff_ci_upper": diff_ci["ci_upper"],
            "raw_p_value": test["p_value"],
            "raw_p_value_display": format_p_value(test["p_value"], test.get("n_permutations")),
        })
        raw_p_rq1.append(test["p_value"])

    fdr_rq1 = benjamini_hochberg(raw_p_rq1, alpha=stats_cfg["fdr_alpha"])
    for i, row in enumerate(rq1_rows):
        row["adjusted_p_value"] = fdr_rq1["adjusted_p_values"][i]
        row["fdr_rejected"] = fdr_rq1["rejected"][i]

    rq1_df = pd.DataFrame(rq1_rows)
    rq1_path = tables_dir / f"{prefix}_table3_rq1_paired_effectiveness.csv"
    rq1_df.to_csv(rq1_path, index=False)
    logger.info("Table 3 (RQ1 paired effectiveness) written to %s", rq1_path)
    logger.info("\n%s", rq1_df[["metric", "llm_mean", "retriever_mean", "diff_mean", "diff_ci_lower",
                                 "diff_ci_upper", "raw_p_value_display", "adjusted_p_value", "fdr_rejected"]].to_string(index=False))

    # ================================================================
    # Table 4 -- exact-repeat stability (full stats)
    # ================================================================
    repeat_ql = pd.read_csv(tables_dir / f"{prefix}_repeat_control_query_level.csv")
    repeat_stats = {}
    for m in ["rbo", "kendall_tau", "mard", "jaccard_at_5", "jaccard_at_10"]:
        if m not in repeat_ql.columns:
            continue
        ci = bootstrap_mean_ci(repeat_ql[m].tolist(), n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
        repeat_stats[m] = ci
    table4_rows = [{"metric": m, "n_queries": len(repeat_ql), "mean": ci["estimate"], "median": float(repeat_ql[m].median()),
                     "std": float(repeat_ql[m].std(ddof=1)), "ci_lower": ci["ci_lower"], "ci_upper": ci["ci_upper"]}
                    for m, ci in repeat_stats.items()]
    table4_df = pd.DataFrame(table4_rows)
    table4_path = tables_dir / f"{prefix}_table4_repeat_control_full_stats.csv"
    table4_df.to_csv(table4_path, index=False)
    logger.info("Table 4 (exact-repeat full stats) written to %s", table4_path)

    # ================================================================
    # Table 5 -- robustness by MR (full metric set: RBO, Kendall tau, Jaccard@5/10, MARD)
    # ================================================================
    robustness_ql = pd.read_csv(tables_dir / f"{prefix}_robustness_query_level.csv")
    mr_names = sorted(robustness_ql["mr_name"].unique())
    table5_rows = []
    for mr in mr_names:
        d = robustness_ql[robustness_ql["mr_name"] == mr]
        row = {"mr_name": mr, "n_queries": int(d["query_id"].nunique()),
               "n_raw_variant_rows": int(d["n_raw_variants"].sum())}
        for m in ["rbo", "kendall_tau", "mard", "jaccard_at_5", "jaccard_at_10",
                   "target_dropout_at_5", "target_dropout_at_10"]:
            ci = bootstrap_mean_ci(d[m].tolist(), n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
            row[f"{m}_mean"] = ci["estimate"]
            row[f"{m}_median"] = float(d[m].median())
            row[f"{m}_std"] = float(d[m].std(ddof=1)) if len(d) > 1 else 0.0
            row[f"{m}_ci_lower"] = ci["ci_lower"]
            row[f"{m}_ci_upper"] = ci["ci_upper"]
        table5_rows.append(row)
    table5_df = pd.DataFrame(table5_rows)
    table5_path = tables_dir / f"{prefix}_table5_robustness_by_mr_full.csv"
    table5_df.to_csv(table5_path, index=False)
    logger.info("Table 5 (robustness by MR, full metrics) written to %s", table5_path)

    # ================================================================
    # Table 6 -- MR vs exact-repeat excess instability
    #
    # 2026-09-25 correction: both the RBO- and MARD-based repeat-control baselines
    # here now come from scripts/19_repeat_control_100_primary.py's PRIMARY n=100
    # analysis -- the same pre-specified repeat-control query subset used for the
    # primary RBO comparisons, never silently mixed with the larger n=123
    # (pilot/final-overlap "bonus") set. The previous version of this table computed
    # `excess_rank_displacement` from the full n=123-available set regardless of what
    # population the adjacent RBO/excess-RBO-loss columns used -- an inconsistency,
    # not a different design choice; the n=123 sensitivity values are kept alongside,
    # clearly suffixed, never silently dropped. Requires scripts/19 to have already
    # been run for this model (fails loudly, not silently, if its output is missing).
    # ================================================================
    repeat100_path = stats_dir / f"{prefix}_mr_statistics_repeat100_vs_repeat123.csv"
    if not repeat100_path.exists():
        raise FileNotFoundError(
            f"{repeat100_path} not found -- run scripts/19_repeat_control_100_primary.py "
            f"--which {args.which} --model {args.model} before scripts/18 (Table 6 requires "
            f"its primary-n100/sensitivity-n123 MARD and RBO baselines)."
        )
    repeat100 = pd.read_csv(repeat100_path)
    primary100 = repeat100[repeat100["analysis"].str.startswith("PRIMARY")].set_index("mr_name")
    sensitivity123 = repeat100[repeat100["analysis"].str.startswith("SENSITIVITY")].set_index("mr_name")

    table6_df = pd.DataFrame({
        "mr_name": primary100.index,
        "n_queries_mr": primary100["n_queries_mr"].values,
        "rbo_mean": primary100["rbo_mean"].values,
        "repeat_control_rbo_mean_primary100": primary100["repeat_control_rbo_mean"].values,
        "excess_rbo_loss_vs_repeat_control_primary100": primary100["excess_rbo_loss_vs_repeat_control"].values,
        "excess_rbo_loss_vs_repeat_control_sensitivity123": sensitivity123.loc[
            primary100.index, "excess_rbo_loss_vs_repeat_control"].values,
        "mard_mean": primary100["mard_mean"].values,
        "mard_repeat_control_mean_primary100": primary100["repeat_control_mard_mean"].values,
        "excess_rank_displacement_primary100": primary100["excess_rank_displacement_vs_repeat_control"].values,
        "mard_repeat_control_mean_sensitivity123": sensitivity123.loc[
            primary100.index, "repeat_control_mard_mean"].values,
        "excess_rank_displacement_sensitivity123": sensitivity123.loc[
            primary100.index, "excess_rank_displacement_vs_repeat_control"].values,
        "adjusted_p_value_primary100": primary100["adjusted_p_value"].values,
        "fdr_rejected_primary100": primary100["fdr_rejected"].values,
    })
    table6_path = tables_dir / f"{prefix}_table6_mr_vs_repeat_excess_instability.csv"
    table6_df.to_csv(table6_path, index=False)
    logger.info("Table 6 (MR vs. repeat-control excess instability, primary n=100 + sensitivity n=123) "
                "written to %s", table6_path)
    logger.info("\n%s", table6_df[["mr_name", "excess_rbo_loss_vs_repeat_control_primary100",
                                     "excess_rank_displacement_primary100",
                                     "excess_rank_displacement_sensitivity123"]].to_string(index=False))

    # ================================================================
    # Table 7 -- Target Dropout@5/@10 by MR (already in Table 5; separate view for clarity)
    # ================================================================
    table7_df = table5_df[["mr_name", "n_queries", "target_dropout_at_5_mean", "target_dropout_at_5_ci_lower",
                            "target_dropout_at_5_ci_upper", "target_dropout_at_10_mean",
                            "target_dropout_at_10_ci_lower", "target_dropout_at_10_ci_upper"]]
    table7_path = tables_dir / f"{prefix}_table7_target_dropout.csv"
    table7_df.to_csv(table7_path, index=False)
    logger.info("Table 7 (Target Dropout) written to %s", table7_path)

    # ================================================================
    # RQ5 -- frozen-subgroup robustness (D24), primary: RBO + excess RBO loss
    # ================================================================
    sample = pd.read_parquet(root / paths_cfg["processed_data_dir"] / f"sample_{args.which}.parquet")
    sample = add_rq5_groups(sample)
    sample_groups = sample.set_index("query_id")[["history_group", "completeness_group", "stage_group"]]

    rq5_rob = robustness_ql.merge(sample_groups, on=None, left_on="query_id", right_index=True, how="left")
    repeat_ql_groups = repeat_ql.merge(sample_groups, left_on="query_id", right_index=True, how="left")

    table8_rows = []
    for dim, groups in [("history_group", ["cold", "non_cold"]),
                          ("completeness_group", ["complete", "incomplete"]),
                          ("stage_group", ["shallow", "advanced"])]:
        for g in groups:
            g_repeat = repeat_ql_groups[repeat_ql_groups[dim] == g]
            repeat_mean_g = float(g_repeat["rbo"].mean()) if len(g_repeat) else float("nan")
            for mr in mr_names:
                d = rq5_rob[(rq5_rob["mr_name"] == mr) & (rq5_rob[dim] == g)]
                if len(d) == 0:
                    continue
                ci = bootstrap_mean_ci(d["rbo"].tolist(), n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
                table8_rows.append({
                    "subgroup_dimension": dim, "subgroup": g, "mr_name": mr,
                    "n_queries": len(d), "rbo_mean": ci["estimate"],
                    "rbo_ci_lower": ci["ci_lower"], "rbo_ci_upper": ci["ci_upper"],
                    "repeat_control_rbo_mean_same_subgroup": repeat_mean_g,
                    "n_repeat_control_queries_same_subgroup": len(g_repeat),
                    "excess_rbo_loss": (repeat_mean_g - ci["estimate"]) if repeat_mean_g == repeat_mean_g else float("nan"),
                })
    table8_df = pd.DataFrame(table8_rows)
    table8_path = tables_dir / f"{prefix}_table8_rq5_subgroup_robustness.csv"
    table8_df.to_csv(table8_path, index=False)
    logger.info("Table 8 (RQ5 subgroup robustness, D24 frozen definitions) written to %s (%d rows)",
                table8_path, len(table8_df))
    for dim in ["history_group", "completeness_group", "stage_group"]:
        sub = table8_df[table8_df.subgroup_dimension == dim]
        logger.info("  %s: %s", dim, sub.groupby("subgroup")["n_queries"].first().to_dict())

    # ================================================================
    # Table 9 -- Monotonicity (separate family, D11 -- never combined with RBO)
    # ================================================================
    mono = pd.read_csv(tables_dir / f"{prefix}_monotonicity.csv")
    n_applicable = len(mono)
    n_violations = int(mono["monotonicity_violation"].sum())
    viol_rate = n_violations / n_applicable if n_applicable else float("nan")
    viol_ci = bootstrap_mean_ci(mono["monotonicity_violation"].astype(float).tolist(),
                                 n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
    mono["rank_change"] = mono["new_rank"] - mono["original_rank"]
    rank_change_dist = mono["rank_change"].describe().to_dict()

    table9 = {
        "n_applicable_queries": n_applicable,
        "n_violations": n_violations,
        "violation_rate": viol_rate,
        "violation_rate_ci_lower": viol_ci["ci_lower"],
        "violation_rate_ci_upper": viol_ci["ci_upper"],
        **{f"rank_change_{k}": v for k, v in rank_change_dist.items()},
    }
    table9_df = pd.DataFrame([table9])
    table9_path = tables_dir / f"{prefix}_table9_monotonicity.csv"
    table9_df.to_csv(table9_path, index=False)
    mono.to_csv(tables_dir / f"{prefix}_monotonicity_with_rank_change.csv", index=False)
    logger.info("Table 9 (Monotonicity, separate family) written to %s", table9_path)
    logger.info("  n_applicable=%d  n_violations=%d  rate=%.4f  95%% CI [%.4f, %.4f]",
                n_applicable, n_violations, viol_rate, viol_ci["ci_lower"], viol_ci["ci_upper"])

    # ================================================================
    # Figures
    # ================================================================
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Fig: RBO by MR with 95% CI (errorbar)
    t5_sorted = table5_df.sort_values("rbo_mean")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    yerr = [t5_sorted["rbo_mean"] - t5_sorted["rbo_ci_lower"], t5_sorted["rbo_ci_upper"] - t5_sorted["rbo_mean"]]
    ax.barh(t5_sorted["mr_name"], t5_sorted["rbo_mean"], xerr=yerr, capsize=3)
    ax.set_xlabel("Mean RBO (95% CI)")
    ax.set_xlim(0, 1)
    ax.set_title(f"RBO by metamorphic relation ({args.which}, n_queries per MR varies -- see table)")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{prefix}_fig_rbo_by_mr_ci.pdf")
    plt.close(fig)

    # Fig: exact-repeat vs each MR
    repeat_row = {"mr_name": "EXACT_REPEAT_CONTROL", "rbo_mean": repeat_stats["rbo"]["estimate"],
                  "rbo_ci_lower": repeat_stats["rbo"]["ci_lower"], "rbo_ci_upper": repeat_stats["rbo"]["ci_upper"]}
    combo = pd.concat([t5_sorted[["mr_name", "rbo_mean", "rbo_ci_lower", "rbo_ci_upper"]],
                        pd.DataFrame([repeat_row])], ignore_index=True).sort_values("rbo_mean")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["tab:orange" if n == "EXACT_REPEAT_CONTROL" else "tab:blue" for n in combo["mr_name"]]
    yerr = [combo["rbo_mean"] - combo["rbo_ci_lower"], combo["rbo_ci_upper"] - combo["rbo_mean"]]
    ax.barh(combo["mr_name"], combo["rbo_mean"], xerr=yerr, color=colors, capsize=3)
    ax.set_xlabel("Mean RBO (95% CI)")
    ax.set_xlim(0, 1)
    ax.set_title("Exact-repeat control vs. each metamorphic relation")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{prefix}_fig_repeat_vs_each_mr.pdf")
    plt.close(fig)

    # Fig: mean rank displacement (MARD) by MR
    t5_mard = table5_df.sort_values("mard_mean")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    yerr = [t5_mard["mard_mean"] - t5_mard["mard_ci_lower"], t5_mard["mard_ci_upper"] - t5_mard["mard_mean"]]
    ax.barh(t5_mard["mr_name"], t5_mard["mard_mean"], xerr=yerr, capsize=3, color="tab:green")
    ax.set_xlabel("Mean Absolute Rank Displacement (95% CI)")
    ax.set_title("Rank displacement by metamorphic relation")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{prefix}_fig_mard_by_mr.pdf")
    plt.close(fig)

    # Fig: Target Dropout@10 by MR
    t5_drop = table5_df.sort_values("target_dropout_at_10_mean")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(t5_drop["mr_name"], t5_drop["target_dropout_at_10_mean"], color="tab:red")
    ax.set_xlabel("Mean Target Dropout@10")
    ax.set_title("Target Dropout@10 by metamorphic relation (offline ranking instability)")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{prefix}_fig_target_dropout_at_10_by_mr.pdf")
    plt.close(fig)

    # Fig: effectiveness Retriever vs GPT
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(metrics))
    width = 0.35
    retr_means = [retr[m].mean() for m in metrics]
    llm_means = [llm[m].mean() for m in metrics]
    ax.bar(x - width / 2, retr_means, width, label="Retriever")
    ax.bar(x + width / 2, llm_means, width, label=args.model)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_title(f"Effectiveness: Retriever vs. {args.model} ({args.which}, n={len(common)})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / f"{prefix}_fig_effectiveness_retriever_vs_llm.pdf")
    plt.close(fig)

    # Fig: robustness by RQ5 subgroup (RBO mean per subgroup, averaged across MRs)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, dim, order in zip(axes, ["history_group", "completeness_group", "stage_group"],
                                [["cold", "non_cold"], ["complete", "incomplete"], ["shallow", "advanced"]]):
        sub = table8_df[table8_df.subgroup_dimension == dim].groupby("subgroup")["rbo_mean"].mean().reindex(order)
        ax.bar(sub.index, sub.values, color="tab:purple")
        ax.set_title(dim)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Mean RBO (averaged across MRs)")
    fig.suptitle("Robustness by RQ5 subgroup (frozen definitions, D24)")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{prefix}_fig_robustness_by_rq5_subgroup.pdf")
    plt.close(fig)

    logger.info("All figures written to %s", figures_dir)


if __name__ == "__main__":
    main()
