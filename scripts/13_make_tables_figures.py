#!/usr/bin/env python3
"""Publication-ready tables and figures (Phase 31), generated only from artifacts
produced by scripts 04/05/11/12 -- never edited by hand.

Usage:
    python scripts/13_make_tables_figures.py --which pilot --model dummy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.13_make_tables_figures")


def table_retriever_effectiveness(tables_dir: Path, which: str, model: str) -> pd.DataFrame:
    eff = pd.read_csv(tables_dir / f"{which}_{model}_effectiveness.csv")
    return eff.groupby("source_type")[["hit_rate_at_1", "hit_rate_at_5", "hit_rate_at_10", "mrr", "ndcg_at_10"]].mean().round(4)


def table_robustness_by_mr(stats_dir: Path, which: str, model: str) -> pd.DataFrame:
    return pd.read_csv(stats_dir / f"{which}_{model}_mr_statistics.csv")


def fig_rbo_by_mr(robustness_df: pd.DataFrame, out_path: Path) -> None:
    data = robustness_df[robustness_df["mr_name"] != "MR_MONOTONICITY"]
    grouped = data.groupby("mr_name")["rbo"].agg(["mean", "std", "count"])
    grouped = grouped.sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(grouped.index, grouped["mean"], xerr=grouped["std"] / grouped["count"] ** 0.5)
    ax.set_xlabel("Mean RBO (source vs. transformed ranking)")
    ax.set_xlim(0, 1)
    ax.set_title("Ranking stability (RBO) by metamorphic relation")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def fig_mard_by_mr(robustness_df: pd.DataFrame, out_path: Path) -> None:
    data = robustness_df[robustness_df["mr_name"] != "MR_MONOTONICITY"]
    grouped = data.groupby("mr_name")["mard"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(grouped.index, grouped.values)
    ax.set_xlabel("Mean Absolute Rank Displacement")
    ax.set_title("Rank displacement by metamorphic relation")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def fig_repeat_vs_mr(robustness_df: pd.DataFrame, repeat_df: pd.DataFrame, out_path: Path) -> None:
    mr_mean = robustness_df[robustness_df["mr_name"] != "MR_MONOTONICITY"].groupby("mr_name")["rbo"].mean()
    repeat_mean = repeat_df["rbo"].mean() if len(repeat_df) else float("nan")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = list(mr_mean.index) + ["EXACT_REPEAT (baseline)"]
    values = list(mr_mean.values) + [repeat_mean]
    colors = ["tab:blue"] * len(mr_mean) + ["tab:orange"]
    ax.barh(labels, values, color=colors)
    ax.set_xlabel("Mean RBO")
    ax.set_xlim(0, 1)
    ax.set_title("Metamorphic instability vs. intrinsic repeated-generation instability")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def fig_robustness_vs_completeness(robustness_df: pd.DataFrame, out_path: Path) -> None:
    data = robustness_df[robustness_df["mr_name"] != "MR_MONOTONICITY"]
    if data["profile_completeness"].nunique() < 2:
        return
    grouped = data.groupby("profile_completeness")["rbo"].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(grouped.index, grouped.values, marker="o")
    ax.set_xlabel("Candidate profile completeness")
    ax.set_ylabel("Mean RBO")
    ax.set_title("Robustness vs. profile completeness")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def fig_robustness_by_cold_start(robustness_df: pd.DataFrame, out_path: Path) -> None:
    data = robustness_df[robustness_df["mr_name"] != "MR_MONOTONICITY"]
    grouped = data.groupby("cold_start_group")["rbo"].mean().reindex(["cold", "low_history", "warm"]).dropna()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(grouped.index, grouped.values)
    ax.set_ylabel("Mean RBO")
    ax.set_title("Robustness by cold-start group")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["pilot", "final"], required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    tables_dir = root / paths_cfg["tables_dir"]
    stats_dir = root / paths_cfg["statistics_dir"]
    figures_dir = root / paths_cfg["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    # D21: figures are built from the QUERY-LEVEL (already-aggregated, no-op-excluded)
    # tables -- never the raw per-variant/per-replicate ones -- so a figure never
    # visually implies more independent observations than there are queries.
    robustness_df = pd.read_csv(tables_dir / f"{args.which}_{args.model}_robustness_query_level.csv")
    repeat_df = pd.read_csv(tables_dir / f"{args.which}_{args.model}_repeat_control_query_level.csv")

    t3 = table_retriever_effectiveness(tables_dir, args.which, args.model)
    t3.to_csv(tables_dir / f"{args.which}_{args.model}_table3_retriever_effectiveness.csv")
    logger.info("Table 3 (retriever vs. LLM effectiveness) written.\n%s", t3.to_string())

    stats_path = stats_dir / f"{args.which}_{args.model}_mr_statistics.csv"
    if stats_path.exists():
        t5 = table_robustness_by_mr(stats_dir, args.which, args.model)
        t5.to_csv(tables_dir / f"{args.which}_{args.model}_table5_robustness_by_mr.csv", index=False)
        logger.info("Table 5 (robustness by MR) written.")
    else:
        logger.warning("No statistics table found at %s; run scripts/12_run_statistics.py first.", stats_path)

    fig_prefix = f"{args.which}_{args.model}"
    fig_rbo_by_mr(robustness_df, figures_dir / f"{fig_prefix}_rbo_by_mr.pdf")
    fig_mard_by_mr(robustness_df, figures_dir / f"{fig_prefix}_mard_by_mr.pdf")
    fig_repeat_vs_mr(robustness_df, repeat_df, figures_dir / f"{fig_prefix}_repeat_vs_mr.pdf")
    fig_robustness_vs_completeness(robustness_df, figures_dir / f"{fig_prefix}_robustness_vs_completeness.pdf")
    fig_robustness_by_cold_start(robustness_df, figures_dir / f"{fig_prefix}_robustness_by_cold_start.pdf")
    logger.info("Figures written to %s", figures_dir)


if __name__ == "__main__":
    main()
