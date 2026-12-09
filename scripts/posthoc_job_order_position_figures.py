#!/usr/bin/env python3
"""POST-HOC DIAGNOSTIC figures for the job-order position-sensitivity analysis.

NOT part of paper/PAPER_BLUEPRINT.md's planned figure set (§G there is
unmodified). Reads only the already-written artifacts/posthoc/*.csv files
produced by scripts/posthoc_job_order_position_analysis.py; makes no API
call, runs no new analysis, modifies no frozen artifact.

Usage:
    python scripts/posthoc_job_order_position_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from jth_mr.utils.config import find_project_root

ROOT = find_project_root()
POSTHOC_DIR = ROOT / "artifacts" / "posthoc"
FIG_DIR = POSTHOC_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BADGE = "POST-HOC DIAGNOSTIC — NOT PART OF FROZEN PRIMARY ANALYSIS"
MODEL_ORDER = ["GPT-5.6 Luna", "Qwen3-14B", "Gemma 3 12B", "GPT-OSS 20B", "Gemini 3.8 Flash"]
COLORS = {"GPT-5.6 Luna": "#4C72B0", "Qwen3-14B": "#DD8452", "Gemma 3 12B": "#55A868",
          "GPT-OSS 20B": "#C44E52", "Gemini 3.8 Flash": "#8172B2"}


def add_badge(fig):
    fig.text(0.5, 0.005, BADGE, ha="center", va="bottom", fontsize=8,
              color="firebrick", fontweight="bold")


def figure_a():
    df = pd.read_csv(POSTHOC_DIR / "job_order_position_magnitude_bins.csv")
    bin_order = ["1-4", "5-9", "10-14", "15-19"]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), sharey=True)
    for ax, model in zip(axes, MODEL_ORDER):
        mdf = df[df.model == model]
        x = np.arange(len(bin_order))
        for direction, marker, sign_label in [("earlier", "o", "moved earlier"), ("later", "s", "moved later")]:
            sub = mdf[mdf.direction == direction].set_index("bin").reindex(bin_order)
            ax.errorbar(x + (0 if direction == "earlier" else 0.08), sub["mean_delta_output"],
                        yerr=[sub["mean_delta_output"] - sub["ci_lower"], sub["ci_upper"] - sub["mean_delta_output"]],
                        fmt=marker + "-", label=sign_label, capsize=3,
                        color="#2C7FB8" if direction == "earlier" else "#D95F02")
        ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
        ax.set_xticks(x)
        ax.set_xticklabels(bin_order, fontsize=8)
        ax.set_title(model, fontsize=10)
        ax.set_xlabel("abs(delta_input) bin")
    axes[0].set_ylabel("mean delta_output (query-level bootstrap 95% CI)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Figure A — Movement magnitude vs. output-rank change, per model", fontsize=12)
    add_badge(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(FIG_DIR / "figure_A_magnitude_dose_response.png", dpi=150)
    plt.close(fig)


def figure_b():
    qdf = pd.read_csv(POSTHOC_DIR / "job_order_position_query_level.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [qdf[qdf.model == m]["displacement_rho"].dropna().values for m in MODEL_ORDER]
    parts = ax.violinplot(data, showmeans=True, showextrema=True)
    for pc, m in zip(parts["bodies"], MODEL_ORDER):
        pc.set_facecolor(COLORS[m])
        pc.set_alpha(0.6)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
    ax.set_xticks(range(1, len(MODEL_ORDER) + 1))
    ax.set_xticklabels(MODEL_ORDER, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("query-level Spearman rho(delta_input, delta_output)")
    ax.set_title("Figure B — Distribution of query-level displacement association, five models", fontsize=11)
    add_badge(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG_DIR / "figure_B_displacement_rho_distribution.png", dpi=150)
    plt.close(fig)


def figure_c():
    item_df = pd.read_csv(POSTHOC_DIR / "job_order_position_item_level.csv")
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), sharex=True, sharey=True)
    for ax, model in zip(axes, MODEL_ORDER):
        sub = item_df[item_df.model == model]
        hb = ax.hexbin(sub["delta_input"], sub["delta_output"], gridsize=25, cmap="viridis", mincnt=1)
        ax.axhline(0, color="white", linewidth=0.5, alpha=0.6)
        ax.axvline(0, color="white", linewidth=0.5, alpha=0.6)
        ax.set_title(model, fontsize=10)
        ax.set_xlabel("delta_input")
    axes[0].set_ylabel("delta_output")
    fig.suptitle("Figure C — Item-level delta_input vs. delta_output (descriptive; points nested within queries)",
                 fontsize=12)
    add_badge(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(FIG_DIR / "figure_C_item_level_hexbin.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure_a()
    figure_b()
    figure_c()
    print(f"Figures written to {FIG_DIR}")
