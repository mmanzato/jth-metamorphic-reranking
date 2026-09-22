#!/usr/bin/env python3
"""Exploratory data analysis (Phase 4): interactions-over-time and missingness figures.

Usage:
    python scripts/02_eda.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jth_mr.data.preprocess import add_process_start_time, load_history_raw  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.02_eda")


def plot_interactions_over_time(history_df, out_path: Path) -> None:
    counts = history_df.dropna(subset=["process_start_time"]).set_index("process_start_time").resample("MS").size()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(counts.index, counts.values, linewidth=1.2)
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of candidate-job processes started")
    ax.set_title("JTH: candidate-job processes over time (process_start_time, monthly)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_missingness(cand_missing, job_missing, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    axes[0].barh(cand_missing.index, cand_missing.values)
    axes[0].set_title("Candidates: missing rate")
    axes[0].set_xlim(0, 1)
    axes[1].barh(job_missing.index, job_missing.values)
    axes[1].set_title("Jobs: missing rate")
    axes[1].set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    raw_dir = root / paths_cfg["raw_data_dir"]
    figures_dir = root / paths_cfg["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading history and computing process_start_time...")
    history = load_history_raw(raw_dir / "history.csv")
    history = add_process_start_time(history)

    logger.info("Plotting interactions over time...")
    plot_interactions_over_time(history, figures_dir / "interactions_over_time.pdf")

    logger.info("Plotting missingness...")
    import pandas as pd
    cand = pd.read_csv(raw_dir / "candidates.csv", dtype=str)
    jobs = pd.read_csv(raw_dir / "jobs.csv", dtype=str)
    core_cols = ["create_date", "skills", "expertise_area", "job_category", "contract_type",
                 "years_experience", "zipcode"]
    cand_missing = cand[core_cols].apply(lambda s: (s.isna() | (s.astype(str).str.strip() == "")).mean())
    job_missing = jobs[core_cols].apply(lambda s: (s.isna() | (s.astype(str).str.strip() == "")).mean())
    plot_missingness(cand_missing, job_missing, figures_dir / "missingness.pdf")

    logger.info("Figures written to %s", figures_dir)


if __name__ == "__main__":
    main()
