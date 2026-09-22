#!/usr/bin/env python3
"""Temporal splitting (Phase 6): official-split sanity check + experimental 70/10/20
split. Writes data/processed/{train,validation,test}.parquet and
artifacts/manifests/split.json.

Usage:
    python scripts/03_make_splits.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jth_mr.data.preprocess import (  # noqa: E402
    add_process_start_time,
    add_stage_depth,
    build_canonical_candidates,
    build_canonical_jobs,
    load_history_raw,
    write_parquet,
)
from jth_mr.data.split import (  # noqa: E402
    assert_no_future_leakage,
    experimental_temporal_split,
    official_binary_split,
    split_summary,
)
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.03_make_splits")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    raw_dir = root / paths_cfg["raw_data_dir"]
    processed_dir = root / paths_cfg["processed_data_dir"]

    logger.info("Building canonical candidates/jobs Parquet (Phase 5: raw + normalized representations)...")
    canonical_candidates = build_canonical_candidates(raw_dir / "candidates.csv")
    canonical_jobs = build_canonical_jobs(raw_dir / "jobs.csv")
    write_parquet(canonical_candidates, processed_dir / "candidates.parquet")
    write_parquet(canonical_jobs, processed_dir / "jobs.parquet")

    logger.info("Loading history and computing process_start_time / stage_depth...")
    history = load_history_raw(raw_dir / "history.csv")
    history = add_process_start_time(history)
    history = add_stage_depth(history)

    n_missing_start = history["process_start_time"].isna().sum()
    logger.info("%d / %d history rows have no parseable funnel date (excluded from splitting).",
                n_missing_start, len(history))

    # --- 1. Official-split sanity check (never used as the experimental split) ---
    logger.info("Reproducing official binary_splitter.py (80/20) as a sanity check...")
    official_frac = exp_cfg["split"]["official_sanity_check_train_fraction"]
    official = official_binary_split(history, train_fraction=official_frac)
    official_summary = split_summary(official)
    logger.info("Official sanity-check split: train=%d, test=%d",
                official_summary["train"]["n_processes"], official_summary["test"]["n_processes"])

    # --- 2. Experimental 70/10/20 split ---
    logger.info("Building experimental 70/10/20 temporal split...")
    split_cfg = exp_cfg["split"]
    result = experimental_temporal_split(
        history,
        train_fraction=split_cfg["train_fraction"],
        validation_fraction=split_cfg["validation_fraction"],
        test_fraction=split_cfg["test_fraction"],
    )
    assert_no_future_leakage(result)
    logger.info("No temporal leakage detected across train/validation/test.")

    exp_summary = split_summary(result)
    for name in ["train", "validation", "test"]:
        s = exp_summary[name]
        logger.info("  %-10s: %6d processes | %6d unique candidates | %5d unique jobs | %s -> %s",
                    name, s["n_processes"], s["n_unique_candidates"], s["n_unique_jobs"],
                    s["date_min"], s["date_max"])

    processed_dir.mkdir(parents=True, exist_ok=True)
    result.train.to_parquet(processed_dir / "train.parquet", index=False)
    result.validation.to_parquet(processed_dir / "validation.parquet", index=False)
    result.test.to_parquet(processed_dir / "test.parquet", index=False)
    logger.info("Wrote train/validation/test parquet files to %s", processed_dir)

    manifest = {
        "official_sanity_check": official_summary,
        "experimental_split": exp_summary,
        "config": split_cfg,
        "n_history_rows_total": int(len(history)),
        "n_rows_excluded_no_date": int(n_missing_start),
    }
    manifest_path = root / paths_cfg["manifests_dir"] / "split.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True, default=str)
    logger.info("Split manifest written to %s", manifest_path)


if __name__ == "__main__":
    main()
