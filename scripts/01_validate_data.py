#!/usr/bin/env python3
"""Validate the downloaded JTH CSVs and produce audit tables (Phase 4).

Usage:
    python scripts/01_validate_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jth_mr.data.preprocess import load_candidates_raw, load_history_raw, load_jobs_raw  # noqa: E402
from jth_mr.data.schemas import (  # noqa: E402
    CANDIDATE_ID_COL,
    CORE_LIST_FIELDS,
    JOB_ID_COL,
    RARE_VALUE_SENTINELS,
)
from jth_mr.data.validate import (  # noqa: E402
    build_data_summary,
    malformed_semicolon_stats,
    missingness_table,
    rare_value_sentinel_stats,
    stage_distribution_table,
    validate_chronological_consistency,
    validate_date_parsing,
    validate_duplicate_processes,
    validate_foreign_keys,
    write_table,
)
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.01_validate_data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    raw_dir = root / paths_cfg["raw_data_dir"]
    tables_dir = root / paths_cfg["tables_dir"]

    logger.info("Loading raw CSVs...")
    candidates = load_candidates_raw(raw_dir / "candidates.csv")
    jobs = load_jobs_raw(raw_dir / "jobs.csv")
    history = load_history_raw(raw_dir / "history.csv")

    report: dict = {}

    logger.info("Checking uniqueness / row counts...")
    summary_df = build_data_summary(candidates, jobs, history)
    write_table(summary_df, tables_dir / "data_summary.csv")

    logger.info("Checking foreign-key integrity...")
    report["foreign_keys"] = validate_foreign_keys(history, candidates, jobs)

    logger.info("Checking duplicate candidate-job processes...")
    report["duplicate_processes"] = validate_duplicate_processes(history)

    logger.info("Checking date parsing / chronological consistency...")
    report["date_parsing"] = validate_date_parsing(history)
    report["chronological_consistency"] = validate_chronological_consistency(history)

    logger.info("Computing missingness tables...")
    cand_missing = missingness_table(candidates, ["create_date", *CORE_LIST_FIELDS, "years_experience",
                                                   "actual_salary", "actual_daily_salary", "zipcode"])
    cand_missing.insert(0, "dataset", "candidates")
    job_missing = missingness_table(jobs, ["create_date", *CORE_LIST_FIELDS, "years_experience",
                                            "salary", "daily_rate", "zipcode"])
    job_missing.insert(0, "dataset", "jobs")
    missingness_df = pd.concat([cand_missing, job_missing], ignore_index=True)
    write_table(missingness_df, tables_dir / "missingness.csv")

    logger.info("Computing last_stage_reached distribution...")
    stage_df = stage_distribution_table(history)
    write_table(stage_df, tables_dir / "stage_distribution.csv")

    logger.info("Checking rare-value sentinel prevalence (skills, expertise_area, job_category)...")
    report["rare_value_sentinels"] = {
        "candidates": {f: rare_value_sentinel_stats(candidates, f) for f in RARE_VALUE_SENTINELS},
        "jobs": {f: rare_value_sentinel_stats(jobs, f) for f in RARE_VALUE_SENTINELS},
    }

    logger.info("Checking semicolon-list malformation...")
    report["malformed_semicolon_lists"] = {
        "candidates": {f: malformed_semicolon_stats(candidates, f) for f in CORE_LIST_FIELDS if f in candidates.columns},
        "jobs": {f: malformed_semicolon_stats(jobs, f) for f in CORE_LIST_FIELDS if f in jobs.columns},
    }

    report_path = root / paths_cfg["manifests_dir"] / "data_validation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True, default=str)

    logger.info("Validation report written to %s", report_path)
    logger.info("Tables written to %s", tables_dir)

    n_orphans = report["foreign_keys"]["n_orphan_candidate_refs"] + report["foreign_keys"]["n_orphan_job_refs"]
    n_mono_viol = report["chronological_consistency"]["n_monotonicity_violations"]
    if n_orphans or n_mono_viol:
        logger.error("Validation found integrity issues: %d orphan FK refs, %d monotonicity violations",
                      n_orphans, n_mono_viol)
        sys.exit(1)
    logger.info("All integrity checks passed.")


if __name__ == "__main__":
    main()
