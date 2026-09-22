#!/usr/bin/env python3
"""Deterministic stratified sampling of the experiment query set (Phase 10).

Samples from Population B (re-ranking-conditioned: target naturally in the retriever's
Top-K; D8) by default, stratified by cold_start_group x profile_completeness_bin x
stage_depth_bin, proportional to each stratum's size in the population. The exact
selected query_ids are saved permanently; re-running with a different --n does not
change the model used downstream, and changing the model never changes this sample
(Phase 10's explicit requirement).

Usage:
    python scripts/06_build_experiment_sample.py --which pilot
    python scripts/06_build_experiment_sample.py --which final   # requires authorization; see README
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.seeds import derive_seed  # noqa: E402

logger = get_logger("scripts.06_build_experiment_sample")

# Documented, configurable grouping of stage_depth (0-9) into coarse funnel bins for
# stratification purposes (Phase 10). See docs/METHODOLOGICAL_DECISIONS.md if this
# grouping changes.
STAGE_DEPTH_BINS = {
    "shallow": range(0, 2),   # Application Made, Shortlist
    "mid": range(2, 5),       # Qualification, Resume Sent, 1st Interview
    "deep": range(5, 10),     # 2nd Interview .. Offer Accepted
}


def stage_depth_bin(depth: int) -> str:
    for name, rng in STAGE_DEPTH_BINS.items():
        if depth in rng:
            return name
    return "unknown"


def stratified_sample(df: pd.DataFrame, strata_cols: list[str], n: int, seed: int) -> tuple[pd.DataFrame, dict]:
    n = min(n, len(df))
    frac = n / len(df)
    parts = []
    strata_report = {}
    for key, group in df.groupby(strata_cols, dropna=False):
        key_str = "|".join(map(str, key)) if isinstance(key, tuple) else str(key)
        target_k = round(len(group) * frac)
        target_k = min(target_k, len(group))
        stratum_seed = derive_seed(seed, "sample", key_str)
        sampled = group.sample(n=target_k, random_state=stratum_seed) if target_k > 0 else group.iloc[0:0]
        parts.append(sampled)
        strata_report[key_str] = {"population_size": len(group), "sampled": len(sampled)}

    sample_df = pd.concat(parts) if parts else df.iloc[0:0]

    # Rounding can leave the total a few off n; adjust deterministically.
    diff = n - len(sample_df)
    rng = np.random.default_rng(derive_seed(seed, "sample_adjustment"))
    if diff > 0:
        remaining = df.drop(sample_df.index)
        if len(remaining):
            extra = remaining.sample(n=min(diff, len(remaining)), random_state=int(rng.integers(0, 2**31 - 1)))
            sample_df = pd.concat([sample_df, extra])
    elif diff < 0:
        drop_idx = rng.choice(sample_df.index, size=-diff, replace=False)
        sample_df = sample_df.drop(drop_idx)

    weights = {k: v["population_size"] / v["sampled"] if v["sampled"] else None for k, v in strata_report.items()}
    return sample_df, {"strata": strata_report, "sampling_weights": weights, "requested_n": n, "actual_n": len(sample_df)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["pilot", "final"], required=True)
    parser.add_argument("--population", choices=["A", "B"], default="B",
                         help="A = end-to-end, B = re-ranking-conditioned (default, per D8)")
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)

    processed_dir = root / paths_cfg["processed_data_dir"]
    queries = pd.read_parquet(processed_dir / "test_queries.parquet")

    if args.population == "B":
        pool = queries[queries["target_in_pool"]]
    else:
        pool = queries

    pool = pool.copy()
    pool["completeness_bin"] = pool["profile_completeness"].round(2)
    pool["stage_bin"] = pool["stage_depth"].apply(lambda d: stage_depth_bin(int(d)) if pd.notna(d) else "unknown")

    n = exp_cfg["sampling"]["pilot_n_queries"] if args.which == "pilot" else exp_cfg["sampling"]["final_n_queries"]
    seed = exp_cfg["random_seed"]

    strata_cols = ["cold_start_group", "completeness_bin", "stage_bin"]
    sample_df, report = stratified_sample(pool, strata_cols, n, seed)

    logger.info("Sampled %d / requested %d queries for '%s' (population %s).",
                len(sample_df), n, args.which, args.population)
    logger.info("Cold-start group distribution:\n%s", sample_df["cold_start_group"].value_counts().to_string())

    out_dir = processed_dir
    sample_path = out_dir / f"sample_{args.which}.parquet"
    sample_df.to_parquet(sample_path, index=False)

    ids_path = root / paths_cfg["manifests_dir"] / f"sample_{args.which}_query_ids.json"
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    with ids_path.open("w", encoding="utf-8") as fh:
        json.dump({
            "which": args.which,
            "population": args.population,
            "random_seed": seed,
            "query_ids": sorted(sample_df["query_id"].tolist()),
            "sampling_report": report,
        }, fh, indent=2, sort_keys=True, default=str)

    logger.info("Sample written to %s", sample_path)
    logger.info("Query-ID manifest written to %s", ids_path)


if __name__ == "__main__":
    main()
