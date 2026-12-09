#!/usr/bin/env python3
"""Primary exact-repeat-control analysis restricted to the pre-specified 100-query
subset (2026-09-23 correction).

`configs/experiment.yaml: repeat_control.final_queries = 100` is the frozen design
size for the final experiment's exact-repeat control. The query-level repeat-control
table scripts/11_evaluate.py writes (`{which}_{model}_repeat_control_query_level.csv`)
legitimately contains MORE than 100 queries (123 for the final GPT-5.6 Luna run)
because some pilot/final-overlapping queries incidentally already had all 3 replicates
cached from the pilot's own (full-30-query) repeat-control design -- extra, valid data,
but not what the final design pre-specified as its primary n=100 comparison set.

This script does not change any metric, MR definition, or statistical procedure (all
reused unmodified from src/jth_mr/statistics/*); it only restricts the REPEAT-CONTROL
input population to the deterministic 100-query subset
(`random.Random(seed).sample(sorted(query_ids), 100)`, seed=42 -- identical to
`determine_repeat_control_queries()` in scripts/08_run_source_condition.py) for the
PRIMARY MR-vs-repeat-control comparisons, and keeps the full available set (123) as a
labeled sensitivity analysis. Makes no API calls; reads only already-written,
already-frozen query-level tables.

2026-09-25 correction: `analyze()` now also computes `mard_mean` /
`repeat_control_mard_mean` / `excess_rank_displacement_vs_repeat_control` under the
SAME `label`-specific repeat-control population as the RBO figures alongside them.
Previously, `scripts/18_final_deep_analysis.py`'s Table 6 computed its MARD-based
repeat-control baseline from the full n=123-available set regardless of which
repeat-control population the paired RBO/excess-RBO-loss figures next to it used --
an inconsistency, not a different design choice, now fixed at the source. See
`docs/METHODOLOGICAL_DECISIONS.md` for the full account and pre/post comparison.

Usage:
    python scripts/19_repeat_control_100_primary.py --which final --model gpt56_luna
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.statistics.bootstrap import bootstrap_mean_ci  # noqa: E402
from jth_mr.statistics.hypothesis_tests import format_p_value, paired_permutation_test  # noqa: E402
from jth_mr.statistics.multiple_testing import benjamini_hochberg  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.19_repeat_control_100_primary")


def official_repeat_control_ids(all_query_ids: list[str], n_repeat: int, seed: int) -> set[str]:
    """Byte-identical to determine_repeat_control_queries() in
    scripts/08_run_source_condition.py -- reproduced here (not imported) only because
    that function lives in a script module, not a package; the algorithm itself is
    frozen and must never diverge between the two call sites.
    """
    n_repeat = min(n_repeat, len(all_query_ids))
    rng = random.Random(seed)
    return set(rng.sample(sorted(all_query_ids), n_repeat))


def analyze(repeat_ql: pd.DataFrame, robustness_ql: pd.DataFrame, stats_cfg: dict, seed: int,
            label: str) -> pd.DataFrame:
    repeat_control_rbo_mean = repeat_ql["rbo"].mean() if len(repeat_ql) else float("nan")
    # 2026-09-25 correction: MARD_repeat must be drawn from the SAME repeat-control
    # query set as RBO_repeat (the pre-specified n=100 primary subset for `label`
    # starting "PRIMARY", the full n=123-available set for `label` starting
    # "SENSITIVITY") -- not silently mixed. Table 6
    # (scripts/18_final_deep_analysis.py) previously computed its
    # `mard_repeat_control_mean` from the full available set regardless of which
    # repeat-control set the corresponding RBO figures used, an inconsistency this
    # fixes at the source. See docs/METHODOLOGICAL_DECISIONS.md for the full account.
    repeat_control_mard_mean = (
        repeat_ql["mard"].mean() if len(repeat_ql) and "mard" in repeat_ql.columns else float("nan")
    )
    mr_names = sorted(robustness_ql["mr_name"].unique())

    rows = []
    p_values = []
    for mr_name in mr_names:
        mr_data = robustness_ql[robustness_ql["mr_name"] == mr_name]
        n_queries = mr_data["query_id"].nunique()

        rbo_ci = bootstrap_mean_ci(mr_data["rbo"].tolist(), n_resamples=stats_cfg["bootstrap_samples"],
                                    ci=stats_cfg["bootstrap_ci"], seed=seed)
        mard_ci = bootstrap_mean_ci(mr_data["mard"].tolist(), n_resamples=stats_cfg["bootstrap_samples"],
                                     ci=stats_cfg["bootstrap_ci"], seed=seed) if "mard" in mr_data.columns else None

        common_queries = sorted(set(mr_data["query_id"]) & set(repeat_ql["query_id"]))
        if common_queries:
            mr_vals = mr_data.set_index("query_id").loc[common_queries, "rbo"]
            rc_vals = repeat_ql.set_index("query_id").loc[common_queries, "rbo"]
            test = paired_permutation_test(mr_vals.tolist(), rc_vals.tolist(),
                                            n_permutations=stats_cfg["bootstrap_samples"], seed=seed)
        else:
            test = {"observed_diff": float("nan"), "p_value": float("nan"), "n": 0, "n_permutations": stats_cfg["bootstrap_samples"]}

        rows.append({
            "analysis": label, "mr_name": mr_name, "n_queries_mr": int(n_queries),
            "n_repeat_control_queries": len(repeat_ql), "n_paired_common_queries": test["n"],
            "rbo_mean": rbo_ci["estimate"], "rbo_ci_lower": rbo_ci["ci_lower"], "rbo_ci_upper": rbo_ci["ci_upper"],
            "repeat_control_rbo_mean": repeat_control_rbo_mean,
            "excess_rbo_loss_vs_repeat_control": repeat_control_rbo_mean - rbo_ci["estimate"],
            "mard_mean": mard_ci["estimate"] if mard_ci else float("nan"),
            "repeat_control_mard_mean": repeat_control_mard_mean,
            "excess_rank_displacement_vs_repeat_control": (
                (mard_ci["estimate"] - repeat_control_mard_mean) if mard_ci else float("nan")
            ),
            "raw_p_value": test["p_value"],
            "raw_p_value_display": format_p_value(test["p_value"], test.get("n_permutations")) if test["p_value"] == test["p_value"] else "NaN",
        })
        p_values.append(test["p_value"])

    valid_idx = [i for i, p in enumerate(p_values) if p == p]
    fdr = benjamini_hochberg([p_values[i] for i in valid_idx], alpha=stats_cfg["fdr_alpha"])
    for j, i in enumerate(valid_idx):
        rows[i]["adjusted_p_value"] = fdr["adjusted_p_values"][j]
        rows[i]["fdr_rejected"] = fdr["rejected"][j]

    return pd.DataFrame(rows)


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
    prefix = f"{args.which}_{args.model}"

    sample = pd.read_parquet(root / paths_cfg["processed_data_dir"] / f"sample_{args.which}.parquet")
    all_query_ids = sample["query_id"].tolist()
    n_repeat_designed = exp_cfg["repeat_control"][f"{args.which}_queries"]
    official_ids = official_repeat_control_ids(all_query_ids, n_repeat_designed, seed)
    logger.info("Recomputed %d official repeat-control query IDs (seed=%d) -- deterministic, matches "
                "scripts/08_run_source_condition.py's determine_repeat_control_queries() exactly.",
                len(official_ids), seed)

    repeat_ql_full = pd.read_csv(tables_dir / f"{prefix}_repeat_control_query_level.csv")
    robustness_ql = pd.read_csv(tables_dir / f"{prefix}_robustness_query_level.csv")

    available_official = repeat_ql_full[repeat_ql_full["query_id"].isin(official_ids)]
    extra_bonus = repeat_ql_full[~repeat_ql_full["query_id"].isin(official_ids)]
    logger.info("Available query-level repeat-control rows: %d official (of %d designed) + %d incidental "
                "'bonus' (pilot/final overlap, full 3-replicate coverage from the pilot's own design).",
                len(available_official), n_repeat_designed, len(extra_bonus))
    if len(available_official) != n_repeat_designed:
        logger.warning("Only %d/%d designed official repeat-control queries have complete cached data -- "
                        "report this discrepancy explicitly.", len(available_official), n_repeat_designed)

    primary_df = analyze(available_official, robustness_ql, stats_cfg, seed, label=f"PRIMARY_n{len(available_official)}_official")
    sensitivity_df = analyze(repeat_ql_full, robustness_ql, stats_cfg, seed, label=f"SENSITIVITY_n{len(repeat_ql_full)}_all_available")

    combined = pd.concat([primary_df, sensitivity_df], ignore_index=True)
    out_path = stats_dir / f"{prefix}_mr_statistics_repeat100_vs_repeat123.csv"
    combined.to_csv(out_path, index=False)
    logger.info("Combined primary (n=%d) vs. sensitivity (n=%d) table written to %s",
                len(available_official), len(repeat_ql_full), out_path)

    # --- Decision-change comparison ---
    merged = primary_df.merge(sensitivity_df, on="mr_name", suffixes=("_primary100", "_sensitivity123"))
    merged["decision_changed"] = merged["fdr_rejected_primary100"] != merged["fdr_rejected_sensitivity123"]
    decision_path = tables_dir / f"{prefix}_repeat100_vs_repeat123_decision_comparison.csv"
    merged.to_csv(decision_path, index=False)

    logger.info("\n%s", merged[["mr_name", "rbo_mean_primary100", "excess_rbo_loss_vs_repeat_control_primary100",
                                  "raw_p_value_display_primary100", "adjusted_p_value_primary100", "fdr_rejected_primary100",
                                  "fdr_rejected_sensitivity123", "decision_changed"]].to_string(index=False))
    logger.info("MARD (primary n=%d vs. sensitivity n=%d):\n%s", len(available_official), len(repeat_ql_full),
                merged[["mr_name", "mard_mean_primary100", "excess_rank_displacement_vs_repeat_control_primary100",
                        "excess_rank_displacement_vs_repeat_control_sensitivity123"]].to_string(index=False))

    n_changed = int(merged["decision_changed"].sum())
    if n_changed:
        logger.warning("%d / %d MRs changed significance decision between the 100-query primary and "
                        "123-query sensitivity analysis.", n_changed, len(merged))
    else:
        logger.info("No MR changed its significance decision between the 100-query primary and 123-query "
                     "sensitivity analysis.")
    logger.info("Decision-comparison table written to %s", decision_path)


if __name__ == "__main__":
    main()
