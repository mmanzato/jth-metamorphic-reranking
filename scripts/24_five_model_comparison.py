#!/usr/bin/env python3
"""Formal five-model (GPT-5.6 Luna / Qwen3-14B / Gemma 3 12B / GPT-OSS 20B /
Gemini 3.8 Flash) cross-model comparison (final 500-query experiment only, D45/D46).

Generalizes scripts/23_four_model_comparison.py from C(4,2)=6 pairs to C(5,2)=10
pairs. Reuses every existing metric/statistical procedure unmodified
(`paired_bootstrap_diff_ci`, `paired_permutation_test`, `benjamini_hochberg`, the
query-level tables already written by scripts/11/12/18/19) -- this script only
combines five already-computed, already-frozen per-model result sets. It makes no
API calls and regenerates no upstream artifact.

Two SEPARATE families, per D45 (never merged, never sharing one BH-FDR correction):

1. ROBUSTNESS (main multi-model inference, D45): per model and MR,
   Delta_m,MR(query) = RBO_repeat,m(query) - RBO_MR,m(query), defined only for
   queries with both a valid query-level repeat estimate and a valid MR
   observation (D46 rules 3-5). 10 model pairs x 7 MRs = 70 pairwise MR-level
   tests, ONE shared Benjamini-Hochberg FDR family at alpha=0.05. Each pairwise
   test uses the intersection of the two models' own applicable-query sets for
   that MR (D46 rule 6) -- never a fixed five-way intersection.

2. EFFECTIVENESS (secondary, D45): 10 model pairs x 5 metrics (HitRate@1/5/10,
   MRR, NDCG@10) = 50 paired tests, its OWN separate Benjamini-Hochberg FDR
   family. Each pair is joined by query_id on the intersection of queries with a
   valid SOURCE ranking for BOTH models (D46 rule 2) -- never imputed.

No composite score, no overall winner, at either family.

Usage:
    python scripts/24_five_model_comparison.py --which final \\
        --model-gpt gpt56_luna --model-qwen qwen3_14b_mlx_4bit_constrained_v3 \\
        --model-gemma gemma3_12b_mlx_4bit_final --model-gptoss gpt_oss_20b_mlx_final \\
        --model-gemini gemini_3_8_flash_final
"""

from __future__ import annotations

import argparse
import itertools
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

logger = get_logger("scripts.24_five_model_comparison")

MODEL_KEYS = ["GPT", "Qwen", "Gemma", "GPTOSS", "Gemini"]


def per_query_delta(repeat_ql: pd.DataFrame, robustness_ql: pd.DataFrame, mr: str,
                     repeat_ids: set[str]) -> pd.Series:
    """D46 rule 5: Delta defined only where BOTH a valid repeat estimate (rule 3)
    AND a valid MR observation (rule 4) exist for this model -- both input tables
    already contain only valid, query-level-aggregated rows (scripts/11), so the
    set intersection below is exactly D46's matched-query protocol.
    """
    repeat_subset = repeat_ql[repeat_ql["query_id"].isin(repeat_ids)].set_index("query_id")["rbo"]
    mr_subset = robustness_ql[robustness_ql["mr_name"] == mr].set_index("query_id")["rbo"]
    common = sorted(set(repeat_subset.index) & set(mr_subset.index))
    return pd.Series({q: repeat_subset[q] - mr_subset[q] for q in common})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["pilot", "final"], required=True)
    parser.add_argument("--model-gpt", required=True)
    parser.add_argument("--model-qwen", required=True)
    parser.add_argument("--model-gemma", required=True)
    parser.add_argument("--model-gptoss", required=True)
    parser.add_argument("--model-gemini", required=True)
    args = parser.parse_args()

    models = {
        "GPT": args.model_gpt, "Qwen": args.model_qwen, "Gemma": args.model_gemma,
        "GPTOSS": args.model_gptoss, "Gemini": args.model_gemini,
    }

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    stats_cfg = exp_cfg["statistics"]
    seed = exp_cfg["random_seed"]
    n_repeat = exp_cfg["repeat_control"]["final_queries"]

    tables_dir = root / paths_cfg["tables_dir"]
    stats_dir = root / paths_cfg["statistics_dir"]
    out_dir = tables_dir

    def load(model: str, suffix: str) -> pd.DataFrame:
        return pd.read_csv(tables_dir / f"{args.which}_{model}_{suffix}.csv")

    eff = {k: load(v, "effectiveness") for k, v in models.items()}
    repeat = {k: load(v, "repeat_control_query_level") for k, v in models.items()}
    rob = {k: load(v, "robustness_query_level") for k, v in models.items()}
    mono = {k: load(v, "monotonicity") for k, v in models.items()}

    # D47 (post-hoc cross-model integrity audit, 2026-09-28): the SAME canonical
    # n=100 primary repeat-control subset for every model, derived from the
    # frozen model-independent query population -- NEVER from a model's own
    # effectiveness table. The previous per-model derivation
    # (`sorted(set(eff[k]["query_id"]))`) happened to reproduce the correct
    # canonical set whenever that table had all 500 rows, but silently diverged
    # for Gemini 3.8 Flash (499 rows, one invalid SOURCE response correctly
    # excluded per D46 rule 2) -- see FINAL_CROSS_MODEL_INTEGRITY_AUDIT.md and
    # FINAL_70TEST_CORRECTION_REPORT.md for the full diagnosis and impact.
    canonical_repeat_ids = load_primary_repeat_control_ids(root=root, which=args.which, n=n_repeat, seed=seed)
    repeat_ids = {k: canonical_repeat_ids for k in models}
    logger.info("Canonical primary exact-repeat subset (D47): n=%d (frozen design, seed=%d), "
                "identical for all %d models.", len(canonical_repeat_ids), seed, len(models))

    mr_names = sorted(set.intersection(*[set(rob[k]["mr_name"].unique()) for k in models]))
    assert len(mr_names) == 7, f"Expected 7 MRs common to all five models, got {len(mr_names)}: {mr_names}"
    logger.info("MR family (present for all five models): %s", mr_names)

    pairs = list(itertools.combinations(MODEL_KEYS, 2))
    assert len(pairs) == 10, f"expected C(5,2)=10 model pairs, got {len(pairs)}"

    # ================================================================
    # FAMILY 1: ROBUSTNESS -- 10 pairs x 7 MRs = 70 tests, ONE shared BH-FDR family
    # ================================================================
    repeat_rbo = {
        k: bootstrap_mean_ci(repeat[k][repeat[k].query_id.isin(repeat_ids[k])]["rbo"].tolist(),
                              n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
        for k in models
    }
    per_model_rows = []
    for mr in mr_names:
        row = {"mr_name": mr}
        for k in models:
            mr_rbo = rob[k][rob[k].mr_name == mr]["rbo"]
            row[f"{k}_repeat_rbo"] = repeat_rbo[k]["estimate"]
            row[f"{k}_mr_rbo"] = float(mr_rbo.mean())
            row[f"{k}_excess_rbo_loss"] = repeat_rbo[k]["estimate"] - float(mr_rbo.mean())
        per_model_rows.append(row)
    per_model_df = pd.DataFrame(per_model_rows)
    per_model_path = out_dir / f"{args.which}_x7_five_model_per_mr_table.csv"
    per_model_df.to_csv(per_model_path, index=False)
    logger.info("Per-model table (repeat RBO / MR RBO / excess loss, 5 models x 7 MRs) written to %s",
                per_model_path)
    logger.info("\n%s", per_model_df.to_string(index=False))

    x8_rows, raw_p = [], []
    for model_a, model_b in pairs:
        for mr in mr_names:
            delta_a = per_query_delta(repeat[model_a], rob[model_a], mr, repeat_ids[model_a])
            delta_b = per_query_delta(repeat[model_b], rob[model_b], mr, repeat_ids[model_b])
            common_q = sorted(set(delta_a.index) & set(delta_b.index))
            a_vals = delta_a.loc[common_q].tolist()
            b_vals = delta_b.loc[common_q].tolist()

            diff_ci = paired_bootstrap_diff_ci(b_vals, a_vals, n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
            test = paired_permutation_test(b_vals, a_vals, n_permutations=stats_cfg["bootstrap_samples"], seed=seed)
            row = {
                "model_pair": f"{model_a}_vs_{model_b}", "mr_name": mr, "n_queries": len(common_q),
                f"{model_a}_mean_delta": float(np.mean(a_vals)) if a_vals else float("nan"),
                f"{model_b}_mean_delta": float(np.mean(b_vals)) if b_vals else float("nan"),
                "diff_mean": diff_ci["estimate"], "diff_ci_lower": diff_ci["ci_lower"],
                "diff_ci_upper": diff_ci["ci_upper"], "raw_p_value": test["p_value"],
                "raw_p_value_display": format_p_value(test["p_value"], test.get("n_permutations")),
            }
            x8_rows.append(row)
            raw_p.append(test["p_value"])

    assert len(x8_rows) == 70, f"Expected exactly 70 pairwise MR-level tests, got {len(x8_rows)}"
    fdr = benjamini_hochberg(raw_p, alpha=stats_cfg["fdr_alpha"])
    for i, row in enumerate(x8_rows):
        row["adjusted_p_value"] = fdr["adjusted_p_values"][i]
        row["fdr_rejected"] = fdr["rejected"][i]
        row["direction"] = ("more_disrupted" if row["diff_mean"] > 0 else "less_disrupted") \
            if row["fdr_rejected"] else "n.s."
    x8_df = pd.DataFrame(x8_rows)
    x8_path = stats_dir / f"{args.which}_x8_five_model_pairwise_excess_loss_diff_70tests.csv"
    x8_df.to_csv(x8_path, index=False)
    logger.info("Pairwise 70-test ROBUSTNESS table (one shared BH-FDR family, D45) written to %s", x8_path)
    n_sig = int(x8_df["fdr_rejected"].sum())
    logger.info("Significant (FDR-rejected) pairwise MR-level comparisons: %d / 70", n_sig)
    logger.info("\n%s", x8_df[x8_df["fdr_rejected"]][["model_pair", "mr_name", "n_queries", "diff_mean",
                                                          "adjusted_p_value"]].to_string(index=False))

    # ================================================================
    # MR-ordering consistency across five models (descriptive, n=7 per pair)
    # ================================================================
    losses = {k: [row[f"{k}_excess_rbo_loss"] for row in per_model_rows] for k in models}
    ordering_rows = []
    for model_a, model_b in pairs:
        sp = scipy_stats.spearmanr(losses[model_a], losses[model_b])
        kt = scipy_stats.kendalltau(losses[model_a], losses[model_b])
        ordering_rows.append({
            "model_pair": f"{model_a}_vs_{model_b}", "n_mrs": len(mr_names),
            "spearman_rho": float(sp.correlation), "spearman_p_value": float(sp.pvalue),
            "kendall_tau": float(kt.correlation), "kendall_p_value": float(kt.pvalue),
            "note": "descriptive only, n=7 -- not FDR-corrected, not a primary inferential claim",
        })
    ordering_df = pd.DataFrame(ordering_rows)
    ordering_path = out_dir / f"{args.which}_mr_ordering_consistency_five_model.csv"
    ordering_df.to_csv(ordering_path, index=False)
    logger.info("MR-ordering consistency (descriptive, n=7 per pair, 10 pairs) written to %s", ordering_path)
    logger.info("\n%s", ordering_df.to_string(index=False))

    job_order_rank1 = {
        k: (per_model_df.loc[per_model_df[f"{k}_excess_rbo_loss"].idxmax(), "mr_name"] == "MR_JOB_ORDER")
        for k in models
    }
    logger.info("MR_JOB_ORDER is rank-1 (most disruptive) for: %s",
                {k: bool(v) for k, v in job_order_rank1.items()})

    # ================================================================
    # FAMILY 2: EFFECTIVENESS -- 10 pairs x 5 metrics = 50 tests, its OWN BH-FDR family
    # (D45 secondary family, D46 rule 2: paired on valid-SOURCE-ranking intersection)
    # ================================================================
    metrics = ["hit_rate_at_1", "hit_rate_at_5", "hit_rate_at_10", "mrr", "ndcg_at_10"]
    src = {k: eff[k][eff[k].source_type == "llm_source"].set_index("query_id") for k in models}

    y_rows, raw_p_eff = [], []
    for model_a, model_b in pairs:
        common_q = sorted(set(src[model_a].index) & set(src[model_b].index))
        for metric in metrics:
            a_vals = src[model_a].loc[common_q, metric].tolist()
            b_vals = src[model_b].loc[common_q, metric].tolist()
            diff_ci = paired_bootstrap_diff_ci(b_vals, a_vals, n_resamples=stats_cfg["bootstrap_samples"], seed=seed)
            test = paired_permutation_test(b_vals, a_vals, n_permutations=stats_cfg["bootstrap_samples"], seed=seed)
            y_rows.append({
                "model_pair": f"{model_a}_vs_{model_b}", "metric": metric, "n_queries": len(common_q),
                f"{model_a}_mean": float(np.mean(a_vals)) if a_vals else float("nan"),
                f"{model_b}_mean": float(np.mean(b_vals)) if b_vals else float("nan"),
                "diff_mean": diff_ci["estimate"], "diff_ci_lower": diff_ci["ci_lower"],
                "diff_ci_upper": diff_ci["ci_upper"], "raw_p_value": test["p_value"],
                "raw_p_value_display": format_p_value(test["p_value"], test.get("n_permutations")),
            })
            raw_p_eff.append(test["p_value"])

    assert len(y_rows) == 50, f"Expected exactly 50 pairwise effectiveness tests, got {len(y_rows)}"
    fdr_eff = benjamini_hochberg(raw_p_eff, alpha=stats_cfg["fdr_alpha"])
    for i, row in enumerate(y_rows):
        row["adjusted_p_value"] = fdr_eff["adjusted_p_values"][i]
        row["fdr_rejected"] = fdr_eff["rejected"][i]
    y_df = pd.DataFrame(y_rows)
    y_path = stats_dir / f"{args.which}_y1_five_model_pairwise_effectiveness_50tests.csv"
    y_df.to_csv(y_path, index=False)
    logger.info("Pairwise 50-test EFFECTIVENESS table (SEPARATE shared BH-FDR family, D45) written to %s", y_path)
    n_sig_eff = int(y_df["fdr_rejected"].sum())
    logger.info("Significant (FDR-rejected) pairwise effectiveness comparisons: %d / 50", n_sig_eff)
    logger.info("\n%s", y_df[y_df["fdr_rejected"]][["model_pair", "metric", "n_queries", "diff_mean",
                                                        "adjusted_p_value"]].to_string(index=False))

    # ================================================================
    # Main five-model summary table (no composite score, no ranking) -- item 17
    # ================================================================
    def eff_llm_source(k: str) -> dict:
        d = eff[k][eff[k].source_type == "llm_source"]
        return {m: float(d[m].mean()) for m in ["hit_rate_at_10", "ndcg_at_10"]}

    failures_path_by_model = {k: tables_dir / f"{args.which}_{v}_failures.csv" for k, v in models.items()}
    summary_rows = []
    for k in models:
        m = eff_llm_source(k)
        mean_excess = float(np.mean([row[f"{k}_excess_rbo_loss"] for row in per_model_rows]))
        job_order_row = next(row for row in per_model_rows if row["mr_name"] == "MR_JOB_ORDER")
        job_order_rbo = job_order_row[f"{k}_mr_rbo"]
        job_order_loss = job_order_row[f"{k}_excess_rbo_loss"]
        mono_rate = float(mono[k]["monotonicity_violation"].mean())
        fail_df = pd.read_csv(failures_path_by_model[k]) if failures_path_by_model[k].exists() else pd.DataFrame()
        n_invalid = len(fail_df)
        summary_rows.append({
            "model": k, "source_ndcg_at_10": m["ndcg_at_10"], "source_hit_rate_at_10": m["hit_rate_at_10"],
            "exact_repeat_rbo": repeat_rbo[k]["estimate"], "mean_excess_rbo_loss": mean_excess,
            "mr_job_order_rbo": job_order_rbo, "mr_job_order_excess_loss": job_order_loss,
            "monotonicity_violation_rate": mono_rate, "n_invalid_responses": n_invalid,
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / f"{args.which}_five_model_effectiveness_vs_robustness_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Five-model summary (no composite score, no ranking) written to %s", summary_path)
    logger.info("\n%s", summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
