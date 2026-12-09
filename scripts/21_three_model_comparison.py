#!/usr/bin/env python3
"""Formal three-model (GPT-5.6 Luna / Qwen3-14B / Gemma 3 12B) cross-model robustness
comparison (final 500-query experiment only, D38).

Reuses every existing metric/statistical procedure unmodified
(`paired_bootstrap_diff_ci`, `paired_permutation_test`, `benjamini_hochberg`, the
query-level tables already written by scripts/11/12/19) -- this script only combines
three already-computed, already-frozen per-model result sets. It makes no API calls
and regenerates no upstream artifact.

The primary cross-model quantity, per MR, is each model's own EXCESS RBO loss,
computed per query:

    Delta_m,MR(query) = RBO_repeat,m(query) - RBO_MR,m(query)

so that each model is judged against its own intrinsic exact-repeat noise before any
cross-model comparison is made. `RBO_repeat,m(query)` is defined only for that model's
own pre-specified n=100 primary exact-repeat subset (D25/D33); Delta is therefore only
defined, per MR and model, for queries in the intersection of (a) that model's n=100
subset and (b) queries where the MR was applicable (PASSED the D18 audit) for that
model -- computed independently per model, never silently padded.

With three models there are 3 pairwise comparisons (GPT-Qwen, GPT-Gemma, Qwen-Gemma)
across 7 MRs = 21 pairwise MR-level tests, frozen (D38, BEFORE any final Gemma result
was examined) to form ONE Benjamini-Hochberg FDR family at alpha=0.05 -- not 3
separate 7-test families, and not retroactively narrowed after seeing results. Each
pairwise test uses the intersection of the two models' own applicable-query sets for
that MR (never a fixed three-way intersection, since a query excluded for one model by
D18 should not silently drop it for a pair that doesn't involve that model).

The existing GPT-vs-Qwen-only 7-test analysis (scripts/20_cross_model_comparison.py)
remains unmodified and may still be cited as the originally frozen two-model analysis;
it is a separate FDR family from the one computed here.

Usage:
    python scripts/21_three_model_comparison.py --which final \\
        --model-gpt gpt56_luna --model-qwen qwen3_14b_mlx_4bit_constrained_v3 \\
        --model-gemma gemma3_12b_mlx_4bit_final
"""

from __future__ import annotations

import argparse
import itertools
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

logger = get_logger("scripts.21_three_model_comparison")


def per_query_delta(repeat_ql: pd.DataFrame, robustness_ql: pd.DataFrame, mr: str,
                     repeat_ids: set[str]) -> pd.Series:
    """Byte-identical to scripts/20_cross_model_comparison.py's function of the same
    name: Delta_m,MR(query) = RBO_repeat,m(query) - RBO_MR,m(query)."""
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
    args = parser.parse_args()

    models = {"GPT": args.model_gpt, "Qwen": args.model_qwen, "Gemma": args.model_gemma}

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

    eff = {k: load(v, "effectiveness") for k, v in models.items()}
    repeat = {k: load(v, "repeat_control_query_level") for k, v in models.items()}
    rob = {k: load(v, "robustness_query_level") for k, v in models.items()}
    mono = {k: load(v, "monotonicity") for k, v in models.items()}

    # D47: the SAME canonical n=100 primary repeat-control subset for every model,
    # derived from the frozen model-independent query population (never from a
    # model's own effectiveness table -- see jth_mr.utils.repeat_control).
    canonical_repeat_ids = load_primary_repeat_control_ids(root=root, which=args.which, n=n_repeat, seed=seed)
    repeat_ids = {k: canonical_repeat_ids for k in models}
    logger.info("Canonical primary exact-repeat subset (D47): n=%d (frozen design, seed=%d), "
                "identical for all %d models.", len(canonical_repeat_ids), seed, len(models))

    mr_names = sorted(set.intersection(*[set(rob[k]["mr_name"].unique()) for k in models]))
    logger.info("MR family (present for all three models): %s", mr_names)

    # ================================================================
    # Per-model table -- repeat RBO, MR RBO, excess RBO loss, for every model x MR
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
    per_model_path = out_dir / f"{args.which}_x5_three_model_per_mr_table.csv"
    per_model_df.to_csv(per_model_path, index=False)
    logger.info("Per-model table (repeat RBO / MR RBO / excess loss, 3 models x 7 MRs) written to %s",
                per_model_path)
    logger.info("\n%s", per_model_df.to_string(index=False))

    # ================================================================
    # Pairwise formal analysis -- 3 pairs x 7 MRs = 21 tests, ONE shared FDR family
    # (D38, frozen before any final Gemma result was seen)
    # ================================================================
    pairs = [("GPT", "Qwen"), ("GPT", "Gemma"), ("Qwen", "Gemma")]
    x6_rows = []
    raw_p = []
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
            x6_rows.append(row)
            raw_p.append(test["p_value"])

    assert len(x6_rows) == 21, f"Expected exactly 21 pairwise MR-level tests, got {len(x6_rows)}"
    fdr = benjamini_hochberg(raw_p, alpha=stats_cfg["fdr_alpha"])
    for i, row in enumerate(x6_rows):
        row["adjusted_p_value"] = fdr["adjusted_p_values"][i]
        row["fdr_rejected"] = fdr["rejected"][i]
    x6_df = pd.DataFrame(x6_rows)
    x6_path = out_dir / f"{args.which}_x6_three_model_pairwise_excess_loss_diff_21tests.csv"
    x6_df.to_csv(x6_path, index=False)
    logger.info("Pairwise 21-test table (one shared BH-FDR family, D38) written to %s", x6_path)
    logger.info("\n%s", x6_df[["model_pair", "mr_name", "n_queries", "diff_mean", "diff_ci_lower",
                                 "diff_ci_upper", "raw_p_value_display", "adjusted_p_value",
                                 "fdr_rejected"]].to_string(index=False))

    # ================================================================
    # MR-ordering consistency across three models (descriptive, n=7 per pair)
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
    ordering_path = out_dir / f"{args.which}_mr_ordering_consistency_three_model.csv"
    ordering_df.to_csv(ordering_path, index=False)
    logger.info("MR-ordering consistency (descriptive, n=7 per pair) written to %s", ordering_path)
    logger.info("\n%s", ordering_df.to_string(index=False))

    job_order_rank1 = {
        k: (per_model_df.loc[per_model_df[f"{k}_excess_rbo_loss"].idxmax(), "mr_name"] == "MR_JOB_ORDER")
        for k in models
    }
    logger.info("MR_JOB_ORDER is rank-1 (most disruptive) for: %s",
                {k: bool(v) for k, v in job_order_rank1.items()})

    # ================================================================
    # Effectiveness-vs-robustness three-model summary (no composite score, no ranking)
    # ================================================================
    def eff_llm_source(k: str) -> dict:
        d = eff[k][eff[k].source_type == "llm_source"]
        return {m: float(d[m].mean()) for m in ["hit_rate_at_10", "ndcg_at_10"]}

    summary_rows = []
    for k in models:
        m = eff_llm_source(k)
        mean_excess = float(np.mean([row[f"{k}_excess_rbo_loss"] for row in per_model_rows]))
        job_order_loss = next(row[f"{k}_excess_rbo_loss"] for row in per_model_rows if row["mr_name"] == "MR_JOB_ORDER")
        mono_rate = float(mono[k]["monotonicity_violation"].mean())
        summary_rows.append({
            "model": k, "source_ndcg_at_10": m["ndcg_at_10"], "source_hit_rate_at_10": m["hit_rate_at_10"],
            "exact_repeat_rbo": repeat_rbo[k]["estimate"], "mean_excess_rbo_loss": mean_excess,
            "mr_job_order_excess_loss": job_order_loss, "monotonicity_violation_rate": mono_rate,
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / f"{args.which}_three_model_effectiveness_vs_robustness_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Three-model effectiveness-vs-robustness summary (no composite score) written to %s",
                summary_path)
    logger.info("\n%s", summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
