#!/usr/bin/env python3
"""POST-HOC VALIDITY AUDIT of scripts/posthoc_job_order_position_analysis.py.

Read-only with respect to every frozen artifact and the existing posthoc report.
Writes only new diagnostic CSVs under artifacts/posthoc/. See
artifacts/reports/POSTHOC_JOB_ORDER_POSITION_VALIDITY_AUDIT.md for the write-up.

Usage:
    python scripts/posthoc_job_order_position_validity_audit.py
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from jth_mr.statistics.bootstrap import bootstrap_mean_ci
from jth_mr.statistics.hypothesis_tests import format_p_value, paired_permutation_test
from jth_mr.statistics.multiple_testing import benjamini_hochberg
from jth_mr.utils.config import find_project_root, load_config
from jth_mr.utils.logging import get_logger

logger = get_logger("scripts.posthoc_job_order_position_validity_audit")

ROOT = find_project_root()
PATHS_CFG = load_config("paths", ROOT)
RAW_DIR = ROOT / PATHS_CFG["raw_responses_dir"]
PROMPTS_DIR = ROOT / "artifacts" / "prompts" / "final"
POSTHOC_DIR = ROOT / "artifacts" / "posthoc"
POSTHOC_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "GPT-5.6 Luna": "gpt56_luna",
    "Qwen3-14B": "qwen3_14b_mlx_4bit_constrained_v3",
    "Gemma 3 12B": "gemma3_12b_mlx_4bit_final",
    "GPT-OSS 20B": "gpt_oss_20b_mlx_final",
    "Gemini 3.8 Flash": "gemini_3_8_flash_final",
}
SEEDS = [101, 202, 303]
SEED_PAIRS = list(itertools.combinations(SEEDS, 2))
N_RESAMPLES = 10000
BOOT_SEED = 42


def main() -> None:
    final_query_ids = sorted(set(json.load(open(ROOT / "artifacts" / "manifests" / "sample_final_query_ids.json"))["query_ids"]))
    item_df = pd.read_csv(POSTHOC_DIR / "job_order_position_item_level.csv")

    # ================================================================
    # Section 2: tag/display-position audit (empirical, across all presentations)
    # ================================================================
    logger.info("=== Section 2: tag/display-position audit ===")
    tag_pos_rows = []
    for q in final_query_ids:
        presentations = [("source", PROMPTS_DIR / f"{q}__source__source.json")]
        for s in SEEDS:
            presentations.append((f"seed{s}", PROMPTS_DIR / f"{q}__MR_JOB_ORDER__seed{s}.json"))
        for variant, path in presentations:
            if not path.exists():
                continue
            d = json.load(open(path))
            prompt = d["ranking_request"]["rendered_prompt"]
            headers = re.findall(r"Job (J\d\d):", prompt)
            expected = [f"J{i:02d}" for i in range(1, len(headers) + 1)]
            matches = headers == expected
            tag_pos_rows.append({"query_id": q, "variant": variant, "n_headers_found": len(headers),
                                  "matches_strict_ascending_order": matches,
                                  "first_5_headers": ",".join(headers[:5])})
    tag_pos_df = pd.DataFrame(tag_pos_rows)
    tag_pos_df.to_csv(POSTHOC_DIR / "job_order_tag_position_audit.csv", index=False)
    n_audited = len(tag_pos_df)
    n_match = int(tag_pos_df["matches_strict_ascending_order"].sum())
    logger.info("Tag/display-position audit: %d presentations audited (500 queries x [source + 3 MR variants]); "
                "%d/%d (%.4f%%) have tag headers in strict ascending J01..J20 order matching literal display order. "
                "%d exceptions.", n_audited, n_match, n_audited, 100 * n_match / n_audited, n_audited - n_match)

    # ================================================================
    # Section 4: tag-position confounding quantification
    # ================================================================
    logger.info("=== Section 4: tag-position confounding quantification ===")
    # Recompute delta_tag independently from tag_to_job_id (source of truth), for the
    # SAME stable job, and compare against delta_input already stored in item_df
    # (which was itself computed as mr_input_position - source_input_position, where
    # *_input_position = int(tag[1:]) -- i.e. the tag numeric index).
    confound_rows = []
    for q in final_query_ids:
        src_path = PROMPTS_DIR / f"{q}__source__source.json"
        if not src_path.exists():
            continue
        src = json.load(open(src_path))
        job2tag_src = {job: tag for tag, job in src["tag_to_job_id"].items()}
        for s in SEEDS:
            mr_path = PROMPTS_DIR / f"{q}__MR_JOB_ORDER__seed{s}.json"
            if not mr_path.exists():
                continue
            mr = json.load(open(mr_path))
            job2tag_mr = {job: tag for tag, job in mr["tag_to_job_id"].items()}
            for job in src["tag_to_job_id"].values():
                if job not in job2tag_mr:
                    continue
                src_tag_idx = int(job2tag_src[job][1:])
                mr_tag_idx = int(job2tag_mr[job][1:])
                delta_tag = mr_tag_idx - src_tag_idx
                confound_rows.append({"query_id": q, "seed": s, "job_id": job,
                                       "source_tag_index": src_tag_idx, "mr_tag_index": mr_tag_idx,
                                       "delta_tag": delta_tag})
    confound_df = pd.DataFrame(confound_rows)
    # merge against the independently-derived delta_input in item_df (any model; delta_input
    # is model-independent -- it's a property of the prompt design, not the response)
    di = item_df[["query_id", "variant", "stable_job_identity", "delta_input"]].drop_duplicates().copy()
    di["seed"] = di["variant"].str.replace("seed", "", regex=False).astype(int)
    di["stable_job_identity"] = di["stable_job_identity"].astype(str)
    confound_df["job_id"] = confound_df["job_id"].astype(str)
    merged = confound_df.merge(di, left_on=["query_id", "seed", "job_id"],
                                right_on=["query_id", "seed", "stable_job_identity"], how="inner")
    exact_equal = (merged["delta_tag"] == merged["delta_input"]).mean() * 100
    max_discrepancy = (merged["delta_tag"] - merged["delta_input"]).abs().max()
    spearman_tag_input, _ = scipy_stats.spearmanr(merged["delta_tag"], merged["delta_input"])
    pearson_tag_input, _ = scipy_stats.pearsonr(merged["delta_tag"], merged["delta_input"])
    merged.to_csv(POSTHOC_DIR / "job_order_tag_vs_input_confounding.csv", index=False)
    logger.info("delta_tag vs delta_input: Spearman=%.6f Pearson=%.6f exact_equality=%.4f%% max_abs_discrepancy=%s "
                "(n=%d rows)", spearman_tag_input, pearson_tag_input, exact_equal, max_discrepancy, len(merged))

    # ================================================================
    # Section 7-8: MR-to-MR displacement analysis (SOURCE-free)
    # ================================================================
    logger.info("=== Section 7-8: MR-to-MR displacement analysis ===")
    # Pivot item_df to get, per (model, query, job), the (mr_input_position, mr_output_rank)
    # for each of the 3 variants, keyed by seed.
    mrmr_item_rows = []
    for model_label in MODELS:
        mdf = item_df[item_df.model == model_label]
        piv_in = mdf.pivot_table(index=["query_id", "stable_job_identity"], columns="variant",
                                  values="mr_input_position", aggfunc="first")
        piv_out = mdf.pivot_table(index=["query_id", "stable_job_identity"], columns="variant",
                                   values="mr_output_rank", aggfunc="first")
        for a, b in SEED_PAIRS:
            va, vb = f"seed{a}", f"seed{b}"
            if va not in piv_in.columns or vb not in piv_in.columns:
                continue
            sub_in = piv_in[[va, vb]].dropna()
            sub_out = piv_out.loc[sub_in.index, [va, vb]].dropna()
            common_idx = sub_in.index.intersection(sub_out.index)
            for (q, job) in common_idx:
                in_a, in_b = piv_in.loc[(q, job), va], piv_in.loc[(q, job), vb]
                out_a, out_b = piv_out.loc[(q, job), va], piv_out.loc[(q, job), vb]
                mrmr_item_rows.append({
                    "model": model_label, "query_id": q, "pair": f"{va}_vs_{vb}",
                    "stable_job_identity": job,
                    "delta_input_AB": in_b - in_a, "delta_output_AB": out_b - out_a,
                })
    mrmr_item_df = pd.DataFrame(mrmr_item_rows)
    mrmr_item_df.to_csv(POSTHOC_DIR / "job_order_mr_to_mr_item_level.csv", index=False)
    logger.info("MR-to-MR item-level rows: %d", len(mrmr_item_df))

    mrmr_query_rows = []
    for model_label in MODELS:
        mdf = mrmr_item_df[mrmr_item_df.model == model_label]
        for q, qdf in mdf.groupby("query_id"):
            pair_rhos, pair_same, pair_opp, pair_nochg = [], [], [], []
            for pair, pdf in qdf.groupby("pair"):
                if len(pdf) < 3:
                    continue
                rho, _ = scipy_stats.spearmanr(pdf["delta_input_AB"], pdf["delta_output_AB"])
                pair_rhos.append(rho)
                moved = pdf[pdf["delta_input_AB"] != 0]
                if len(moved) > 0:
                    same = (np.sign(moved["delta_input_AB"]) == np.sign(moved["delta_output_AB"])) & (moved["delta_output_AB"] != 0)
                    opp = (np.sign(moved["delta_input_AB"]) != np.sign(moved["delta_output_AB"])) & (moved["delta_output_AB"] != 0)
                    nochg = moved["delta_output_AB"] == 0
                    pair_same.append(same.mean())
                    pair_opp.append(opp.mean())
                    pair_nochg.append(nochg.mean())
            if pair_rhos:
                mrmr_query_rows.append({
                    "model": model_label, "query_id": q, "n_valid_pairs": len(pair_rhos),
                    "mrmr_displacement_rho": float(np.mean(pair_rhos)),
                    "mrmr_concord_same": float(np.mean(pair_same)) if pair_same else float("nan"),
                    "mrmr_concord_opp": float(np.mean(pair_opp)) if pair_opp else float("nan"),
                    "mrmr_concord_nochg": float(np.mean(pair_nochg)) if pair_nochg else float("nan"),
                })
    mrmr_query_df = pd.DataFrame(mrmr_query_rows)
    mrmr_query_df.to_csv(POSTHOC_DIR / "job_order_mr_to_mr_query_level.csv", index=False)

    # ================================================================
    # Section 9: MR-only absolute-position analysis, recomputed independently
    # ================================================================
    logger.info("=== Section 9: MR-only absolute-position analysis (independent recomputation) ===")
    mr_abs_rows = []
    for model_label in MODELS:
        mdf = item_df[item_df.model == model_label]
        per_query = []
        for q, qdf in mdf.groupby("query_id"):
            rhos = []
            for variant, vdf in qdf.groupby("variant"):
                if len(vdf) < 3:
                    continue
                r, _ = scipy_stats.spearmanr(vdf["mr_input_position"], vdf["mr_output_rank"])
                rhos.append(r)
            if rhos:
                per_query.append(float(np.mean(rhos)))
        ci = bootstrap_mean_ci(per_query, n_resamples=N_RESAMPLES, seed=BOOT_SEED)
        mr_abs_rows.append({"model": model_label, "mr_abs_rho_mean": ci["estimate"],
                             "mr_abs_rho_ci_lower": ci["ci_lower"], "mr_abs_rho_ci_upper": ci["ci_upper"],
                             "n_queries": ci["n"]})
    mr_abs_df = pd.DataFrame(mr_abs_rows)
    mr_abs_df.to_csv(POSTHOC_DIR / "job_order_mr_absolute_position_reaudit.csv", index=False)
    logger.info("\n%s", mr_abs_df.to_string(index=False))

    # ================================================================
    # Section 10: MR-only within-job centered analysis
    # ================================================================
    logger.info("=== Section 10: MR-only within-job centered analysis ===")
    centered_rows = []
    for model_label in MODELS:
        mdf = item_df[item_df.model == model_label]
        recs = []
        for (q, job), gdf in mdf.groupby(["query_id", "stable_job_identity"]):
            if len(gdf) < 2:
                continue
            mean_in = gdf["mr_input_position"].mean()
            mean_out = gdf["mr_output_rank"].mean()
            for _, r in gdf.iterrows():
                recs.append({"query_id": q, "job_id": job,
                             "centered_input": r["mr_input_position"] - mean_in,
                             "centered_output": r["mr_output_rank"] - mean_out})
        cdf = pd.DataFrame(recs)
        if cdf.empty:
            centered_rows.append({"model": model_label, "n_points": 0, "n_query_job_groups": 0,
                                   "slope": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")})
            continue
        cdf["_xy"] = cdf["centered_input"] * cdf["centered_output"]
        cdf["_xx"] = cdf["centered_input"] * cdf["centered_input"]
        per_q = cdf.groupby("query_id")[["_xy", "_xx"]].sum()
        sum_xy_arr, sum_xx_arr = per_q["_xy"].values, per_q["_xx"].values
        n_q = len(per_q)
        overall_slope = float(sum_xy_arr.sum() / sum_xx_arr.sum()) if sum_xx_arr.sum() != 0 else float("nan")
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n_q, size=(N_RESAMPLES, n_q))
        boot_slopes = sum_xy_arr[idx].sum(axis=1) / sum_xx_arr[idx].sum(axis=1)
        boot_slopes = boot_slopes[np.isfinite(boot_slopes)]
        centered_rows.append({
            "model": model_label, "n_points": len(cdf),
            "n_query_job_groups": cdf.groupby(["query_id", "job_id"]).ngroups,
            "slope": overall_slope,
            "ci_lower": float(np.percentile(boot_slopes, 2.5)) if len(boot_slopes) else float("nan"),
            "ci_upper": float(np.percentile(boot_slopes, 97.5)) if len(boot_slopes) else float("nan"),
        })
        logger.info("%s MR-only centered slope: %.4f [%.4f, %.4f] (n_points=%d)",
                    model_label, centered_rows[-1]["slope"], centered_rows[-1]["ci_lower"],
                    centered_rows[-1]["ci_upper"], len(cdf))
    mr_only_centered_df = pd.DataFrame(centered_rows)
    mr_only_centered_df.to_csv(POSTHOC_DIR / "job_order_mr_only_within_job_centered.csv", index=False)

    # ================================================================
    # Section 8b: MR-to-MR model summary with exploratory test (own separate label)
    # ================================================================
    logger.info("=== MR-to-MR model-level summary ===")
    mrmr_summary_rows = []
    for model_label in MODELS:
        qdf = mrmr_query_df[mrmr_query_df.model == model_label]
        vals = qdf["mrmr_displacement_rho"].dropna().tolist()
        ci = bootstrap_mean_ci(vals, n_resamples=N_RESAMPLES, seed=BOOT_SEED)
        row = {"model": model_label, "mrmr_rho_mean": ci["estimate"], "mrmr_rho_median": float(np.median(vals)) if vals else float("nan"),
               "mrmr_rho_ci_lower": ci["ci_lower"], "mrmr_rho_ci_upper": ci["ci_upper"], "n_queries": ci["n"]}
        for col, prefix in [("mrmr_concord_same", "concord_same"), ("mrmr_concord_opp", "concord_opp"),
                             ("mrmr_concord_nochg", "concord_nochg")]:
            cv = qdf[col].dropna().tolist()
            cci = bootstrap_mean_ci(cv, n_resamples=N_RESAMPLES, seed=BOOT_SEED) if cv else {"estimate": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}
            row[f"{prefix}_mean"] = cci["estimate"]
            row[f"{prefix}_ci_lower"] = cci["ci_lower"]
            row[f"{prefix}_ci_upper"] = cci["ci_upper"]
        mrmr_summary_rows.append(row)
    mrmr_summary_df = pd.DataFrame(mrmr_summary_rows)
    mrmr_summary_df.to_csv(POSTHOC_DIR / "job_order_mr_to_mr_model_summary.csv", index=False)
    logger.info("\n%s", mrmr_summary_df[["model", "mrmr_rho_mean", "mrmr_rho_ci_lower", "mrmr_rho_ci_upper", "n_queries"]].to_string(index=False))

    # ================================================================
    # Section 15: top-5 sensitivity, MR-to-MR (stable job identity)
    # ================================================================
    logger.info("=== Section 15: top-5 sensitivity, MR-to-MR ===")
    top5_rows = []
    for model_label in MODELS:
        mdf = item_df[item_df.model == model_label]
        piv_in = mdf.pivot_table(index=["query_id", "stable_job_identity"], columns="variant", values="mr_input_position", aggfunc="first")
        piv_out = mdf.pivot_table(index=["query_id", "stable_job_identity"], columns="variant", values="mr_output_rank", aggfunc="first")
        recs = []
        for a, b in SEED_PAIRS:
            va, vb = f"seed{a}", f"seed{b}"
            if va not in piv_in.columns or vb not in piv_in.columns:
                continue
            sub = piv_in[[va, vb]].dropna()
            idx = sub.index
            in_a, in_b = piv_in.loc[idx, va], piv_in.loc[idx, vb]
            out_a, out_b = piv_out.loc[idx, va], piv_out.loc[idx, vb]
            delta_out = out_b - out_a
            into = (in_b <= 5) & (in_a > 5)
            outof = (in_a <= 5) & (in_b > 5)
            for label, mask in [("into_top5", into), ("out_of_top5", outof)]:
                for (q, job), d in delta_out[mask].items():
                    recs.append({"query_id": q, "movement": label, "delta_output_AB": d})
        rdf = pd.DataFrame(recs)
        for label in ["into_top5", "out_of_top5"]:
            sub = rdf[rdf.movement == label]
            if sub.empty:
                continue
            per_q = sub.groupby("query_id")["delta_output_AB"].mean()
            ci = bootstrap_mean_ci(per_q.tolist(), n_resamples=N_RESAMPLES, seed=BOOT_SEED)
            top5_rows.append({"model": model_label, "movement": label, "n_item_pairs": len(sub),
                               "n_queries": per_q.shape[0], "mean_delta_output": ci["estimate"],
                               "ci_lower": ci["ci_lower"], "ci_upper": ci["ci_upper"]})
    top5_mrmr_df = pd.DataFrame(top5_rows)
    top5_mrmr_df.to_csv(POSTHOC_DIR / "job_order_mr_to_mr_top5_sensitivity.csv", index=False)
    logger.info("\n%s", top5_mrmr_df.to_string(index=False))

    logger.info("=== DONE. All audit artifacts written under %s ===", POSTHOC_DIR)


if __name__ == "__main__":
    main()
