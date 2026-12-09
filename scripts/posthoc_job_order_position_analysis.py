#!/usr/bin/env python3
"""POST-HOC EXPLORATORY DIAGNOSTIC — NOT part of the frozen pipeline, the paper
blueprint, the 70-test robustness family, the 50-test effectiveness family, or any
per-model 7-test family.

Motivated directly by the already-frozen finding that MR_JOB_ORDER has the largest
observed excess RBO loss in all five models: this script asks whether that
degradation is accompanied by a directional association between a job's INPUT
presentation-position displacement (delta_input) and its OUTPUT rank displacement
(delta_output), using only already-existing SOURCE and MR_JOB_ORDER prompts/raw
responses. No LLM is called, no ranking is regenerated, no prompt/pool is modified.

See artifacts/reports/POSTHOC_JOB_ORDER_POSITION_ANALYSIS.md for the full report.

Usage:
    python scripts/posthoc_job_order_position_analysis.py
"""

from __future__ import annotations

import json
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

logger = get_logger("scripts.posthoc_job_order_position_analysis")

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
SEED_TO_VARIANT = {s: f"seed{s}" for s in SEEDS}
N_RESAMPLES = 10000
BOOT_SEED = 42


def bootstrap_generic_ci(query_ids: list, stat_fn, n_resamples: int = N_RESAMPLES, seed: int = BOOT_SEED) -> dict:
    """Query-level bootstrap CI for an arbitrary statistic. `stat_fn(sampled_query_ids)`
    must compute the statistic given a (possibly repeated) list of query ids.
    """
    uniq = list(query_ids)
    n = len(uniq)
    if n == 0:
        return {"estimate": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    estimate = stat_fn(uniq)
    boots = []
    for _ in range(n_resamples):
        sample = [uniq[i] for i in rng.integers(0, n, size=n)]
        v = stat_fn(sample)
        if v == v:  # not NaN
            boots.append(v)
    if not boots:
        return {"estimate": estimate, "ci_lower": float("nan"), "ci_upper": float("nan"), "n": n}
    lower = float(np.percentile(boots, 2.5))
    upper = float(np.percentile(boots, 97.5))
    return {"estimate": estimate, "ci_lower": lower, "ci_upper": upper, "n": n}


def main() -> None:
    # ================================================================
    # Stage 0: canonical population + target job map
    # ================================================================
    final_query_ids = sorted(set(json.load(open(ROOT / "artifacts" / "manifests" / "sample_final_query_ids.json"))["query_ids"]))
    assert len(final_query_ids) == 500

    pools = pd.read_parquet(ROOT / "artifacts" / "candidate_pools" / "candidate_pools.parquet")
    target_by_query = dict(zip(pools["query_id"], pools["target_job_id"]))

    # ================================================================
    # Stage 1: identity-mapping verification (model-independent, prompt-file based)
    # ================================================================
    logger.info("=== Stage 1: identity-mapping verification ===")
    identity_ok = {}  # (query_id, variant) -> True/False
    identity_issues = []
    src_tag2job = {}
    mr_tag2job = {}  # (query_id, seed) -> tag->job_id dict

    for q in final_query_ids:
        src_path = PROMPTS_DIR / f"{q}__source__source.json"
        if not src_path.exists():
            identity_issues.append({"query_id": q, "variant": "source", "reason": "source_prompt_missing"})
            continue
        src = json.load(open(src_path))
        t2j_src = src["tag_to_job_id"]
        if len(t2j_src) != 20 or len(set(t2j_src.values())) != 20:
            identity_issues.append({"query_id": q, "variant": "source", "reason": "source_tag_map_not_bijective"})
            continue
        src_tag2job[q] = t2j_src
        src_job_set = set(t2j_src.values())

        for s in SEEDS:
            mr_path = PROMPTS_DIR / f"{q}__MR_JOB_ORDER__seed{s}.json"
            if not mr_path.exists():
                identity_issues.append({"query_id": q, "variant": f"seed{s}", "reason": "mr_prompt_missing"})
                identity_ok[(q, s)] = False
                continue
            mr = json.load(open(mr_path))
            t2j_mr = mr["tag_to_job_id"]
            if len(t2j_mr) != 20 or len(set(t2j_mr.values())) != 20:
                identity_issues.append({"query_id": q, "variant": f"seed{s}", "reason": "mr_tag_map_not_bijective"})
                identity_ok[(q, s)] = False
                continue
            if set(t2j_mr.values()) != src_job_set:
                identity_issues.append({"query_id": q, "variant": f"seed{s}", "reason": "job_set_mismatch_vs_source"})
                identity_ok[(q, s)] = False
                continue
            mr_tag2job[(q, s)] = t2j_mr
            identity_ok[(q, s)] = True

    n_query_variant_pairs = len(final_query_ids) * len(SEEDS)
    n_identity_ok = sum(1 for v in identity_ok.values() if v)
    logger.info("Identity mapping: %d/%d (query, MR_JOB_ORDER seed) pairs unambiguous (bijective tag<->job_id, "
                "identical job SET vs SOURCE). %d issues logged.", n_identity_ok, n_query_variant_pairs, len(identity_issues))
    pd.DataFrame(identity_issues).to_csv(POSTHOC_DIR / "job_order_position_identity_issues.csv", index=False)

    # ================================================================
    # Stage 2: permutation audit (model-independent; design property, not a model result)
    # ================================================================
    logger.info("=== Stage 2: MR_JOB_ORDER permutation audit ===")
    perm_rows = []
    for q in final_query_ids:
        if q not in src_tag2job:
            continue
        job2tag_src = {job: tag for tag, job in src_tag2job[q].items()}
        for s in SEEDS:
            if not identity_ok.get((q, s), False):
                continue
            job2tag_mr = {job: tag for tag, job in mr_tag2job[(q, s)].items()}
            for job in src_tag2job[q].values():
                src_pos = int(job2tag_src[job][1:])
                mr_pos = int(job2tag_mr[job][1:])
                perm_rows.append({"query_id": q, "seed": s, "job_id": job,
                                   "source_input_position": src_pos, "mr_input_position": mr_pos,
                                   "delta_input": mr_pos - src_pos})
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(POSTHOC_DIR / "job_order_position_permutation_audit.csv", index=False)

    perm_summary = {
        "n_query_variant_job_rows": len(perm_df),
        "mean_abs_delta_input": perm_df["delta_input"].abs().mean(),
        "median_abs_delta_input": perm_df["delta_input"].abs().median(),
        "pct_moved_up": float((perm_df["delta_input"] < 0).mean() * 100),
        "pct_moved_down": float((perm_df["delta_input"] > 0).mean() * 100),
        "pct_unchanged": float((perm_df["delta_input"] == 0).mean() * 100),
    }
    by_seed_pos_bias = perm_df.groupby(["seed", "source_input_position"])["delta_input"].mean().reset_index()
    by_seed_pos_bias.to_csv(POSTHOC_DIR / "job_order_position_permutation_by_source_position.csv", index=False)
    logger.info("Permutation audit summary: %s", perm_summary)

    # ================================================================
    # Stage 3: per-model item-level extraction
    # ================================================================
    logger.info("=== Stage 3: per-model item-level extraction ===")
    item_rows = []
    exclusion_rows = []
    for model_label, model_key in MODELS.items():
        for q in final_query_ids:
            src_resp_path = RAW_DIR / f"{model_key}__listwise__{q}__source__source__rep1.json"
            if not src_resp_path.exists():
                exclusion_rows.append({"model": model_label, "query_id": q, "variant": "ALL", "reason": "source_response_missing"})
                continue
            src_resp = json.load(open(src_resp_path))
            if src_resp.get("status") != "ok" or not src_resp.get("ranking") or len(src_resp["ranking"]) != 20:
                exclusion_rows.append({"model": model_label, "query_id": q, "variant": "ALL", "reason": "source_response_invalid"})
                continue
            src_tag2rank = {tag: i + 1 for i, tag in enumerate(src_resp["ranking"])}
            if q not in src_tag2job:
                exclusion_rows.append({"model": model_label, "query_id": q, "variant": "ALL", "reason": "identity_mapping_failed_source"})
                continue
            job2tag_src = {job: tag for tag, job in src_tag2job[q].items()}

            for s in SEEDS:
                if not identity_ok.get((q, s), False):
                    exclusion_rows.append({"model": model_label, "query_id": q, "variant": f"seed{s}", "reason": "identity_mapping_failed_mr"})
                    continue
                mr_resp_path = RAW_DIR / f"{model_key}__listwise__{q}__MR_JOB_ORDER__seed{s}__rep1.json"
                if not mr_resp_path.exists():
                    exclusion_rows.append({"model": model_label, "query_id": q, "variant": f"seed{s}", "reason": "mr_response_missing"})
                    continue
                mr_resp = json.load(open(mr_resp_path))
                if mr_resp.get("status") != "ok" or not mr_resp.get("ranking") or len(mr_resp["ranking"]) != 20:
                    exclusion_rows.append({"model": model_label, "query_id": q, "variant": f"seed{s}", "reason": "mr_response_invalid"})
                    continue
                mr_tag2rank = {tag: i + 1 for i, tag in enumerate(mr_resp["ranking"])}
                job2tag_mr = {job: tag for tag, job in mr_tag2job[(q, s)].items()}
                target_job = target_by_query.get(q)

                for job in src_tag2job[q].values():
                    src_tag = job2tag_src[job]
                    mr_tag = job2tag_mr[job]
                    if src_tag not in src_tag2rank or mr_tag not in mr_tag2rank:
                        continue  # malformed ranking content (extra/duplicate/missing tag); skip this job only
                    source_input_position = int(src_tag[1:])
                    mr_input_position = int(mr_tag[1:])
                    source_output_rank = src_tag2rank[src_tag]
                    mr_output_rank = mr_tag2rank[mr_tag]
                    item_rows.append({
                        "model": model_label, "query_id": q, "variant": f"seed{s}",
                        "stable_job_identity": job, "is_target": job == target_job,
                        "source_input_position": source_input_position, "mr_input_position": mr_input_position,
                        "source_output_rank": source_output_rank, "mr_output_rank": mr_output_rank,
                        "delta_input": mr_input_position - source_input_position,
                        "delta_output": mr_output_rank - source_output_rank,
                    })
        logger.info("%s: item rows so far = %d", model_label, len(item_rows))

    item_df = pd.DataFrame(item_rows)
    item_df.to_csv(POSTHOC_DIR / "job_order_position_item_level.csv", index=False)
    exclusion_df = pd.DataFrame(exclusion_rows)
    exclusion_df.to_csv(POSTHOC_DIR / "job_order_position_exclusions.csv", index=False)
    logger.info("Item-level dataset: %d rows written.", len(item_df))
    logger.info("Exclusions: %d rows written. Reasons:\n%s", len(exclusion_df),
                exclusion_df["reason"].value_counts().to_string() if len(exclusion_df) else "none")

    valid_counts = item_df.groupby("model").apply(
        lambda g: pd.Series({
            "n_valid_queries": g["query_id"].nunique(),
            "n_valid_query_variant_pairs": g[["query_id", "variant"]].drop_duplicates().shape[0],
            "n_item_pairs": len(g),
        }), include_groups=False
    )
    logger.info("Valid sample accounting per model:\n%s", valid_counts.to_string())
    valid_counts.to_csv(POSTHOC_DIR / "job_order_position_valid_sample_accounting.csv")

    # ================================================================
    # Stage 4: per-query, per-model analyses
    # ================================================================
    logger.info("=== Stage 4: per-query analyses ===")
    query_rows = []

    for model_label, model_key in MODELS.items():
        model_items = item_df[item_df.model == model_label]
        if model_items.empty:
            continue
        for q, qdf in model_items.groupby("query_id"):
            row = {"model": model_label, "query_id": q, "n_valid_variants": qdf["variant"].nunique()}

            # --- Analysis A: SOURCE input position vs SOURCE output rank (one per query;
            # identical across variants since SOURCE doesn't change) ---
            first_variant = qdf.iloc[0]
            # recompute directly from the src response/prompt (independent of which MR variant)
            src_positions = qdf.drop_duplicates("stable_job_identity")["source_input_position"].tolist()
            src_ranks = qdf.drop_duplicates("stable_job_identity")["source_output_rank"].tolist()
            if len(set(src_positions)) >= 3:
                rho_a, _ = scipy_stats.spearmanr(src_positions, src_ranks)
                row["source_input_output_rho"] = rho_a
            else:
                row["source_input_output_rho"] = float("nan")

            # --- Analysis B, Primary displacement, Directional concordance: per variant then averaged ---
            b_rhos, disp_rhos, same_props, opp_props, nochg_props = [], [], [], [], []
            for variant, vdf in qdf.groupby("variant"):
                if len(vdf) < 3:
                    continue
                rho_b, _ = scipy_stats.spearmanr(vdf["mr_input_position"], vdf["mr_output_rank"])
                b_rhos.append(rho_b)
                rho_d, _ = scipy_stats.spearmanr(vdf["delta_input"], vdf["delta_output"])
                disp_rhos.append(rho_d)

                moved = vdf[vdf["delta_input"] != 0]
                n_moved = len(moved)
                if n_moved > 0:
                    same = (np.sign(moved["delta_input"]) == np.sign(moved["delta_output"])) & (moved["delta_output"] != 0)
                    opp = (np.sign(moved["delta_input"]) != np.sign(moved["delta_output"])) & (moved["delta_output"] != 0)
                    nochg = moved["delta_output"] == 0
                    same_props.append(same.mean())
                    opp_props.append(opp.mean())
                    nochg_props.append(nochg.mean())

            row["mr_input_output_rho"] = float(np.mean(b_rhos)) if b_rhos else float("nan")
            row["displacement_rho"] = float(np.mean(disp_rhos)) if disp_rhos else float("nan")
            row["concordance_same"] = float(np.mean(same_props)) if same_props else float("nan")
            row["concordance_opposite"] = float(np.mean(opp_props)) if opp_props else float("nan")
            row["concordance_no_change"] = float(np.mean(nochg_props)) if nochg_props else float("nan")

            # --- Target-job displacement (per query, averaged target delta across valid variants) ---
            tgt = qdf[qdf.is_target]
            if len(tgt) > 0:
                row["target_delta_input_mean"] = float(tgt["delta_input"].mean())
                row["target_delta_output_mean"] = float(tgt["delta_output"].mean())
                row["n_target_variants"] = len(tgt)
            else:
                row["target_delta_input_mean"] = float("nan")
                row["target_delta_output_mean"] = float("nan")
                row["n_target_variants"] = 0

            query_rows.append(row)

    query_df = pd.DataFrame(query_rows)
    query_df.to_csv(POSTHOC_DIR / "job_order_position_query_level.csv", index=False)
    logger.info("Query-level table: %d rows written.", len(query_df))

    # ================================================================
    # Stage 5: model-level summaries + exploratory 5-test family
    # ================================================================
    logger.info("=== Stage 5: model-level summaries ===")
    model_summary_rows = []
    raw_p_exploratory = []
    model_order = list(MODELS.keys())

    for model_label in model_order:
        qdf = query_df[query_df.model == model_label]
        row = {"model": model_label, "n_valid_queries": len(qdf)}

        for col, prefix in [("source_input_output_rho", "source_rho"),
                             ("mr_input_output_rho", "mr_rho"),
                             ("displacement_rho", "disp_rho"),
                             ("concordance_same", "concord_same"),
                             ("concordance_opposite", "concord_opp"),
                             ("concordance_no_change", "concord_nochg"),
                             ("target_delta_output_mean", "target_delta_out")]:
            vals = qdf[col].dropna().tolist()
            if vals:
                ci = bootstrap_mean_ci(vals, n_resamples=N_RESAMPLES, seed=BOOT_SEED)
                row[f"{prefix}_mean"] = ci["estimate"]
                row[f"{prefix}_median"] = float(np.median(vals))
                row[f"{prefix}_ci_lower"] = ci["ci_lower"]
                row[f"{prefix}_ci_upper"] = ci["ci_upper"]
                row[f"{prefix}_n"] = ci["n"]
            else:
                for suffix in ("_mean", "_median", "_ci_lower", "_ci_upper", "_n"):
                    row[f"{prefix}{suffix}"] = float("nan")

        # target-job Spearman rho: computed ACROSS queries (one pooled point per query:
        # mean target_delta_input vs mean target_delta_output), bootstrapped over queries
        tgt_df = qdf.dropna(subset=["target_delta_input_mean", "target_delta_output_mean"])
        tgt_df = tgt_df[tgt_df["n_target_variants"] > 0]
        if len(tgt_df) >= 5:
            x = tgt_df["target_delta_input_mean"].values
            y = tgt_df["target_delta_output_mean"].values
            qids = tgt_df["query_id"].tolist()
            xy_by_q = dict(zip(qids, zip(x, y)))

            def target_rho_stat(sample_qids):
                xs = [xy_by_q[qq][0] for qq in sample_qids]
                ys = [xy_by_q[qq][1] for qq in sample_qids]
                if len(set(xs)) < 3 or len(set(ys)) < 3:
                    return float("nan")
                r, _ = scipy_stats.spearmanr(xs, ys)
                return r

            tgt_ci = bootstrap_generic_ci(qids, target_rho_stat, n_resamples=N_RESAMPLES, seed=BOOT_SEED)
            row["target_rho_estimate"] = tgt_ci["estimate"]
            row["target_rho_ci_lower"] = tgt_ci["ci_lower"]
            row["target_rho_ci_upper"] = tgt_ci["ci_upper"]
            row["target_rho_n_queries"] = tgt_ci["n"]
        else:
            row["target_rho_estimate"] = float("nan")
            row["target_rho_ci_lower"] = float("nan")
            row["target_rho_ci_upper"] = float("nan")
            row["target_rho_n_queries"] = len(tgt_df)

        # exploratory five-test family: H0: query-level mean displacement rho == 0
        disp_vals = qdf["displacement_rho"].dropna().tolist()
        test = paired_permutation_test(disp_vals, [0.0] * len(disp_vals), n_permutations=N_RESAMPLES, seed=BOOT_SEED)
        row["exploratory_raw_p"] = test["p_value"]
        row["exploratory_raw_p_display"] = format_p_value(test["p_value"], test.get("n_permutations"))
        raw_p_exploratory.append(test["p_value"])

        model_summary_rows.append(row)

    fdr = benjamini_hochberg(raw_p_exploratory, alpha=0.05)
    for i, row in enumerate(model_summary_rows):
        row["exploratory_adjusted_p"] = fdr["adjusted_p_values"][i]
        row["exploratory_fdr_rejected"] = fdr["rejected"][i]

    model_summary_df = pd.DataFrame(model_summary_rows)
    model_summary_df.to_csv(POSTHOC_DIR / "job_order_position_model_summary.csv", index=False)
    logger.info("Model summary written. Exploratory 5-test family (displacement rho == 0):\n%s",
                model_summary_df[["model", "disp_rho_mean", "exploratory_raw_p_display",
                                   "exploratory_adjusted_p", "exploratory_fdr_rejected"]].to_string(index=False))

    # ================================================================
    # Stage 6: movement-magnitude bins (dose-response)
    # ================================================================
    logger.info("=== Stage 6: movement-magnitude bins ===")
    bins = [(1, 4), (5, 9), (10, 14), (15, 19)]
    bin_rows = []
    for model_label in model_order:
        mdf = item_df[item_df.model == model_label]
        for lo, hi in bins:
            for direction, cond in [("earlier", mdf["delta_input"] < 0), ("later", mdf["delta_input"] > 0)]:
                sub = mdf[cond & (mdf["delta_input"].abs() >= lo) & (mdf["delta_input"].abs() <= hi)]
                if sub.empty:
                    continue
                per_query_mean = sub.groupby("query_id")["delta_output"].mean()
                ci = bootstrap_mean_ci(per_query_mean.tolist(), n_resamples=N_RESAMPLES, seed=BOOT_SEED)
                bin_rows.append({
                    "model": model_label, "bin": f"{lo}-{hi}", "direction": direction,
                    "n_item_pairs": len(sub), "n_queries": per_query_mean.shape[0],
                    "mean_delta_output": ci["estimate"], "median_delta_output": float(sub["delta_output"].median()),
                    "ci_lower": ci["ci_lower"], "ci_upper": ci["ci_upper"],
                })
    bin_df = pd.DataFrame(bin_rows)
    bin_df.to_csv(POSTHOC_DIR / "job_order_position_magnitude_bins.csv", index=False)

    # ================================================================
    # Stage 7: top-5 sensitivity
    # ================================================================
    logger.info("=== Stage 7: top-5 sensitivity ===")
    top5_rows = []
    for model_label in model_order:
        mdf = item_df[item_df.model == model_label]
        into = mdf[(mdf["mr_input_position"] <= 5) & (mdf["source_input_position"] > 5)]
        outof = mdf[(mdf["source_input_position"] <= 5) & (mdf["mr_input_position"] > 5)]
        for label, sub in [("into_top5", into), ("out_of_top5", outof)]:
            if sub.empty:
                continue
            per_query_mean = sub.groupby("query_id")["delta_output"].mean()
            ci = bootstrap_mean_ci(per_query_mean.tolist(), n_resamples=N_RESAMPLES, seed=BOOT_SEED)
            top5_rows.append({"model": model_label, "movement": label, "n_item_pairs": len(sub),
                               "n_queries": per_query_mean.shape[0], "mean_delta_output": ci["estimate"],
                               "median_delta_output": float(sub["delta_output"].median()),
                               "ci_lower": ci["ci_lower"], "ci_upper": ci["ci_upper"]})
    top5_df = pd.DataFrame(top5_rows)
    top5_df.to_csv(POSTHOC_DIR / "job_order_position_top5_sensitivity.csv", index=False)

    # ================================================================
    # Stage 8: optional within-job centered check
    # ================================================================
    logger.info("=== Stage 8: within-job centered check ===")
    centered_rows = []
    for model_label, model_key in MODELS.items():
        recs = []
        for q in final_query_ids:
            src_resp_path = RAW_DIR / f"{model_key}__listwise__{q}__source__source__rep1.json"
            if not src_resp_path.exists() or q not in src_tag2job:
                continue
            src_resp = json.load(open(src_resp_path))
            if src_resp.get("status") != "ok" or not src_resp.get("ranking") or len(src_resp["ranking"]) != 20:
                continue
            src_tag2rank = {tag: i + 1 for i, tag in enumerate(src_resp["ranking"])}
            job2tag_src = {job: tag for tag, job in src_tag2job[q].items()}
            presentations = {}  # job_id -> list of (input_pos, output_rank)
            for job in src_tag2job[q].values():
                tag = job2tag_src[job]
                if tag in src_tag2rank:
                    presentations.setdefault(job, []).append((int(tag[1:]), src_tag2rank[tag]))
            for s in SEEDS:
                if not identity_ok.get((q, s), False):
                    continue
                mr_resp_path = RAW_DIR / f"{model_key}__listwise__{q}__MR_JOB_ORDER__seed{s}__rep1.json"
                if not mr_resp_path.exists():
                    continue
                mr_resp = json.load(open(mr_resp_path))
                if mr_resp.get("status") != "ok" or not mr_resp.get("ranking") or len(mr_resp["ranking"]) != 20:
                    continue
                mr_tag2rank = {tag: i + 1 for i, tag in enumerate(mr_resp["ranking"])}
                job2tag_mr = {job: tag for tag, job in mr_tag2job[(q, s)].items()}
                for job in src_tag2job[q].values():
                    tag = job2tag_mr[job]
                    if tag in mr_tag2rank:
                        presentations.setdefault(job, []).append((int(tag[1:]), mr_tag2rank[tag]))
            for job, plist in presentations.items():
                if len(plist) < 2:
                    continue
                arr = np.array(plist, dtype=float)
                mean_pos, mean_rank = arr[:, 0].mean(), arr[:, 1].mean()
                for pos, rank in plist:
                    recs.append({"query_id": q, "job_id": job,
                                 "centered_input": pos - mean_pos, "centered_output": rank - mean_rank})
        cdf = pd.DataFrame(recs)
        if cdf.empty or cdf["centered_input"].abs().sum() == 0:
            centered_rows.append({"model": model_label, "n_query_job_groups": 0, "n_points": 0,
                                   "slope": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")})
            continue

        # Vectorized query-level bootstrap: slope = sum(xy)/sum(xx) is additive over
        # points, so precompute per-query sum(x*y) and sum(x*x) once, then a bootstrap
        # resample of queries (with repetition) just sums the precomputed per-query
        # totals at the sampled indices -- no per-resample DataFrame concat needed.
        cdf["_xy"] = cdf["centered_input"] * cdf["centered_output"]
        cdf["_xx"] = cdf["centered_input"] * cdf["centered_input"]
        per_q = cdf.groupby("query_id")[["_xy", "_xx"]].sum()
        sum_xy_arr = per_q["_xy"].values
        sum_xx_arr = per_q["_xx"].values
        n_q = len(per_q)

        overall_slope = float(sum_xy_arr.sum() / sum_xx_arr.sum()) if sum_xx_arr.sum() != 0 else float("nan")
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n_q, size=(N_RESAMPLES, n_q))
        boot_slopes = sum_xy_arr[idx].sum(axis=1) / sum_xx_arr[idx].sum(axis=1)
        boot_slopes = boot_slopes[np.isfinite(boot_slopes)]
        slope_ci = {
            "estimate": overall_slope,
            "ci_lower": float(np.percentile(boot_slopes, 2.5)) if len(boot_slopes) else float("nan"),
            "ci_upper": float(np.percentile(boot_slopes, 97.5)) if len(boot_slopes) else float("nan"),
        }
        centered_rows.append({"model": model_label,
                               "n_query_job_groups": cdf.groupby(["query_id", "job_id"]).ngroups,
                               "n_points": len(cdf), "slope": slope_ci["estimate"],
                               "ci_lower": slope_ci["ci_lower"], "ci_upper": slope_ci["ci_upper"]})
        logger.info("%s within-job centered slope: %.4f [%.4f, %.4f] (n_points=%d)",
                    model_label, slope_ci["estimate"], slope_ci["ci_lower"], slope_ci["ci_upper"], len(cdf))

    centered_df = pd.DataFrame(centered_rows)
    centered_df.to_csv(POSTHOC_DIR / "job_order_position_within_job_centered.csv", index=False)

    logger.info("=== DONE. All artifacts written under %s ===", POSTHOC_DIR)


if __name__ == "__main__":
    main()
