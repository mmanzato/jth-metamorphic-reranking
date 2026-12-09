#!/usr/bin/env python3
"""Audit script (not part of the frozen scientific pipeline): diagnoses why
scripts/20/21/23/24's `official_repeat_control_ids()` reproduces a DIFFERENT
primary n=100 repeat-control subset for a model whose effectiveness table has
fewer than 500 rows (i.e. any model with >=1 invalid SOURCE response), and
traces the resulting query-level exclusions for two MRs. Read-only: makes no
API calls, writes no scientific artifact, changes no existing table.

Usage:
    python scripts/25_audit_repeat_control_ids.py
"""

from __future__ import annotations

import glob
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.utils.config import find_project_root, load_config

root = find_project_root()
paths_cfg = load_config("paths", root)
exp_cfg = load_config("experiment", root)
seed = exp_cfg["random_seed"]
n_repeat = exp_cfg["repeat_control"]["final_queries"]

tables_dir = root / paths_cfg["tables_dir"]
raw_dir = root / paths_cfg["raw_responses_dir"]
audit_dir = root / "artifacts" / "audit"
audit_dir.mkdir(parents=True, exist_ok=True)

MODELS = {
    "GPT": "gpt56_luna", "Qwen": "qwen3_14b_mlx_4bit_constrained_v3",
    "Gemma": "gemma3_12b_mlx_4bit_final", "GPTOSS": "gpt_oss_20b_mlx_final",
    "Gemini": "gemini_3_8_flash_final",
}


def official_repeat_control_ids(all_query_ids, n_repeat, seed):
    n_repeat = min(n_repeat, len(all_query_ids))
    rng = random.Random(seed)
    return set(rng.sample(sorted(all_query_ids), n_repeat))


def actual_rep2_ids(model_key: str) -> set[str]:
    files = glob.glob(str(raw_dir / f"{model_key}__listwise__*__source__source__rep2.json"))
    ids = set()
    for f in files:
        m = re.search(r"listwise__(q_\d+)__source__source__rep2", f)
        if m:
            ids.add(m.group(1))
    return ids


def main() -> None:
    true_500 = json.load(open(root / "artifacts" / "manifests" / "sample_final_query_ids.json"))["query_ids"]
    true_500 = sorted(set(true_500))

    eff = {k: pd.read_csv(tables_dir / f"final_{v}_effectiveness.csv") for k, v in MODELS.items()}
    rob = {k: pd.read_csv(tables_dir / f"final_{v}_robustness_query_level.csv") for k, v in MODELS.items()}
    repeat_ql = {k: pd.read_csv(tables_dir / f"final_{v}_repeat_control_query_level.csv") for k, v in MODELS.items()}

    # ================================================================
    # 1A -- exact primary repeat-control ID sets per model
    # ================================================================
    print("=== 1A: primary repeat-control ID sets ===")
    canonical_100 = official_repeat_control_ids(true_500, n_repeat, seed)
    print(f"Canonical (from full frozen 500-query population): n={len(canonical_100)}")

    analysis_derived = {}   # what scripts/20/21/23/24 actually compute (BUGGY for Gemini)
    actual_generated = {}   # ground truth: which queries actually got rep2 requests sent
    for k, v in MODELS.items():
        all_qids = sorted(set(eff[k]["query_id"]))
        analysis_derived[k] = official_repeat_control_ids(all_qids, n_repeat, seed)
        actual_generated[k] = actual_rep2_ids(v)
        print(f"{k}: eff-table population n={len(all_qids)} | "
              f"analysis-derived repeat_ids n={len(analysis_derived[k])} | "
              f"actual rep2-file-based n={len(actual_generated[k])} | "
              f"analysis_derived==actual_generated: {analysis_derived[k] == actual_generated[k]} | "
              f"canonical==actual_generated: {canonical_100 == actual_generated[k] if len(actual_generated[k])==100 else 'N/A (model has >100 physical repeats, see sensitivity design)'}")

    rows = []
    import itertools
    for a, b in itertools.combinations(MODELS.keys(), 2):
        rows.append({
            "model_a": a, "model_b": b,
            "analysis_derived_size_a": len(analysis_derived[a]), "analysis_derived_size_b": len(analysis_derived[b]),
            "analysis_derived_intersection": len(analysis_derived[a] & analysis_derived[b]),
            "analysis_derived_diff_a_minus_b": len(analysis_derived[a] - analysis_derived[b]),
            "analysis_derived_diff_b_minus_a": len(analysis_derived[b] - analysis_derived[a]),
            "actual_generated_intersection": len(actual_generated[a] & actual_generated[b]),
        })
    pairwise_df = pd.DataFrame(rows)
    pairwise_path = audit_dir / "final_repeat_control_id_pairwise_comparison.csv"
    pairwise_df.to_csv(pairwise_path, index=False)
    print(f"\nPairwise comparison written to {pairwise_path}")
    print(pairwise_df.to_string(index=False))

    # ================================================================
    # 1B -- trace for MR_JOB_ORDER and MR_MISSING_REPRESENTATION
    # (using GPT as the representative comparison partner -- identical for
    # every other non-Gemini partner since the bottleneck is entirely on
    # Gemini's analysis_derived set, verified separately in the 70-test CSV)
    # ================================================================
    for mr in ["MR_JOB_ORDER", "MR_MISSING_REPRESENTATION"]:
        trace_rows = []
        for q in sorted(canonical_100):
            row = {"query_id": q}
            for k in MODELS:
                in_analysis_repeat_set = q in analysis_derived[k]
                has_valid_repeat = q in set(repeat_ql[k]["query_id"])
                mr_valid = q in set(rob[k][rob[k].mr_name == mr]["query_id"])
                has_source = q in set(eff[k]["query_id"])
                row[f"{k}_in_analysis_repeat_set"] = in_analysis_repeat_set
                row[f"{k}_has_valid_repeat_estimate"] = has_valid_repeat
                row[f"{k}_mr_valid"] = mr_valid
                row[f"{k}_has_valid_source"] = has_source
                included = in_analysis_repeat_set and has_valid_repeat and mr_valid
                row[f"{k}_included_in_delta"] = included
                if included:
                    reason = "included"
                elif not has_source:
                    reason = "missing_SOURCE"
                elif not in_analysis_repeat_set:
                    reason = "not_in_model_analysis_repeat_set (RNG-reproduction artifact)"
                elif not has_valid_repeat:
                    reason = "no_valid_repeat_estimate"
                elif not mr_valid:
                    reason = "MR_not_applicable_or_invalid_MR_ranking"
                else:
                    reason = "other"
                row[f"{k}_exclusion_reason"] = reason
            row["included_in_GPT_vs_Gemini_pair"] = row["GPT_included_in_delta"] and row["Gemini_included_in_delta"]
            trace_rows.append(row)
        trace_df = pd.DataFrame(trace_rows)
        out_path = audit_dir / f"final_trace_{mr.lower()}_gemini.csv"
        trace_df.to_csv(out_path, index=False)
        n_included_pair = int(trace_df["included_in_GPT_vs_Gemini_pair"].sum())
        print(f"\n=== 1B trace for {mr}: written to {out_path} ===")
        print(f"n rows (canonical 100) = {len(trace_df)}; "
              f"GPT_vs_Gemini included = {n_included_pair} "
              f"(reported in 70-test table: see final_x8_five_model_pairwise_excess_loss_diff_70tests.csv)")
        print("Gemini exclusion reason counts:")
        print(trace_df["Gemini_exclusion_reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
