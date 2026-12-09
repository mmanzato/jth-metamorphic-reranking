#!/usr/bin/env python3
"""Cache-integrity audit for GPT-5.6 Luna's and Qwen3-14B's FINAL 500-query
analyses (post-hoc correction, prompted by the Gemma final pre-run finding, D37):
GPT and Qwen's final runs reused pilot-cached responses wherever
(model, strategy, query_id, condition, variant, replicate) already matched a
cached response, keyed only on request_id -- never independently re-verifying that
the cached response's stored prompt_hash matches the FINAL prompt file's hash for
that same (query, MR, variant). D18's no-op-transformation fix regenerated the
FINAL prompt set with corrected random permutations for the affected MRs; the
PILOT's prompt files were never regenerated. Where a pilot/final query overlap
combination's prompt content differs (as it did for exactly 8 Gemma cases), a
stale, pre-fix response could have silently entered GPT/Qwen's final analysis.

This script makes NO API calls and changes no methodology -- it only compares
already-written artifacts: each FINAL raw_response file's stored `prompt_hash`
against the CURRENT `artifacts/prompts/final/` file's `prompt_hash` for the same
(query_id, mr_name, variant), for every request that is actually part of the
frozen final 500-query design (SOURCE + up to 3 exact-repeat replicates + all
applicable MR conditions -- never MR_MONOTONICITY, which uses a different metric
family, but included here for completeness of the audit).

Usage:
    python scripts/22_audit_final_cache_integrity.py --model gpt56_luna
    python scripts/22_audit_final_cache_integrity.py --model qwen3_14b_mlx_4bit_constrained_v3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.utils.config import find_project_root, load_config
from jth_mr.utils.logging import get_logger

logger = get_logger("scripts.22_audit_final_cache_integrity")


def request_key(model_key: str, strategy: str, query_id: str, condition: str, variant: str, replicate: int) -> str:
    return f"{model_key}__{strategy}__{query_id}__{condition}__{variant}__rep{replicate}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="e.g. gpt56_luna or qwen3_14b_mlx_4bit_constrained_v3")
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    strategy = exp_cfg["reranking_strategy"]

    prompts_dir = root / paths_cfg["prompts_dir"] / "final"
    raw_dir = root / paths_cfg["raw_responses_dir"]
    audit_dir = root / "artifacts" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    # Build the FINAL design plan: exactly the same logic scripts/08 and scripts/10
    # use to decide which (query, condition, variant, replicate) combinations are
    # part of the frozen 500-query design.
    final_query_ids = json.load(open(root / "artifacts" / "manifests" / "sample_final_query_ids.json"))["query_ids"]
    final_query_ids = set(final_query_ids)

    import random
    n_repeat = exp_cfg["repeat_control"]["final_queries"]
    seed = exp_cfg["random_seed"]
    n_repeat = min(n_repeat, len(final_query_ids))
    repeat_control_ids = set(random.Random(seed).sample(sorted(final_query_ids), n_repeat))

    rows = []
    n_checked = 0
    n_stale = 0
    n_missing = 0

    for pf in sorted(prompts_dir.glob("*.json")):
        prompt = json.load(open(pf))
        qid = prompt["query_id"]
        if qid not in final_query_ids:
            continue
        mr_name = prompt.get("mr_name")
        variant = prompt.get("variant")
        condition = mr_name if mr_name else "source"
        variant_field = variant if variant else "source"
        final_prompt_hash = prompt["ranking_request"]["prompt_hash"]

        n_rep = n_repeat_for = 3 if (condition == "source" and qid in repeat_control_ids) else 1
        for replicate in range(1, n_rep + 1):
            key = request_key(args.model, strategy, qid, condition, variant_field, replicate)
            resp_path = raw_dir / f"{key}.json"
            if not resp_path.exists():
                n_missing += 1
                rows.append({
                    "model": args.model, "query_id": qid, "mr_name": condition, "variant": variant_field,
                    "replicate": replicate, "old_prompt_hash": None, "final_prompt_hash": final_prompt_hash,
                    "stale": "missing", "reason": "expected final response file does not exist on disk",
                })
                continue
            resp = json.load(open(resp_path))
            if resp.get("status") != "ok":
                # Not part of the "5414 valid final analysis" set at all -- not a
                # stale-cache question, just not used. Recorded for completeness.
                rows.append({
                    "model": args.model, "query_id": qid, "mr_name": condition, "variant": variant_field,
                    "replicate": replicate, "old_prompt_hash": resp.get("prompt_hash"),
                    "final_prompt_hash": final_prompt_hash, "stale": "not_ok_status",
                    "reason": f"response status={resp.get('status')!r}, not part of the 5414-valid final set",
                })
                continue
            n_checked += 1
            stored_hash = resp.get("prompt_hash")
            is_stale = stored_hash != final_prompt_hash
            if is_stale:
                n_stale += 1
            rows.append({
                "model": args.model, "query_id": qid, "mr_name": condition, "variant": variant_field,
                "replicate": replicate, "old_prompt_hash": stored_hash, "final_prompt_hash": final_prompt_hash,
                "stale": "yes" if is_stale else "no",
                "reason": ("prompt_hash mismatch -- stored response was generated from different prompt "
                           "content than the current final prompt file (likely a stale pilot-cache reuse "
                           "predating the D18 fix)") if is_stale else "",
            })

    df = pd.DataFrame(rows)
    out_path = audit_dir / f"final_{args.model}_stale_cache_audit.csv"
    df.to_csv(out_path, index=False)
    logger.info("Audit written to %s", out_path)
    logger.info("Checked (status=ok, part of final design): %d", n_checked)
    logger.info("STALE (prompt_hash mismatch): %d", n_stale)
    logger.info("Missing expected files: %d", n_missing)
    if n_stale:
        logger.info("Stale entries:\n%s", df[df.stale == "yes"][["query_id", "mr_name", "variant", "replicate"]].to_string(index=False))


if __name__ == "__main__":
    main()
