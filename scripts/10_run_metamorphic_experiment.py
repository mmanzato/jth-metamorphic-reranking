#!/usr/bin/env python3
"""Run every metamorphic condition (all invariance MRs + monotonicity) against one LLM
model (Phase 15-18 execution). Mirrors scripts/08_run_source_condition.py's safety
contract exactly: cost estimate printed before sending, --dry-run,
--max-requests/--max-cost-usd caps, and per-request resumability.

Usage:
    python scripts/10_run_metamorphic_experiment.py --which pilot --model gpt56_luna --dry-run
    python scripts/10_run_metamorphic_experiment.py --which pilot --model dummy
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jth_mr.llm.registry import resolve_model  # noqa: E402
from jth_mr.llm.safety import PaidApiNotAuthorizedError, require_paid_api_authorization  # noqa: E402
from jth_mr.llm.schemas import RankingRequest  # noqa: E402
from jth_mr.utils.atomic_io import atomic_write_json, is_valid_json_file  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.manifests import ManifestWriter, new_run_id  # noqa: E402
from jth_mr.utils.token_estimate import estimate_output_tokens_for_ranking, estimate_tokens  # noqa: E402

logger = get_logger("scripts.10_run_metamorphic_experiment")


def load_mr_prompts(prompts_dir: Path) -> list[dict]:
    items = []
    for f in sorted(prompts_dir.glob("*.json")):
        if "__source__source" in f.name:
            continue
        with f.open(encoding="utf-8") as fh:
            items.append(json.load(fh))
    return items


def request_key(model_key: str, strategy: str, query_id: str, condition: str, variant: str, replicate: int = 1) -> str:
    return f"{model_key}__{strategy}__{query_id}__{condition}__{variant}__rep{replicate}"


def already_done(raw_responses_dir: Path, key: str, expected_prompt_hash: str) -> bool:
    """See scripts/08_run_source_condition.py's already_done() docstring (identical
    logic, byte-for-byte, D42/D-series cache-integrity correction) -- kept as a
    separate copy rather than imported since these two scripts have never shared
    code, matching the existing request_key()/estimate_tokens() duplication
    pattern already present in this file.
    """
    path = raw_responses_dir / f"{key}.json"
    if not path.exists():
        return False
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        # D51: "invalid_ranking" is a final outcome (D46: excluded, never regenerated --
        # re-sampling until valid would bias stochastic models); only transport
        # "error" responses are retried on a resumed run.
        if data.get("status") not in ("ok", "invalid_ranking"):
            return False
        if data.get("prompt_hash") != expected_prompt_hash:
            return False
        # D51: also require a complete ranking file (crash between the two writes).
        rankings_dir = raw_responses_dir.parent / raw_responses_dir.name.replace("raw_responses", "rankings", 1)
        return is_valid_json_file(rankings_dir / f"{key}.json")
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["pilot", "final", "revision", "djinni", "poolsize"], required=True,
                         help="'revision' (D48): JBCS-revision prompts from scripts/26; responses go to "
                              "separate raw_responses_revision/ and rankings_revision/ directories.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-paid-api", action="store_true",
                         help="Required to actually call a billed external provider. See scripts/"
                              "08_run_source_condition.py --allow-paid-api (D22).")
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--max-cost-usd", type=float, default=None)
    parser.add_argument("--limit-queries", type=int, default=None,
                         help="Smoke-test knob: only process the first N query_ids "
                              "(deterministic, sorted) instead of the whole sample.")
    parser.add_argument("--only-queries", type=str, default=None,
                         help="Technical-validation knob (D30): comma-separated explicit query_id "
                              "list (e.g. 'q_5294') to process instead of the whole sample -- unlike "
                              "--limit-queries, targets specific IDs rather than the first N sorted.")
    parser.add_argument("--only-mrs", type=str, default=None,
                         help="D48 (E3): comma-separated mr_name list to process (e.g. "
                              "'MR_JOB_ORDER,MR_SERIALIZATION'); default: every MR prompt.")
    parser.add_argument("--only-queries-file", type=str, default=None,
                         help="D48: JSON file with a 'query_ids' list (e.g. the PSC subset or the "
                              "primary repeat-control set) to restrict processing to.")
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    models_cfg = load_config("models", root)

    model_config, provider = resolve_model(models_cfg, args.model)
    strategy = exp_cfg["reranking_strategy"]

    prompts_dir = root / paths_cfg["prompts_dir"] / args.which
    prompts = load_mr_prompts(prompts_dir)
    if not prompts:
        logger.error("No metamorphic prompts found under %s. Run scripts/07_generate_prompts.py first.", prompts_dir)
        sys.exit(1)

    if args.limit_queries is not None:
        keep_ids = set(sorted(set(p["query_id"] for p in prompts))[:args.limit_queries])
        prompts = [p for p in prompts if p["query_id"] in keep_ids]
        logger.info("--limit-queries=%d: restricted to %d queries: %s",
                    args.limit_queries, len(keep_ids), sorted(keep_ids))
    if args.only_queries is not None:
        keep_ids = {q.strip() for q in args.only_queries.split(",") if q.strip()}
        prompts = [p for p in prompts if p["query_id"] in keep_ids]
        logger.info("--only-queries=%s: restricted to %d queries: %s",
                    args.only_queries, len(prompts), sorted(keep_ids))

    if args.only_mrs is not None:
        keep_mrs = {m.strip() for m in args.only_mrs.split(",") if m.strip()}
        prompts = [p for p in prompts if p["mr_name"] in keep_mrs]
        logger.info("--only-mrs=%s: restricted to %d prompts.", sorted(keep_mrs), len(prompts))
    if args.only_queries_file is not None:
        with open(args.only_queries_file, encoding="utf-8") as fh:
            keep_ids = set(json.load(fh)["query_ids"])
        prompts = [p for p in prompts if p["query_id"] in keep_ids]
        logger.info("--only-queries-file: restricted to %d prompts over %d queries.", len(prompts), len(keep_ids))

    suffix = "" if args.which in ("pilot", "final") else f"_{args.which}"
    raw_responses_dir = root / (paths_cfg["raw_responses_dir"] + suffix)
    raw_responses_dir.mkdir(parents=True, exist_ok=True)
    rankings_dir = root / (paths_cfg["rankings_dir"] + suffix)
    rankings_dir.mkdir(parents=True, exist_ok=True)

    plan = []
    for p in prompts:
        key = request_key(args.model, strategy, p["query_id"], p["mr_name"], p["variant"])
        if already_done(raw_responses_dir, key, p["ranking_request"]["prompt_hash"]):
            continue
        plan.append((key, p))

    n_requests = len(plan)
    est_input = sum(estimate_tokens(p["ranking_request"]["rendered_prompt"]) for _, p in plan)
    est_output = sum(estimate_output_tokens_for_ranking(len(p["ranking_request"]["expected_tags"])) for _, p in plan)
    pricing = model_config.pricing_usd_per_million_tokens
    est_cost = None
    if pricing.get("input") is not None and pricing.get("output") is not None:
        est_cost = est_input / 1e6 * pricing["input"] + est_output / 1e6 * pricing["output"]

    logger.info("=" * 70)
    logger.info("COST ESTIMATE for model='%s' sample='%s' strategy='%s' (metamorphic conditions)",
                args.model, args.which, strategy)
    logger.info("  Total MR prompts:            %d", len(prompts))
    logger.info("  Requests already completed:  %d", len(prompts) - n_requests)
    logger.info("  Requests to send now:        %d", n_requests)
    logger.info("  Estimated input tokens:      %d", est_input)
    logger.info("  Estimated output tokens:     %d", est_output)
    logger.info("  Estimated cost (USD):        %s", f"{est_cost:.4f}" if est_cost is not None else "UNKNOWN")
    logger.info("=" * 70)

    if n_requests == 0:
        logger.info("Nothing to do -- all requests already completed.")
        return
    if args.dry_run:
        logger.info("--dry-run: stopping before sending any request.")
        return
    try:
        require_paid_api_authorization(model_config.provider, args.allow_paid_api)
    except PaidApiNotAuthorizedError as exc:
        logger.error(str(exc))
        sys.exit(1)
    if args.max_requests is not None and n_requests > args.max_requests:
        logger.error("Planned %d requests exceeds --max-requests=%d. Aborting.", n_requests, args.max_requests)
        sys.exit(1)
    if args.max_cost_usd is not None and est_cost is not None and est_cost > args.max_cost_usd:
        logger.error("Estimated cost $%.4f exceeds --max-cost-usd=%.4f. Aborting.", est_cost, args.max_cost_usd)
        sys.exit(1)
    if args.max_cost_usd is not None and est_cost is None:
        logger.error("Cannot verify --max-cost-usd cap: pricing not set for '%s'.", args.model)
        sys.exit(1)

    run_id = new_run_id("metamorphic")
    mw = ManifestWriter(run_id, "run_metamorphic_experiment", root / paths_cfg["manifests_dir"], root, root / paths_cfg["vendor_jth_dir"])
    mw.mark_start()
    mw.update({"model_key": args.model, "model_id": model_config.model_id, "provider": model_config.provider,
               "which": args.which, "strategy": strategy, "n_requests_planned": n_requests,
               "estimated_input_tokens": est_input, "estimated_output_tokens": est_output,
               "estimated_cost_usd": est_cost})

    max_workers = exp_cfg["api_safety"]["max_concurrency"]
    running_cost = 0.0
    n_ok, n_invalid, n_error = 0, 0, 0

    def _execute(item):
        key, p = item
        req_dict = dict(p["ranking_request"])
        req_dict["request_id"] = key
        ranking_request = RankingRequest(**req_dict)
        response = provider.rank(ranking_request, model_config)
        return key, p, response

    start_time = time.monotonic()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_execute, item) for item in plan]
        for i, fut in enumerate(as_completed(futures), start=1):
            key, p, response = fut.result()

            # D51: ranking FIRST, raw response LAST (commit marker), both atomic.
            tag_to_job_id = p["tag_to_job_id"]
            ranked_job_ids = [tag_to_job_id[t] for t in response.ranking] if response.status == "ok" else []
            atomic_write_json(rankings_dir / f"{key}.json", {
                "request_id": key, "query_id": p["query_id"], "model_key": args.model,
                "strategy": strategy, "condition": p["mr_name"], "variant": p["variant"],
                "replicate": 1, "ranked_job_ids": ranked_job_ids, "status": response.status,
                "extra": p.get("extra", {}),
            }, indent=2)
            atomic_write_json(raw_responses_dir / f"{key}.json", response.model_dump(), indent=2, default=str)

            if response.status == "ok":
                n_ok += 1
            elif response.status == "invalid_ranking":
                n_invalid += 1
            else:
                n_error += 1
            if response.estimated_cost_usd:
                running_cost += response.estimated_cost_usd

            if i % 20 == 0 or i == n_requests:
                logger.info("Progress: %d/%d (ok=%d invalid=%d error=%d, running cost=$%.4f)",
                            i, n_requests, n_ok, n_invalid, n_error, running_cost)

            if args.max_cost_usd is not None and running_cost > args.max_cost_usd:
                logger.error("Running cost $%.4f exceeded --max-cost-usd=%.4f mid-run. Stopping.",
                             running_cost, args.max_cost_usd)
                break

    elapsed = time.monotonic() - start_time
    mw.update({"n_ok": n_ok, "n_invalid": n_invalid, "n_error": n_error, "actual_cost_usd": running_cost,
               "elapsed_seconds": elapsed})
    mw.mark_end()
    manifest_path = mw.write()
    logger.info("Done in %.1fs. ok=%d invalid=%d error=%d actual_cost=$%.4f", elapsed, n_ok, n_invalid, n_error, running_cost)
    logger.info("Manifest written to %s", manifest_path)


if __name__ == "__main__":
    main()
