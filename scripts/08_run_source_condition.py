#!/usr/bin/env python3
"""Run the SOURCE condition (+ exact-repeat control replicates) against one LLM model
(Phase 12-13, Phase 17).

Before sending anything, prints the number of requests and estimated input/output
tokens and monetary cost. Refuses to proceed past --max-requests / --max-cost-usd.
Resumable: a request already completed successfully (same model, strategy, query_id,
condition, variant, replicate) is never re-sent.

Usage:
    # Always inspect the plan first:
    python scripts/08_run_source_condition.py --which pilot --model gpt56_luna --dry-run

    # Free, no-network smoke test of the whole pipeline:
    python scripts/08_run_source_condition.py --which pilot --model dummy

    # Real paid run (after explicit authorization):
    python scripts/08_run_source_condition.py --which pilot --model gpt56_luna \\
        --max-requests 200 --max-cost-usd 5.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.llm.registry import resolve_model  # noqa: E402
from jth_mr.llm.safety import PaidApiNotAuthorizedError, require_paid_api_authorization  # noqa: E402
from jth_mr.llm.schemas import RankingRequest  # noqa: E402
from jth_mr.utils.atomic_io import atomic_write_json, is_valid_json_file  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.manifests import ManifestWriter, new_run_id  # noqa: E402
from jth_mr.utils.token_estimate import estimate_output_tokens_for_ranking, estimate_tokens  # noqa: E402

logger = get_logger("scripts.08_run_source_condition")


def load_source_prompts(prompts_dir: Path) -> list[dict]:
    items = []
    for f in sorted(prompts_dir.glob("*__source__source.json")):
        with f.open(encoding="utf-8") as fh:
            items.append(json.load(fh))
    return items


def determine_repeat_control_queries(query_ids: list[str], n_repeat: int, seed: int) -> set[str]:
    import random
    n_repeat = min(n_repeat, len(query_ids))
    rng = random.Random(seed)
    return set(rng.sample(sorted(query_ids), n_repeat))


def request_key(model_key: str, strategy: str, query_id: str, condition: str, variant: str, replicate: int) -> str:
    return f"{model_key}__{strategy}__{query_id}__{condition}__{variant}__rep{replicate}"


def already_done(raw_responses_dir: Path, key: str, expected_prompt_hash: str) -> bool:
    """A cached response is only reusable if BOTH its status is "ok" AND its stored
    prompt_hash matches the prompt currently being requested for this exact
    request_id (D42/D-series cache-integrity correction). request_id alone
    (model_key/strategy/query_id/condition/variant/replicate) is not sufficient:
    two prompt files can share an identical request_id across a pilot/final (or any
    other) boundary while differing in actual rendered content -- exactly the class
    of bug found in the GPT-5.6 Luna/Qwen3-14B final cache-integrity audit (8 stale
    responses per model, prompted by the same finding during Gemma 3's final
    pre-run check, D37). A status="ok" response whose prompt_hash does not match is
    treated exactly like a missing response: NOT reusable, regenerated fresh, never
    silently accepted.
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
    parser.add_argument("--which", choices=["pilot", "final", "djinni", "poolsize"], required=True,
                         help="'djinni' (D49): Djinni sensitivity replication; responses go to separate "
                              "raw_responses_djinni/ and rankings_djinni/ directories.")
    parser.add_argument("--model", required=True, help="Model key from configs/models.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Only print the cost estimate; send nothing.")
    parser.add_argument("--allow-paid-api", action="store_true",
                         help="Required to actually call a billed external provider (e.g. openai, anthropic). "
                              "DummyProvider and local providers (ollama, mlx) never need this. Without it, "
                              "the script prints the cost estimate and then refuses to send anything (D22).")
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--max-cost-usd", type=float, default=None)
    parser.add_argument("--no-repeat-control", action="store_true", help="Skip exact-repeat replicates.")
    parser.add_argument("--repeat-control-n", type=int, default=None,
                         help="D48 (JBCS revision, E1): override the number of repeat-control queries "
                              "(default: configs/experiment.yaml repeat_control.{pilot,final}_queries). "
                              "--repeat-control-n 500 on the final sample extends the frozen n=100 primary "
                              "set to all 500 queries; already-completed replicates are reused from cache. "
                              "The n=100 primary analysis (D25) is unaffected: it is reconstructed by "
                              "jth_mr.utils.repeat_control from the config value, not from this flag.")
    parser.add_argument("--limit-queries", type=int, default=None,
                         help="Smoke-test knob (Phase 23): only process the first N query_ids "
                              "(deterministic, sorted) instead of the whole sample.")
    parser.add_argument("--only-queries", type=str, default=None,
                         help="Technical-validation knob (D30): comma-separated explicit query_id "
                              "list (e.g. 'q_5294') to process instead of the whole sample -- unlike "
                              "--limit-queries, targets specific IDs rather than the first N sorted.")
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    models_cfg = load_config("models", root)

    model_config, provider = resolve_model(models_cfg, args.model)
    strategy = exp_cfg["reranking_strategy"]

    prompts_dir = root / paths_cfg["prompts_dir"] / args.which
    prompts = load_source_prompts(prompts_dir)
    if not prompts:
        logger.error("No source prompts found under %s. Run scripts/07_generate_prompts.py first.", prompts_dir)
        sys.exit(1)

    if args.limit_queries is not None:
        keep_ids = set(sorted(p["query_id"] for p in prompts)[:args.limit_queries])
        prompts = [p for p in prompts if p["query_id"] in keep_ids]
        logger.info("--limit-queries=%d: restricted to %d queries: %s",
                    args.limit_queries, len(prompts), sorted(keep_ids))
    if args.only_queries is not None:
        keep_ids = {q.strip() for q in args.only_queries.split(",") if q.strip()}
        prompts = [p for p in prompts if p["query_id"] in keep_ids]
        logger.info("--only-queries=%s: restricted to %d queries: %s",
                    args.only_queries, len(prompts), sorted(keep_ids))

    all_query_ids = [p["query_id"] for p in prompts]
    rc_cfg = exp_cfg["repeat_control"]
    n_replicates = rc_cfg["pilot_replicates"] if args.which == "pilot" else rc_cfg["final_replicates"]
    n_rc_queries = rc_cfg["pilot_queries"] if args.which == "pilot" else rc_cfg["final_queries"]
    if args.repeat_control_n is not None:
        n_rc_queries = args.repeat_control_n
    repeat_control_ids = set() if args.no_repeat_control else determine_repeat_control_queries(
        all_query_ids, n_rc_queries, exp_cfg["random_seed"])

    # --- Build the full request plan (respecting resumability) ---
    suffix = "" if args.which in ("pilot", "final") else f"_{args.which}"
    raw_responses_dir = root / (paths_cfg["raw_responses_dir"] + suffix)
    raw_responses_dir.mkdir(parents=True, exist_ok=True)
    rankings_dir = root / (paths_cfg["rankings_dir"] + suffix)
    rankings_dir.mkdir(parents=True, exist_ok=True)

    plan = []
    for p in prompts:
        n_rep = n_replicates if p["query_id"] in repeat_control_ids else 1
        for replicate in range(1, n_rep + 1):
            key = request_key(args.model, strategy, p["query_id"], "source", "source", replicate)
            if already_done(raw_responses_dir, key, p["ranking_request"]["prompt_hash"]):
                continue
            plan.append((key, replicate, p))

    n_requests = len(plan)
    est_input = sum(estimate_tokens(p["ranking_request"]["rendered_prompt"]) for _, _, p in plan)
    est_output = sum(estimate_output_tokens_for_ranking(len(p["ranking_request"]["expected_tags"])) for _, _, p in plan)
    pricing = model_config.pricing_usd_per_million_tokens
    est_cost = None
    if pricing.get("input") is not None and pricing.get("output") is not None:
        est_cost = est_input / 1e6 * pricing["input"] + est_output / 1e6 * pricing["output"]

    logger.info("=" * 70)
    logger.info("COST ESTIMATE for model='%s' sample='%s' strategy='%s'", args.model, args.which, strategy)
    logger.info("  Prompts available:           %d", len(prompts))
    logger.info("  Repeat-control queries:      %d (x%d replicates)", len(repeat_control_ids), n_replicates)
    total_planned = len(prompts) + len(repeat_control_ids) * (n_replicates - 1)
    logger.info("  Requests already completed:  %d", total_planned - n_requests)
    logger.info("  Requests to send now:        %d", n_requests)
    logger.info("  Estimated input tokens:      %d", est_input)
    logger.info("  Estimated output tokens:     %d", est_output)
    logger.info("  Estimated cost (USD):        %s", f"{est_cost:.4f}" if est_cost is not None else "UNKNOWN (pricing not set in configs/models.yaml)")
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
        logger.error("Cannot verify --max-cost-usd cap: pricing is not set in configs/models.yaml for '%s'. "
                      "Fill in pricing_usd_per_million_tokens before a paid run.", args.model)
        sys.exit(1)

    run_id = new_run_id("source")
    mw = ManifestWriter(run_id, "run_source_condition", root / paths_cfg["manifests_dir"], root, root / paths_cfg["vendor_jth_dir"])
    mw.mark_start()
    mw.update({
        "model_key": args.model, "model_id": model_config.model_id, "provider": model_config.provider,
        "which": args.which, "strategy": strategy, "n_requests_planned": n_requests,
        "estimated_input_tokens": est_input, "estimated_output_tokens": est_output,
        "estimated_cost_usd": est_cost, "repeat_control_queries": sorted(repeat_control_ids),
        "n_replicates": n_replicates,
    })

    max_workers = exp_cfg["api_safety"]["max_concurrency"]
    running_cost = 0.0
    n_ok, n_invalid, n_error = 0, 0, 0

    def _execute(item):
        key, replicate, p = item
        req_dict = dict(p["ranking_request"])
        req_dict["request_id"] = key
        ranking_request = RankingRequest(**req_dict)
        response = provider.rank(ranking_request, model_config)
        return key, replicate, p, response

    start_time = time.monotonic()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_execute, item) for item in plan]
        for i, fut in enumerate(as_completed(futures), start=1):
            key, replicate, p, response = fut.result()

            # D51: ranking FIRST, raw response LAST (the raw file is the commit marker
            # already_done() checks), both written atomically -- a power loss can never
            # leave a "done" request without its ranking file.
            tag_to_job_id = p["tag_to_job_id"]
            ranked_job_ids = [tag_to_job_id[t] for t in response.ranking] if response.status == "ok" else []
            atomic_write_json(rankings_dir / f"{key}.json", {
                "request_id": key, "query_id": p["query_id"], "model_key": args.model,
                "strategy": strategy, "condition": "source", "variant": "source",
                "replicate": replicate, "ranked_job_ids": ranked_job_ids, "status": response.status,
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

            if i % 10 == 0 or i == n_requests:
                logger.info("Progress: %d/%d (ok=%d invalid=%d error=%d, running cost=$%.4f)",
                            i, n_requests, n_ok, n_invalid, n_error, running_cost)

            if args.max_cost_usd is not None and running_cost > args.max_cost_usd:
                logger.error("Running cost $%.4f exceeded --max-cost-usd=%.4f mid-run. Stopping further sends "
                             "(already-issued requests in flight will still complete).", running_cost, args.max_cost_usd)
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
