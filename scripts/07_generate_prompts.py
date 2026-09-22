#!/usr/bin/env python3
"""Generate, audit, and save every prompt for a query sample (Phase 14-18).

For each sampled query: builds the canonical semantic object from its candidate pool,
renders the SOURCE presentation, then every configured invariance MR (each audited
BEFORE rendering; a failed audit stops the pipeline for that item rather than sending a
malformed prompt) and the separate monotonicity relation. Every prompt is written to
disk under artifacts/prompts/ BEFORE any API call is made (Phase 14).

Usage:
    python scripts/07_generate_prompts.py --which pilot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.data.preprocess import read_canonical_parquet  # noqa: E402
from jth_mr.data.schemas import CORE_LIST_FIELDS  # noqa: E402
from jth_mr.features.human_features import parse_display_tokens  # noqa: E402
from jth_mr.metamorphic.audit import audit_invariance, audit_monotonicity, run_audit_or_raise, MetamorphicAuditError  # noqa: E402
from jth_mr.metamorphic.base import CanonicalJobEntry, CanonicalRequest, PresentationSpec  # noqa: E402
from jth_mr.metamorphic.invariance import (  # noqa: E402
    MR_JOB_ORDER,
    MR_MISSING_REPRESENTATION,
    PRIMARY_RELATIONS,
    SECONDARY_RELATIONS,
    apply_relation,
)
from jth_mr.metamorphic.monotonicity import first_valid_monotonicity_case  # noqa: E402
from jth_mr.prompts.builder import build_ranking_request  # noqa: E402
from jth_mr.prompts.templates import load_prompt_templates  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.seeds import derive_seed  # noqa: E402

logger = get_logger("scripts.07_generate_prompts")


def build_canonical_request(query_id: str, candidate_id: str, pool_job_ids: list[str],
                             candidates_df: pd.DataFrame, jobs_df: pd.DataFrame) -> CanonicalRequest:
    cand_row = candidates_df.loc[candidates_df["candidate_id"] == candidate_id].iloc[0]
    cand_fields = {f: parse_display_tokens(cand_row[f], f) for f in CORE_LIST_FIELDS}

    job_entries = []
    jobs_indexed = jobs_df.set_index("job_id")
    for jid in pool_job_ids:
        job_row = jobs_indexed.loc[jid]
        fields = {f: parse_display_tokens(job_row[f], f) for f in CORE_LIST_FIELDS}
        job_entries.append(CanonicalJobEntry(job_id=jid, fields=fields))

    return CanonicalRequest(
        query_id=query_id,
        candidate_id=candidate_id,
        candidate_fields=cand_fields,
        job_entries=tuple(job_entries),
    )


def has_any_missing_core_field(request: CanonicalRequest) -> bool:
    if any(not v for v in request.candidate_fields.values()):
        return True
    return any(not v for entry in request.job_entries for v in entry.fields.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["pilot", "final"], required=True)
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    templates = load_prompt_templates(root)

    processed_dir = root / paths_cfg["processed_data_dir"]
    prompts_dir = root / paths_cfg["prompts_dir"] / args.which
    if prompts_dir.exists():
        # Clear stale prompt files from a previous sample/run: re-sampling
        # (scripts/06) can change which query_ids are selected, and a leftover file
        # from a query no longer in the current sample would silently look current.
        stale = list(prompts_dir.glob("*.json"))
        for f in stale:
            f.unlink()
        if stale:
            logger.info("Cleared %d stale prompt files from a previous run.", len(stale))
    prompts_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = root / paths_cfg["tables_dir"]

    sample = pd.read_parquet(processed_dir / "sample_pilot.parquet" if args.which == "pilot"
                              else processed_dir / "sample_final.parquet")
    pools = pd.read_parquet(root / paths_cfg["candidate_pools_dir"] / "candidate_pools.parquet")
    pools["pool_job_ids"] = pools["pool_job_ids"].apply(json.loads)
    candidates_df = read_canonical_parquet(processed_dir / "candidates.parquet")
    jobs_df = read_canonical_parquet(processed_dir / "jobs.parquet")

    seed = exp_cfg["random_seed"]
    mr_cfg = exp_cfg["metamorphic"]
    enabled = mr_cfg["enabled_relations"]
    secondary = mr_cfg.get("secondary_relations", [])

    audit_rows = []
    n_prompts = 0
    n_skipped_secondary = 0
    n_skipped_monotonicity = 0
    n_not_applicable = 0

    for row in sample.itertuples(index=False):
        query_id = row.query_id
        pool_row = pools.loc[pools["query_id"] == query_id].iloc[0]
        pool_job_ids = pool_row["pool_job_ids"]

        request = build_canonical_request(query_id, row.candidate_id, pool_job_ids, candidates_df, jobs_df)

        base_spec = PresentationSpec(
            condition="source",
            variant="source",
            job_order=tuple(pool_job_ids),
        )

        # --- Source condition ---
        req_id = f"{query_id}__source__source"
        ranking_request, tag_map = build_ranking_request(req_id, request, base_spec, templates)
        _save_prompt(prompts_dir, req_id, ranking_request, tag_map, query_id, "source", "source")
        n_prompts += 1

        # --- Primary invariance MRs ---
        for mr_name in enabled:
            if mr_name == MR_JOB_ORDER:
                seeds_and_variants = list(zip(mr_cfg["job_order_seeds"], [f"seed{s}" for s in mr_cfg["job_order_seeds"]]))
            else:
                seeds_and_variants = [(derive_seed(seed, query_id, mr_name), "v1")]

            for mr_seed, variant in seeds_and_variants:
                transformed_spec = apply_relation(mr_name, request, base_spec, mr_seed, variant)
                audit_result = audit_invariance(request, base_spec, transformed_spec)
                audit_rows.append({"query_id": query_id, "mr_name": mr_name, "variant": variant,
                                    "passed": audit_result.passed, "status": audit_result.status,
                                    "details": json.dumps(audit_result.details, default=str)})

                if audit_result.status == "NOT_APPLICABLE":
                    # No non-identity transformation exists for this query (D18) --
                    # not an error, just skip; do not generate a prompt.
                    n_not_applicable += 1
                    continue
                try:
                    run_audit_or_raise(audit_result)
                except MetamorphicAuditError:
                    logger.error("Audit FAILED for query=%s mr=%s variant=%s -- prompt NOT generated.",
                                 query_id, mr_name, variant)
                    continue

                req_id = f"{query_id}__{mr_name}__{variant}"
                ranking_request, tag_map = build_ranking_request(req_id, request, transformed_spec, templates)
                _save_prompt(prompts_dir, req_id, ranking_request, tag_map, query_id, mr_name, variant)
                n_prompts += 1

        # --- Secondary MR: MR_MISSING_REPRESENTATION (only if applicable) ---
        for mr_name in secondary:
            if mr_name == MR_MISSING_REPRESENTATION and not has_any_missing_core_field(request):
                n_skipped_secondary += 1
                continue
            mr_seed = derive_seed(seed, query_id, mr_name)
            transformed_spec = apply_relation(mr_name, request, base_spec, mr_seed, "v1")
            audit_result = audit_invariance(request, base_spec, transformed_spec)
            audit_rows.append({"query_id": query_id, "mr_name": mr_name, "variant": "v1",
                                "passed": audit_result.passed, "status": audit_result.status,
                                "details": json.dumps(audit_result.details, default=str)})
            if audit_result.status == "NOT_APPLICABLE":
                n_not_applicable += 1
                continue
            try:
                run_audit_or_raise(audit_result)
            except MetamorphicAuditError:
                logger.error("Audit FAILED for query=%s mr=%s -- prompt NOT generated.", query_id, mr_name)
                continue
            req_id = f"{query_id}__{mr_name}__v1"
            ranking_request, tag_map = build_ranking_request(req_id, request, transformed_spec, templates)
            _save_prompt(prompts_dir, req_id, ranking_request, tag_map, query_id, mr_name, "v1")
            n_prompts += 1

        # --- Monotonicity (separate family, Phase 16) ---
        if mr_cfg.get("monotonicity_enabled", True):
            case = first_valid_monotonicity_case(request, base_spec.job_order)
            if case is None:
                n_skipped_monotonicity += 1
            else:
                audit_result = audit_monotonicity(request, case)
                audit_rows.append({"query_id": query_id, "mr_name": "MR_MONOTONICITY", "variant": "v1",
                                    "passed": audit_result.passed, "status": audit_result.status,
                                    "details": json.dumps(audit_result.details, default=str)})
                try:
                    run_audit_or_raise(audit_result)
                    mono_spec = PresentationSpec(condition="MR_MONOTONICITY", variant="v1", job_order=base_spec.job_order)
                    req_id = f"{query_id}__MR_MONOTONICITY__v1"
                    ranking_request, tag_map = build_ranking_request(req_id, case.new_request, mono_spec, templates)
                    _save_prompt(prompts_dir, req_id, ranking_request, tag_map, query_id, "MR_MONOTONICITY", "v1",
                                 extra={"target_job_id": case.target_job_id, "added_skill": case.added_skill})
                    n_prompts += 1
                except MetamorphicAuditError:
                    logger.error("Monotonicity audit FAILED for query=%s -- prompt NOT generated.", query_id)

    audit_df = pd.DataFrame(audit_rows)
    audit_path = tables_dir / f"metamorphic_audit_{args.which}.csv"
    audit_df.to_csv(audit_path, index=False)

    n_failed_audits = int((audit_df["status"] == "FAILED").sum()) if len(audit_df) else 0
    n_not_applicable_rows = int((audit_df["status"] == "NOT_APPLICABLE").sum()) if len(audit_df) else 0
    logger.info("Generated %d prompts for %d queries ('%s').", n_prompts, len(sample), args.which)
    logger.info("Audit table written to %s (%d rows: %d PASSED, %d NOT_APPLICABLE, %d FAILED).",
                audit_path, len(audit_df), len(audit_df) - n_failed_audits - n_not_applicable_rows,
                n_not_applicable_rows, n_failed_audits)
    logger.info("Skipped MR_MISSING_REPRESENTATION for %d queries (no missing core field).", n_skipped_secondary)
    logger.info("Skipped MR_MONOTONICITY for %d queries (no valid counterfactual skill found).", n_skipped_monotonicity)
    logger.info("NOT_APPLICABLE (no non-identity transformation possible): %d cases.", n_not_applicable)

    if n_failed_audits:
        logger.error("%d metamorphic audits FAILED. Inspect %s before proceeding.", n_failed_audits, audit_path)
        sys.exit(1)


def _save_prompt(prompts_dir: Path, req_id: str, ranking_request, tag_map: dict, query_id: str,
                  mr_name: str, variant: str, extra: dict | None = None) -> None:
    payload = {
        "request_id": req_id,
        "query_id": query_id,
        "mr_name": mr_name,
        "variant": variant,
        "ranking_request": ranking_request.model_dump(),
        "tag_to_job_id": tag_map,
        "extra": extra or {},
    }
    out_path = prompts_dir / f"{req_id}.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
