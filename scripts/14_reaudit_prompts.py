#!/usr/bin/env python3
"""Non-destructive re-audit of ALREADY-GENERATED prompt files (correction phase,
2026-09-23; see docs/METHODOLOGICAL_DECISIONS.md D18).

This script makes NO new API calls and NEVER rewrites any prompt file under
artifacts/prompts/ -- it only READS the existing prompt JSONs (produced earlier by
scripts/07_generate_prompts.py) and the corresponding cached rankings, reconstructs
each condition's relevant presentation dimension from what was actually rendered, and
re-runs the corrected three-way audit_invariance() (PASSED / NOT_APPLICABLE / FAILED)
against it. This is how we detect no-op metamorphic conditions (Issue 5) that were
already sent to a real LLM provider, WITHOUT invalidating the correspondence between
saved prompts and their cached responses (which regenerating the prompts would break).

Outputs:
    artifacts/tables/metamorphic_audit_{which}.csv   (regenerated, locally, from the
                                                        existing prompt files)
    artifacts/audit/invalid_existing_mr_cases.csv     (query_id, mr_name, variant,
                                                        reason -- cases to EXCLUDE from
                                                        statistical summaries)

Usage:
    python scripts/14_reaudit_prompts.py --which pilot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.metamorphic.audit import audit_invariance  # noqa: E402
from jth_mr.metamorphic.base import CanonicalJobEntry, CanonicalRequest, PresentationSpec  # noqa: E402
from jth_mr.metamorphic.invariance import PRIMARY_RELATIONS, SECONDARY_RELATIONS  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.14_reaudit_prompts")

ALL_INVARIANCE_RELATIONS = [*PRIMARY_RELATIONS, *SECONDARY_RELATIONS]


def _load_prompt(prompts_dir: Path, query_id: str, mr_name: str, variant: str) -> dict | None:
    path = prompts_dir / f"{query_id}__{mr_name}__{variant}.json"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _reconstruct_spec(payload: dict, condition: str, variant: str) -> PresentationSpec:
    """Reconstruct the presentation-relevant fields of a PresentationSpec from an
    already-rendered `RankingRequest` (as saved to disk). Every field used by
    audit_invariance()'s dimension checks is either stored directly
    (instruction_id, candidate_fields key order, jobs[i].fields key order, jobs order
    via tag_to_job_id) or inferred from the rendered text in a documented,
    best-effort way (serialization, missing_field_style -- neither of these two is a
    permutation MR, so mis-reconstructing them cannot produce a false no-op result).
    """
    rr = payload["ranking_request"]
    tag_to_job_id = payload["tag_to_job_id"]

    job_order = tuple(tag_to_job_id[item["tag"]] for item in rr["jobs"])
    candidate_field_order = tuple(rr["candidate_fields"].keys())
    job_field_order = tuple(rr["jobs"][0]["fields"].keys()) if rr["jobs"] else ()
    candidate_skill_order = tuple(rr["candidate_fields"].get("skills", []))
    instruction_id = rr["instruction_id"]

    prompt_text = rr["rendered_prompt"]
    serialization = "compact_json" if '"candidate":' in prompt_text else "structured_text"
    missing_field_style = "explicit_placeholder" if "Not provided" in prompt_text else "omitted"

    return PresentationSpec(
        condition=condition,
        variant=variant,
        job_order=job_order,
        candidate_field_order=candidate_field_order,
        job_field_order=job_field_order,
        candidate_skill_order=candidate_skill_order,
        serialization=serialization,
        instruction_id=instruction_id,
        missing_field_style=missing_field_style,
    )


def _reconstruct_request(source_payload: dict, query_id: str) -> CanonicalRequest:
    rr = source_payload["ranking_request"]
    tag_to_job_id = source_payload["tag_to_job_id"]
    job_entries = tuple(
        CanonicalJobEntry(job_id=tag_to_job_id[item["tag"]], fields={k: tuple(v) for k, v in item["fields"].items()})
        for item in rr["jobs"]
    )
    candidate_fields = {k: tuple(v) for k, v in rr["candidate_fields"].items()}
    return CanonicalRequest(
        query_id=query_id, candidate_id="unknown-reconstructed",
        candidate_fields=candidate_fields, job_entries=job_entries,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["pilot", "final"], required=True)
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    mr_cfg = exp_cfg["metamorphic"]

    prompts_dir = root / paths_cfg["prompts_dir"] / args.which
    tables_dir = root / paths_cfg["tables_dir"]
    audit_dir = root / "artifacts" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    source_files = sorted(prompts_dir.glob("*__source__source.json"))
    if not source_files:
        logger.error("No source prompts found under %s.", prompts_dir)
        sys.exit(1)

    audit_rows: list[dict] = []
    invalid_rows: list[dict] = []
    per_mr_counts: dict[str, dict[str, int]] = {}

    for src_file in source_files:
        with src_file.open(encoding="utf-8") as fh:
            src_payload = json.load(fh)
        query_id = src_payload["query_id"]
        source_spec = _reconstruct_spec(src_payload, "source", "source")
        request = _reconstruct_request(src_payload, query_id)

        # Enumerate exactly the (mr_name, variant) combinations scripts/07 could have
        # produced, and check each corresponding file if it exists on disk.
        combos: list[tuple[str, str]] = []
        for mr_name in ALL_INVARIANCE_RELATIONS:
            if mr_name == "MR_JOB_ORDER":
                combos += [(mr_name, f"seed{s}") for s in mr_cfg["job_order_seeds"]]
            else:
                combos.append((mr_name, "v1"))

        for mr_name, variant in combos:
            payload = _load_prompt(prompts_dir, query_id, mr_name, variant)
            per_mr_counts.setdefault(mr_name, {"requested": 0, "applicable": 0, "transformed": 0,
                                                 "not_applicable": 0, "failed": 0})
            per_mr_counts[mr_name]["requested"] += 1
            if payload is None:
                # Not generated originally (e.g. MR_MISSING_REPRESENTATION skipped
                # because no field was missing for this query) -- not a re-audit
                # target; scripts/07's own audit table already accounts for this.
                continue

            transformed_spec = _reconstruct_spec(payload, mr_name, variant)
            result = audit_invariance(request, source_spec, transformed_spec)

            row = {
                "query_id": query_id, "mr_name": mr_name, "variant": variant,
                "status": result.status, "passed": result.passed,
                "applicable": result.details.get("applicable"),
                "transformation_applied": result.details.get("transformation_applied"),
                "changed_fields": ";".join(result.details.get("changed_fields", [])),
                "unexpected_changed_fields": ";".join(result.details.get("unexpected_changed_fields", [])),
                "source_hash": result.details.get("source_hash"),
                "transformed_hash": result.details.get("transformed_hash"),
            }
            audit_rows.append(row)

            if result.details.get("applicable"):
                per_mr_counts[mr_name]["applicable"] += 1
            else:
                per_mr_counts[mr_name]["not_applicable"] += 1
            if result.details.get("transformation_applied"):
                per_mr_counts[mr_name]["transformed"] += 1
            if result.status == "FAILED":
                per_mr_counts[mr_name]["failed"] += 1

            if result.status in ("FAILED", "NOT_APPLICABLE"):
                reason = result.details.get("failure_reason", "not_applicable" if result.status == "NOT_APPLICABLE"
                                             else "unexpected_field_change")
                invalid_rows.append({
                    "query_id": query_id, "mr_name": mr_name, "variant": variant,
                    "status": result.status, "reason": reason,
                    "changed_fields": row["changed_fields"],
                    "unexpected_changed_fields": row["unexpected_changed_fields"],
                    "requires_future_reexecution": result.status == "FAILED",
                })

    audit_df = pd.DataFrame(audit_rows)
    audit_path = tables_dir / f"metamorphic_audit_{args.which}.csv"
    audit_df.to_csv(audit_path, index=False)

    invalid_df = pd.DataFrame(invalid_rows)
    invalid_path = audit_dir / "invalid_existing_mr_cases.csv"
    invalid_df.to_csv(invalid_path, index=False)

    logger.info("Re-audited %d existing (query, MR, variant) prompt files.", len(audit_df))
    logger.info("Regenerated audit table -> %s", audit_path)
    logger.info("Invalid/no-op cases -> %s (%d rows)", invalid_path, len(invalid_df))
    logger.info("")
    logger.info("%-28s %10s %10s %12s %14s %8s", "mr_name", "requested", "applicable", "transformed", "not_applicable", "failed")
    for mr_name, c in sorted(per_mr_counts.items()):
        logger.info("%-28s %10d %10d %12d %14d %8d", mr_name, c["requested"], c["applicable"], c["transformed"],
                    c["not_applicable"], c["failed"])

    n_failed_total = sum(c["failed"] for c in per_mr_counts.values())
    if n_failed_total:
        logger.warning("%d cases remain genuinely FAILED (unexpected field change) -- see %s.",
                        n_failed_total, invalid_path)


if __name__ == "__main__":
    main()
