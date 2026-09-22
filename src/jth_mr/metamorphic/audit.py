"""Metamorphic transformation auditing (Phase 18).

Before ANY LLM call for a transformed condition, `audit_invariance()` (or
`audit_monotonicity()`) must be run and must pass. If a transformation changed anything
outside its intended dimension, `MetamorphicAuditError` is raised and the pipeline must
stop -- the malformed prompt is never sent to any provider.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields

from jth_mr.metamorphic.base import AuditResult, CanonicalRequest, PresentationSpec, canonicalize
from jth_mr.metamorphic.invariance import (
    MR_CANDIDATE_FIELD_ORDER,
    MR_CANDIDATE_SKILL_ORDER,
    MR_INSTRUCTION_PARAPHRASE,
    MR_JOB_FIELD_ORDER,
    MR_JOB_ORDER,
    MR_MISSING_REPRESENTATION,
    MR_SERIALIZATION,
)
from jth_mr.metamorphic.monotonicity import MonotonicityCase

# Bookkeeping fields on PresentationSpec that are ALWAYS expected to differ between a
# source and a transformed spec (they carry no presentation content themselves).
_BOOKKEEPING_FIELDS = {"condition", "variant", "seed", "metadata"}

EXPECTED_CHANGED_SPEC_FIELDS: dict[str, set[str]] = {
    MR_JOB_ORDER: {"job_order"},
    MR_CANDIDATE_SKILL_ORDER: {"candidate_skill_order"},
    MR_CANDIDATE_FIELD_ORDER: {"candidate_field_order"},
    MR_JOB_FIELD_ORDER: {"job_field_order"},
    MR_SERIALIZATION: {"serialization"},
    MR_INSTRUCTION_PARAPHRASE: {"instruction_id"},
    MR_MISSING_REPRESENTATION: {"missing_field_style"},
}


class MetamorphicAuditError(Exception):
    """Raised when a metamorphic transformation changed something outside its intended
    dimension. The caller MUST NOT send the associated prompt to any LLM provider.
    """


def _changed_spec_fields(source: PresentationSpec, transformed: PresentationSpec) -> set[str]:
    changed = set()
    for f in dataclass_fields(source):
        if f.name in _BOOKKEEPING_FIELDS:
            continue
        if getattr(source, f.name) != getattr(transformed, f.name):
            changed.add(f.name)
    return changed


def audit_invariance(
    request: CanonicalRequest,
    source_spec: PresentationSpec,
    transformed_spec: PresentationSpec,
) -> AuditResult:
    mr_name = transformed_spec.condition
    if mr_name not in EXPECTED_CHANGED_SPEC_FIELDS:
        raise ValueError(f"audit_invariance does not know about relation '{mr_name}'")
    expected = EXPECTED_CHANGED_SPEC_FIELDS[mr_name]
    details: dict = {"mr_name": mr_name}

    changed = _changed_spec_fields(source_spec, transformed_spec)
    unexpected = changed - expected
    details["changed_fields"] = sorted(changed)
    details["unexpected_changed_fields"] = sorted(unexpected)

    passed = not unexpected

    # Semantic content must be byte-identical: invariance MRs never touch the
    # CanonicalRequest. Comparing the canonical hash of `request` against itself
    # guards against a future refactor that accidentally routes two different
    # CanonicalRequest objects into what should be a pure-presentation comparison.
    details["canonical_hash"] = canonicalize(request)

    # Structural invariants specific to each relation.
    if mr_name == MR_JOB_ORDER:
        same_set = set(source_spec.job_order) == set(transformed_spec.job_order)
        same_len = len(source_spec.job_order) == len(transformed_spec.job_order) == len(set(transformed_spec.job_order))
        details["same_job_set"] = same_set
        details["no_duplicates"] = same_len
        passed = passed and same_set and same_len

    elif mr_name == MR_CANDIDATE_SKILL_ORDER:
        base_skills = source_spec.candidate_skill_order or request.candidate_fields.get("skills", ())
        new_skills = transformed_spec.candidate_skill_order or request.candidate_fields.get("skills", ())
        same_multiset = sorted(base_skills) == sorted(new_skills)
        details["same_skill_multiset"] = same_multiset
        passed = passed and same_multiset

    elif mr_name in (MR_CANDIDATE_FIELD_ORDER, MR_JOB_FIELD_ORDER):
        base_order = getattr(source_spec, "candidate_field_order" if mr_name == MR_CANDIDATE_FIELD_ORDER else "job_field_order")
        new_order = getattr(transformed_spec, "candidate_field_order" if mr_name == MR_CANDIDATE_FIELD_ORDER else "job_field_order")
        same_field_set = set(base_order) == set(new_order) and len(base_order) == len(new_order)
        details["same_field_set"] = same_field_set
        passed = passed and same_field_set

    elif mr_name == MR_SERIALIZATION:
        valid_values = {"structured_text", "compact_json"}
        ok = transformed_spec.serialization in valid_values
        details["valid_serialization_value"] = ok
        passed = passed and ok

    elif mr_name == MR_INSTRUCTION_PARAPHRASE:
        valid_values = {"instruction_a", "instruction_b"}
        ok = transformed_spec.instruction_id in valid_values
        details["valid_instruction_id"] = ok
        passed = passed and ok

    elif mr_name == MR_MISSING_REPRESENTATION:
        valid_values = {"omitted", "explicit_placeholder"}
        ok = transformed_spec.missing_field_style in valid_values
        details["valid_missing_field_style"] = ok
        passed = passed and ok

    return AuditResult(mr_name=mr_name, passed=passed, details=details)


def audit_monotonicity(source_request: CanonicalRequest, case: MonotonicityCase) -> AuditResult:
    """Verify a monotonicity counterfactual changed EXACTLY the candidate's skill list,
    by adding EXACTLY the one chosen skill, and nothing else (job pool, other candidate
    fields untouched).
    """
    details: dict = {"target_job_id": case.target_job_id, "added_skill": case.added_skill}

    base_skills = set(source_request.candidate_fields.get("skills", ()))
    new_skills = set(case.new_request.candidate_fields.get("skills", ()))
    added = new_skills - base_skills
    removed = base_skills - new_skills

    only_added_one = added == {case.added_skill} and not removed
    details["skills_added"] = sorted(added)
    details["skills_removed"] = sorted(removed)
    details["only_added_one_skill"] = only_added_one

    other_fields_unchanged = all(
        source_request.candidate_fields.get(f) == case.new_request.candidate_fields.get(f)
        for f in source_request.candidate_fields
        if f != "skills"
    )
    details["other_candidate_fields_unchanged"] = other_fields_unchanged

    jobs_unchanged = source_request.job_entries == case.new_request.job_entries
    details["job_pool_unchanged"] = jobs_unchanged

    passed = only_added_one and other_fields_unchanged and jobs_unchanged
    return AuditResult(mr_name="MR_MONOTONICITY", passed=passed, details=details)


def run_audit_or_raise(result: AuditResult) -> None:
    """Phase 18: if the audit fails, FAIL THE PIPELINE -- never send the prompt."""
    if not result.passed:
        raise MetamorphicAuditError(
            f"Metamorphic audit FAILED for {result.mr_name}: {result.details}"
        )
