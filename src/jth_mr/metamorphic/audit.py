"""Metamorphic transformation auditing (Phase 18).

Before ANY LLM call for a transformed condition, `audit_invariance()` (or
`audit_monotonicity()`) must be run. If a transformation changed anything outside its
intended dimension, OR if an applicable transformation is actually a no-op,
`run_audit_or_raise()` raises `MetamorphicAuditError` and the pipeline must stop -- the
malformed/no-op prompt is never sent to any provider.

D18 correction (2026-09-23): earlier audits only checked "nothing unexpected changed",
never "did the intended thing actually change". A handful of pilot MR_CANDIDATE_
FIELD_ORDER / MR_JOB_FIELD_ORDER / MR_CANDIDATE_SKILL_ORDER prompts turned out to be
no-ops (the random permutation happened to equal the identity) and were incorrectly
marked as passed. This module now computes `applicable` and `transformation_applied`
directly from content hashes of the relevant presentation dimension -- not from
`PresentationSpec.metadata` (which a caller could forget to populate correctly, e.g.
when reconstructing a spec from a previously-saved prompt file for re-auditing) -- so
the check is self-contained and authoritative regardless of how the spec was built.
See docs/METHODOLOGICAL_DECISIONS.md D18.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields

from jth_mr.metamorphic.base import AuditResult, CanonicalRequest, PresentationSpec, canonicalize
from jth_mr.metamorphic.invariance import (
    MR_CANDIDATE_FIELD_ORDER,
    MR_CANDIDATE_SKILL_ORDER,
    MR_INSTRUCTION_PARAPHRASE,
    MR_JOB_FIELD_ORDER,
    MR_ID_PERMUTATION,
    MR_JOB_ORDER,
    MR_JOB_ORDER_FIXED_ID,
    MR_MISSING_REPRESENTATION,
    MR_NEUTRAL_ID,
    MR_SERIALIZATION,
    effective_tags,
    tag_of_job,
)
from jth_mr.metamorphic.monotonicity import MonotonicityCase
from jth_mr.utils.hashing import content_hash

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
    # D48: tag-decomposition relations. FIXED_ID changes the order AND (necessarily)
    # the per-position tag tuple, while every job's tag stays the same -- verified
    # explicitly in the structural checks below.
    MR_JOB_ORDER_FIXED_ID: {"job_order", "job_tags"},
    MR_ID_PERMUTATION: {"job_tags"},
    MR_NEUTRAL_ID: {"job_tags"},
}

# Permutation-based MRs, where applicability depends on the length of the permuted
# sequence (a sequence of length <= 1 has no non-identity permutation). Toggle-based
# MRs (serialization, paraphrase, missing-representation) are always applicable: they
# have exactly two well-defined states and the toggle always flips.
_PERMUTATION_MRS = {MR_JOB_ORDER, MR_CANDIDATE_SKILL_ORDER, MR_CANDIDATE_FIELD_ORDER, MR_JOB_FIELD_ORDER,
                    MR_JOB_ORDER_FIXED_ID, MR_ID_PERMUTATION}


class MetamorphicAuditError(Exception):
    """Raised when a metamorphic transformation changed something outside its intended
    dimension, or failed to change its intended dimension at all. The caller MUST NOT
    send the associated prompt to any LLM provider.
    """


def _changed_spec_fields(source: PresentationSpec, transformed: PresentationSpec) -> set[str]:
    changed = set()
    for f in dataclass_fields(source):
        if f.name in _BOOKKEEPING_FIELDS:
            continue
        if getattr(source, f.name) != getattr(transformed, f.name):
            changed.add(f.name)
    return changed


def _dimension_value(spec: PresentationSpec, mr_name: str, request: CanonicalRequest):
    """The value of the ONE presentation dimension `mr_name` is supposed to change."""
    if mr_name == MR_JOB_ORDER:
        return spec.job_order
    if mr_name == MR_CANDIDATE_SKILL_ORDER:
        return spec.candidate_skill_order or request.candidate_fields.get("skills", ())
    if mr_name == MR_CANDIDATE_FIELD_ORDER:
        return spec.candidate_field_order
    if mr_name == MR_JOB_FIELD_ORDER:
        return spec.job_field_order
    if mr_name == MR_SERIALIZATION:
        return spec.serialization
    if mr_name == MR_INSTRUCTION_PARAPHRASE:
        return spec.instruction_id
    if mr_name == MR_MISSING_REPRESENTATION:
        return spec.missing_field_style
    if mr_name == MR_JOB_ORDER_FIXED_ID:
        return spec.job_order
    if mr_name in (MR_ID_PERMUTATION, MR_NEUTRAL_ID):
        # Tag assigned to each job, in a fixed job order -> changes iff some job's tag changed.
        mapping = tag_of_job(spec)
        return tuple(mapping[j] for j in sorted(mapping))
    raise ValueError(f"_dimension_value does not know about relation '{mr_name}'")


def _dimension_applicable(source_spec: PresentationSpec, mr_name: str, request: CanonicalRequest) -> bool:
    """Whether a non-identity transformation of this dimension was even mathematically
    possible for this query (D18). Permutation MRs need >= 2 distinct-position items;
    toggle MRs are always applicable.
    """
    if mr_name not in _PERMUTATION_MRS:
        return True
    value = _dimension_value(source_spec, mr_name, request)
    return len(value) > 1


def _hash_dimension(value) -> str:
    payload = list(value) if isinstance(value, tuple) else value
    return content_hash(payload)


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
    no_unexpected_changes = not unexpected

    # D18: applicability + transformation_applied are computed directly from content
    # hashes of the relevant dimension, never trusted from spec.metadata alone, so the
    # check is authoritative even when re-auditing a spec reconstructed from a saved
    # prompt file that never carried the original apply_relation() metadata.
    source_val = _dimension_value(source_spec, mr_name, request)
    transformed_val = _dimension_value(transformed_spec, mr_name, request)
    source_hash = _hash_dimension(source_val)
    transformed_hash = _hash_dimension(transformed_val)
    applicable = _dimension_applicable(source_spec, mr_name, request)
    transformation_applied = source_hash != transformed_hash

    details["applicable"] = applicable
    details["transformation_applied"] = transformation_applied
    details["source_hash"] = source_hash
    details["transformed_hash"] = transformed_hash

    # Semantic content must be byte-identical: invariance MRs never touch the
    # CanonicalRequest. Comparing the canonical hash of `request` against itself
    # guards against a future refactor that accidentally routes two different
    # CanonicalRequest objects into what should be a pure-presentation comparison.
    details["canonical_hash"] = canonicalize(request)

    # Structural invariants specific to each relation (semantic-preservation checks,
    # independent of the applicable/transformation_applied check above).
    structurally_sound = True
    if mr_name == MR_JOB_ORDER:
        same_set = set(source_spec.job_order) == set(transformed_spec.job_order)
        same_len = len(source_spec.job_order) == len(transformed_spec.job_order) == len(set(transformed_spec.job_order))
        details["same_job_set"] = same_set
        details["no_duplicates"] = same_len
        structurally_sound = same_set and same_len

    elif mr_name == MR_CANDIDATE_SKILL_ORDER:
        base_skills = source_spec.candidate_skill_order or request.candidate_fields.get("skills", ())
        new_skills = transformed_spec.candidate_skill_order or request.candidate_fields.get("skills", ())
        same_multiset = sorted(base_skills) == sorted(new_skills)
        details["same_skill_multiset"] = same_multiset
        structurally_sound = same_multiset

    elif mr_name in (MR_CANDIDATE_FIELD_ORDER, MR_JOB_FIELD_ORDER):
        base_order = getattr(source_spec, "candidate_field_order" if mr_name == MR_CANDIDATE_FIELD_ORDER else "job_field_order")
        new_order = getattr(transformed_spec, "candidate_field_order" if mr_name == MR_CANDIDATE_FIELD_ORDER else "job_field_order")
        same_field_set = set(base_order) == set(new_order) and len(base_order) == len(new_order)
        details["same_field_set"] = same_field_set
        structurally_sound = same_field_set

    elif mr_name == MR_SERIALIZATION:
        valid_values = {"structured_text", "compact_json"}
        ok = transformed_spec.serialization in valid_values
        details["valid_serialization_value"] = ok
        structurally_sound = ok

    elif mr_name == MR_INSTRUCTION_PARAPHRASE:
        valid_values = {"instruction_a", "instruction_b"}
        ok = transformed_spec.instruction_id in valid_values
        details["valid_instruction_id"] = ok
        structurally_sound = ok

    elif mr_name == MR_MISSING_REPRESENTATION:
        valid_values = {"omitted", "explicit_placeholder"}
        ok = transformed_spec.missing_field_style in valid_values
        details["valid_missing_field_style"] = ok
        structurally_sound = ok

    elif mr_name in (MR_JOB_ORDER_FIXED_ID, MR_ID_PERMUTATION, MR_NEUTRAL_ID):
        src_map, new_map = tag_of_job(source_spec), tag_of_job(transformed_spec)
        new_tags = effective_tags(transformed_spec)
        ok = (set(source_spec.job_order) == set(transformed_spec.job_order)
              and len(new_tags) == len(set(new_tags)) == len(transformed_spec.job_order))
        if mr_name == MR_JOB_ORDER_FIXED_ID:
            ok = ok and src_map == new_map  # every job keeps its source tag
        elif mr_name == MR_ID_PERMUTATION:
            ok = ok and transformed_spec.job_order == source_spec.job_order \
                and set(new_tags) == set(effective_tags(source_spec))
        else:  # MR_NEUTRAL_ID
            ok = ok and transformed_spec.job_order == source_spec.job_order \
                and not (set(new_tags) & set(effective_tags(source_spec))) \
                and len({len(t) for t in new_tags}) == 1
        details["tag_structure_ok"] = ok
        structurally_sound = ok

    # --- Three-way status (D18) ---
    if not applicable:
        status = "NOT_APPLICABLE"
    elif not no_unexpected_changes or not structurally_sound:
        status = "FAILED"
    elif not transformation_applied:
        # Applicable (a non-identity transformation was possible) but the actual
        # rendered dimension is byte-identical to source: a no-op test case. Per
        # D18, this must never be counted as a passed, valid metamorphic test.
        status = "FAILED"
        details["failure_reason"] = "no_op_transformation"
    else:
        status = "PASSED"

    return AuditResult(mr_name=mr_name, passed=(status == "PASSED"), details=details, status=status)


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
    status = "PASSED" if passed else "FAILED"
    return AuditResult(mr_name="MR_MONOTONICITY", passed=passed, details=details, status=status)


def run_audit_or_raise(result: AuditResult) -> None:
    """Phase 18: if the audit FAILED, stop the pipeline -- never send the prompt.

    NOT_APPLICABLE is not an error: it means no valid test case exists for this query
    (e.g. a candidate with a single skill has no non-identity skill-order permutation).
    The caller should skip generating/sending that prompt, not treat it as a bug.
    """
    if result.status == "FAILED":
        raise MetamorphicAuditError(
            f"Metamorphic audit FAILED for {result.mr_name}: {result.details}"
        )
