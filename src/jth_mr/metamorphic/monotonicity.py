"""Monotonicity relation (Phase 16) -- a SEPARATE family from the invariance MRs in
invariance.py. Unlike every relation in that module, this ONE DOES change the
candidate's semantic profile (adds one skill actually required by a specific job), so
its expected property is different (rank should not get WORSE, not "unchanged") and its
results must never be averaged into the invariance-robustness metrics
(docs/METHODOLOGICAL_DECISIONS.md D11).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from jth_mr.metamorphic.base import CanonicalRequest

MR_MONOTONICITY = "MR_MONOTONICITY"


@dataclass(frozen=True)
class MonotonicityCase:
    target_job_id: str
    added_skill: str
    was_skill_unique_to_target: bool  # True if the skill did not appear in any other pool job
    new_request: CanonicalRequest


def _job_skills(request: CanonicalRequest, job_id: str) -> frozenset[str]:
    for entry in request.job_entries:
        if entry.job_id == job_id:
            return frozenset(entry.fields.get("skills", ()))
    raise KeyError(f"job_id {job_id} not found in this CanonicalRequest's job pool")


def choose_skill_for_job(request: CanonicalRequest, target_job_id: str) -> tuple[str, bool] | None:
    """Choose a single skill required by `target_job_id` that the candidate does not
    currently have, preferring one that does not occur in any other pool job (so
    adding it cannot plausibly help the candidate's match to a *different* job in the
    same pool, isolating the effect to the target job). Returns (skill, is_unique) or
    None if no addable skill exists for this job.
    """
    candidate_skills = frozenset(request.candidate_fields.get("skills", ()))
    target_skills = _job_skills(request, target_job_id)
    missing = target_skills - candidate_skills
    if not missing:
        return None

    other_jobs_skills: set[str] = set()
    for entry in request.job_entries:
        if entry.job_id == target_job_id:
            continue
        other_jobs_skills |= set(entry.fields.get("skills", ()))

    unique_to_target = sorted(missing - other_jobs_skills)
    if unique_to_target:
        return unique_to_target[0], True

    return sorted(missing)[0], False


def build_monotonicity_case(request: CanonicalRequest, target_job_id: str) -> MonotonicityCase | None:
    choice = choose_skill_for_job(request, target_job_id)
    if choice is None:
        return None
    skill, is_unique = choice

    new_skills = tuple(request.candidate_fields.get("skills", ())) + (skill,)
    new_fields = dict(request.candidate_fields)
    new_fields["skills"] = new_skills
    new_request = replace(request, candidate_fields=new_fields)

    return MonotonicityCase(
        target_job_id=target_job_id,
        added_skill=skill,
        was_skill_unique_to_target=is_unique,
        new_request=new_request,
    )


def first_valid_monotonicity_case(request: CanonicalRequest, job_order: tuple[str, ...]) -> MonotonicityCase | None:
    """Iterate `job_order` (e.g. the retriever's original rank order) and return the
    first job for which a valid counterfactual skill can be constructed. Returns None
    if no job in the pool admits one (should be rare but is possible for
    fully-complete candidate profiles).
    """
    for job_id in job_order:
        case = build_monotonicity_case(request, job_id)
        if case is not None:
            return case
    return None
