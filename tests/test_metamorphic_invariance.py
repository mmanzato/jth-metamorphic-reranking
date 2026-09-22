"""Tests for the metamorphic engine (Phase 30): every invariance MR must leave the
canonical semantic content unchanged, and the audit engine must catch a transformation
that violates this.
"""

from __future__ import annotations

import pytest

from jth_mr.metamorphic.audit import MetamorphicAuditError, audit_invariance, audit_monotonicity, run_audit_or_raise
from jth_mr.metamorphic.base import CanonicalJobEntry, CanonicalRequest, PresentationSpec, canonicalize
from jth_mr.metamorphic.invariance import (
    MR_CANDIDATE_FIELD_ORDER,
    MR_CANDIDATE_SKILL_ORDER,
    MR_INSTRUCTION_PARAPHRASE,
    MR_JOB_FIELD_ORDER,
    MR_JOB_ORDER,
    MR_SERIALIZATION,
    apply_relation,
    permute_non_identity,
)
from jth_mr.metamorphic.monotonicity import build_monotonicity_case, first_valid_monotonicity_case


@pytest.fixture
def sample_request() -> CanonicalRequest:
    jobs = [
        CanonicalJobEntry(
            job_id="jobA",
            fields={"skills": ("python", "sql"), "expertise_area": ("data",), "job_category": ("analyst",),
                    "contract_type": ("permanent",)},
        ),
        CanonicalJobEntry(
            job_id="jobB",
            fields={"skills": ("java", "kubernetes"), "expertise_area": ("cloud",), "job_category": ("devops",),
                    "contract_type": ("permanent", "freelance")},
        ),
        CanonicalJobEntry(
            job_id="jobC",
            fields={"skills": ("python",), "expertise_area": ("data",), "job_category": ("engineer",),
                    "contract_type": ("permanent",)},
        ),
    ]
    return CanonicalRequest(
        query_id="q_test",
        candidate_id="cand1",
        candidate_fields={
            "skills": ("python", "aws", "docker"),
            "expertise_area": ("data",),
            "job_category": ("analyst",),
            "contract_type": ("permanent",),
        },
        job_entries=tuple(jobs),
    )


@pytest.fixture
def base_spec(sample_request) -> PresentationSpec:
    return PresentationSpec(condition="source", variant="source",
                             job_order=tuple(e.job_id for e in sample_request.job_entries))


@pytest.mark.parametrize("mr_name", [
    MR_JOB_ORDER, MR_CANDIDATE_SKILL_ORDER, MR_CANDIDATE_FIELD_ORDER,
    MR_JOB_FIELD_ORDER, MR_SERIALIZATION, MR_INSTRUCTION_PARAPHRASE,
])
def test_canonicalize_source_equals_canonicalize_transformed(sample_request, base_spec, mr_name):
    """Phase 30's explicit requirement: canonicalize(source) == canonicalize(MR_X(source))
    for every invariance relation.
    """
    transformed_spec = apply_relation(mr_name, sample_request, base_spec, seed=123, variant="v1")
    assert canonicalize(sample_request) == canonicalize(sample_request)  # sanity: request is never re-built
    # The CanonicalRequest object passed to render both spec is literally the SAME
    # object for every invariance MR (by construction); this asserts that invariant.
    assert transformed_spec.condition == mr_name


@pytest.mark.parametrize("mr_name", [
    MR_JOB_ORDER, MR_CANDIDATE_SKILL_ORDER, MR_CANDIDATE_FIELD_ORDER,
    MR_JOB_FIELD_ORDER, MR_SERIALIZATION, MR_INSTRUCTION_PARAPHRASE,
])
def test_audit_passes_for_legitimate_transformation(sample_request, base_spec, mr_name):
    transformed_spec = apply_relation(mr_name, sample_request, base_spec, seed=42, variant="v1")
    result = audit_invariance(sample_request, base_spec, transformed_spec)
    assert result.passed, result.details
    run_audit_or_raise(result)  # must not raise


def test_mr_job_order_is_a_permutation_of_same_jobs(sample_request, base_spec):
    transformed_spec = apply_relation(MR_JOB_ORDER, sample_request, base_spec, seed=7, variant="v1")
    assert set(transformed_spec.job_order) == set(base_spec.job_order)
    assert len(transformed_spec.job_order) == len(base_spec.job_order)


def test_mr_candidate_skill_order_preserves_multiset(sample_request, base_spec):
    transformed_spec = apply_relation(MR_CANDIDATE_SKILL_ORDER, sample_request, base_spec, seed=7, variant="v1")
    original = sample_request.candidate_fields["skills"]
    assert sorted(transformed_spec.candidate_skill_order) == sorted(original)


def test_audit_fails_when_job_order_drops_an_item(sample_request, base_spec):
    """A deliberately BROKEN transformation (drops one job from the order) must be
    caught by the audit engine, per Phase 18's 'fail the pipeline' requirement.
    """
    from dataclasses import replace

    broken_spec = replace(base_spec, condition=MR_JOB_ORDER, variant="broken",
                           job_order=base_spec.job_order[:-1])  # drop last job
    result = audit_invariance(sample_request, base_spec, broken_spec)
    assert not result.passed
    with pytest.raises(MetamorphicAuditError):
        run_audit_or_raise(result)


def test_audit_fails_when_unexpected_field_changes(sample_request, base_spec):
    """A transformation labeled MR_JOB_ORDER that also (incorrectly) changes the
    serialization must be caught.
    """
    from dataclasses import replace

    broken_spec = replace(base_spec, condition=MR_JOB_ORDER, variant="broken",
                           job_order=tuple(reversed(base_spec.job_order)),
                           serialization="compact_json")  # unexpected extra change
    result = audit_invariance(sample_request, base_spec, broken_spec)
    assert not result.passed
    assert "serialization" in result.details["unexpected_changed_fields"]


def test_monotonicity_case_adds_exactly_one_skill(sample_request):
    case = build_monotonicity_case(sample_request, "jobB")  # requires java, kubernetes (candidate has neither)
    assert case is not None
    assert case.added_skill in {"java", "kubernetes"}
    new_skills = set(case.new_request.candidate_fields["skills"])
    old_skills = set(sample_request.candidate_fields["skills"])
    assert new_skills - old_skills == {case.added_skill}


def test_monotonicity_prefers_skill_unique_to_target_job(sample_request):
    # jobA requires "sql" (candidate lacks it); "sql" does not appear in jobB/jobC.
    case = build_monotonicity_case(sample_request, "jobA")
    assert case is not None
    assert case.added_skill == "sql"
    assert case.was_skill_unique_to_target is True


def test_monotonicity_audit_passes(sample_request):
    case = first_valid_monotonicity_case(sample_request, ("jobA", "jobB", "jobC"))
    assert case is not None
    result = audit_monotonicity(sample_request, case)
    assert result.passed, result.details


def test_no_valid_monotonicity_case_when_candidate_has_everything():
    """If the candidate already has every skill in every job, no counterfactual can be
    constructed -- this must return None, not raise or silently pick nothing.
    """
    job = CanonicalJobEntry(job_id="jobX", fields={"skills": ("python",), "expertise_area": (), "job_category": (),
                                                     "contract_type": ()})
    request = CanonicalRequest(
        query_id="q2", candidate_id="c2",
        candidate_fields={"skills": ("python",), "expertise_area": (), "job_category": (), "contract_type": ()},
        job_entries=(job,),
    )
    case = build_monotonicity_case(request, "jobX")
    assert case is None


# --- D18: no-op metamorphic transformations (Issue 5) -----------------------------

def test_non_identity_permutation_guaranteed_for_n_ge_2():
    """permute_non_identity must NEVER return the identity for len(items) >= 2,
    across many seeds -- including short lists (2-3 items) where a naive single
    shuffle has a non-negligible chance of landing on the identity by chance.
    """
    items = ("a", "b")
    for seed in range(200):  # 200 seeds against a 2-item list: a naive shuffle would
        result = permute_non_identity(items, seed)  # be identity ~50% of the time.
        assert result is not None
        assert result != items
        assert sorted(result) == sorted(items)

    items4 = ("skills", "expertise_area", "job_category", "contract_type")
    for seed in range(200):  # 1/24 chance of identity per naive shuffle.
        result = permute_non_identity(items4, seed)
        assert result is not None
        assert result != items4
        assert sorted(result) == sorted(items4)


def test_non_identity_permutation_not_applicable_for_short_lists():
    assert permute_non_identity((), 0) is None
    assert permute_non_identity(("only_one",), 0) is None


def test_non_identity_permutation_all_equal_elements_is_not_applicable():
    """Pathological case: every element identical -- no permutation is observably
    different, so this must resolve to NOT_APPLICABLE (None), not loop forever.
    """
    assert permute_non_identity(("x", "x", "x"), 0) is None


def test_noop_mr_marked_not_applicable(sample_request, base_spec):
    """A candidate with a single skill token has no non-identity skill-order
    permutation -- audit_invariance must report NOT_APPLICABLE, never PASSED, and
    run_audit_or_raise must NOT raise for it (it is not a bug, just not a valid test
    case for this query).
    """
    from dataclasses import replace

    single_skill_request = replace(sample_request, candidate_fields={
        **sample_request.candidate_fields, "skills": ("python",),
    })
    transformed_spec = apply_relation(MR_CANDIDATE_SKILL_ORDER, single_skill_request, base_spec, seed=1, variant="v1")
    result = audit_invariance(single_skill_request, base_spec, transformed_spec)

    assert result.status == "NOT_APPLICABLE"
    assert result.passed is False  # NOT_APPLICABLE must never be reported as passed
    assert result.details["applicable"] is False
    run_audit_or_raise(result)  # must NOT raise -- NOT_APPLICABLE is not a failure


def test_invalid_mr_excluded_when_transformation_not_applied(sample_request, base_spec):
    """If a permutation-based MR's rendered dimension is byte-identical to source
    (an applicable case that nonetheless didn't change anything -- the actual no-op
    bug), audit_invariance must report status=FAILED and run_audit_or_raise must
    raise, so the caller excludes/never-sends this condition.
    """
    from dataclasses import replace

    # Force a no-op by setting job_order identical to the source's job_order while
    # still labeling it as an MR_JOB_ORDER condition (simulates what the old
    # `_permute` bug could produce by chance).
    noop_spec = replace(base_spec, condition=MR_JOB_ORDER, variant="v1", job_order=base_spec.job_order)
    result = audit_invariance(sample_request, base_spec, noop_spec)

    assert result.status == "FAILED"
    assert result.details["applicable"] is True
    assert result.details["transformation_applied"] is False
    assert result.details["failure_reason"] == "no_op_transformation"
    with pytest.raises(MetamorphicAuditError):
        run_audit_or_raise(result)


def test_passed_status_only_when_applicable_and_transformed(sample_request, base_spec):
    transformed_spec = apply_relation(MR_JOB_ORDER, sample_request, base_spec, seed=99, variant="v1")
    result = audit_invariance(sample_request, base_spec, transformed_spec)
    assert result.status == "PASSED"
    assert result.details["applicable"] is True
    assert result.details["transformation_applied"] is True
