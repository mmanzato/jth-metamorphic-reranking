"""D48 (JBCS revision, E4): order/identifier decomposition of MR_JOB_ORDER."""

from __future__ import annotations

from jth_mr.metamorphic.audit import audit_invariance
from jth_mr.metamorphic.base import CanonicalJobEntry, CanonicalRequest, PresentationSpec
from jth_mr.metamorphic.invariance import (
    MR_ID_PERMUTATION,
    MR_JOB_ORDER,
    MR_JOB_ORDER_FIXED_ID,
    MR_NEUTRAL_ID,
    apply_relation,
    tag_of_job,
)
from jth_mr.prompts.builder import render_prompt
from jth_mr.prompts.templates import load_prompt_templates


def _request(n: int = 20) -> CanonicalRequest:
    jobs = tuple(
        CanonicalJobEntry(job_id=str(1000 + i), fields={"skills": (f"s{i}",), "expertise_area": ("it",),
                                                        "job_category": ("dev",), "contract_type": ("clt",)})
        for i in range(n)
    )
    return CanonicalRequest(query_id="q_1", candidate_id="c_1",
                            candidate_fields={"skills": ("s1", "s2"), "expertise_area": ("it",),
                                              "job_category": ("dev",), "contract_type": ("clt",)},
                            job_entries=jobs)


def _base(req: CanonicalRequest) -> PresentationSpec:
    return PresentationSpec(condition="source", variant="source", job_order=tuple(e.job_id for e in req.job_entries))


def test_factorial_design_is_consistent():
    req = _request()
    base = _base(req)
    jo = apply_relation(MR_JOB_ORDER, req, base, 101, "seed101")
    fixed = apply_relation(MR_JOB_ORDER_FIXED_ID, req, base, 101, "seed101")
    idp = apply_relation(MR_ID_PERMUTATION, req, base, 101, "seed101")

    # FIXED_ID shows jobs in the same order as MR_JOB_ORDER, with source tags.
    assert fixed.job_order == jo.job_order
    assert tag_of_job(fixed) == tag_of_job(base)
    # ID_PERM keeps source order, with the tags MR_JOB_ORDER gives each job.
    assert idp.job_order == base.job_order
    assert tag_of_job(idp) == tag_of_job(jo)
    assert tag_of_job(idp) != tag_of_job(base)

    for spec in (fixed, idp):
        result = audit_invariance(req, base, spec)
        assert result.status == "PASSED", result.details


def test_neutral_tags_pass_audit_and_render():
    req = _request()
    base = _base(req)
    neu = apply_relation(MR_NEUTRAL_ID, req, base, 7, "v1")
    assert audit_invariance(req, base, neu).status == "PASSED"
    tags = neu.job_tags
    assert len(set(tags)) == 20 and all(len(t) == 3 and t[0] == "X" and t[1:].isdigit() for t in tags)
    prompt, items, tag_map = render_prompt(req, neu, load_prompt_templates())
    assert [i.tag for i in items] == list(tags)
    assert tag_map == {t: j for t, j in zip(tags, neu.job_order)}
    assert "J01" not in prompt and f"\"{tags[0]}\"" in prompt


def test_default_rendering_unchanged():
    req = _request()
    base = _base(req)
    prompt, items, tag_map = render_prompt(req, base, load_prompt_templates())
    assert [i.tag for i in items] == [f"J{i:02d}" for i in range(1, 21)]


def test_audit_rejects_fixed_id_that_moves_a_tag():
    from dataclasses import replace

    req = _request()
    base = _base(req)
    fixed = apply_relation(MR_JOB_ORDER_FIXED_ID, req, base, 101, "seed101")
    broken = replace(fixed, job_tags=tuple(reversed(fixed.job_tags)))
    assert audit_invariance(req, base, broken).status == "FAILED"
