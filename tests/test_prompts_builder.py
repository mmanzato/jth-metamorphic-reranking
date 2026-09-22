"""Tests for src/jth_mr/prompts/builder.py (Phase 30: prompt rendering + D1/D9 privacy
guarantees).
"""

from __future__ import annotations

from jth_mr.metamorphic.base import CanonicalJobEntry, CanonicalRequest, PresentationSpec
from jth_mr.prompts.builder import build_ranking_request, render_prompt
from jth_mr.prompts.templates import PromptTemplates

TEMPLATES = PromptTemplates(
    template_version="test-v1",
    instruction_a_text="Rank the jobs.",
    instruction_b_text="Order the jobs by fit.",
    schema_description='Return {"ranking": [...]}.',
    missing_placeholder_text="Not provided",
)


def _make_request() -> CanonicalRequest:
    jobs = [
        CanonicalJobEntry(job_id="realjobid-001", fields={
            "skills": ("python", "sql"), "expertise_area": ("data",),
            "job_category": ("analyst",), "contract_type": ("permanent",),
        }),
        CanonicalJobEntry(job_id="realjobid-002", fields={
            "skills": ("java",), "expertise_area": ("backend",),
            "job_category": ("engineer",), "contract_type": ("freelance",),
        }),
    ]
    return CanonicalRequest(
        query_id="q1", candidate_id="realcandidateid-999",
        candidate_fields={
            "skills": ("python", "aws"), "expertise_area": ("data",),
            "job_category": ("analyst",), "contract_type": ("permanent",),
        },
        job_entries=tuple(jobs),
    )


def _base_spec(request: CanonicalRequest) -> PresentationSpec:
    return PresentationSpec(condition="source", variant="source",
                             job_order=tuple(e.job_id for e in request.job_entries))


def test_prompt_never_contains_real_job_id_or_candidate_id():
    """D9: real IDs must never appear in the rendered prompt text -- only opaque
    J01/J02 tags.
    """
    request = _make_request()
    spec = _base_spec(request)
    prompt, job_items, tag_map = render_prompt(request, spec, TEMPLATES)
    assert "realjobid-001" not in prompt
    assert "realjobid-002" not in prompt
    assert "realcandidateid-999" not in prompt
    assert tag_map == {"J01": "realjobid-001", "J02": "realjobid-002"}


def test_prompt_contains_expected_job_tags():
    request = _make_request()
    spec = _base_spec(request)
    prompt, job_items, tag_map = render_prompt(request, spec, TEMPLATES)
    assert "J01" in prompt
    assert "J02" in prompt
    assert [item.tag for item in job_items] == ["J01", "J02"]


def test_serialization_variants_carry_same_semantic_content():
    """MR_SERIALIZATION changes ONLY the format, not the field values -- both
    renderings must expose the same skill tokens somewhere in the text.
    """
    from dataclasses import replace

    request = _make_request()
    spec = _base_spec(request)
    structured_prompt, _, _ = render_prompt(request, spec, TEMPLATES)
    json_spec = replace(spec, serialization="compact_json")
    json_prompt, _, _ = render_prompt(request, json_spec, TEMPLATES)

    for token in ["python", "aws", "java", "analyst", "engineer"]:
        assert token in structured_prompt
        assert token in json_prompt
    assert structured_prompt != json_prompt


def test_build_ranking_request_expected_tags_match_job_count():
    request = _make_request()
    spec = _base_spec(request)
    ranking_request, tag_map = build_ranking_request("req1", request, spec, TEMPLATES)
    assert ranking_request.expected_tags == ["J01", "J02"]
    assert ranking_request.request_id == "req1"
    assert len(ranking_request.prompt_hash) > 0


def test_missing_field_omitted_vs_explicit_placeholder():
    from dataclasses import replace

    jobs = [CanonicalJobEntry(job_id="j1", fields={
        "skills": ("python",), "expertise_area": (), "job_category": ("analyst",), "contract_type": (),
    })]
    request = CanonicalRequest(
        query_id="q2", candidate_id="c2",
        candidate_fields={"skills": ("python",), "expertise_area": (), "job_category": (), "contract_type": ()},
        job_entries=tuple(jobs),
    )
    spec = _base_spec(request)
    omitted_prompt, _, _ = render_prompt(request, spec, TEMPLATES)
    placeholder_spec = replace(spec, missing_field_style="explicit_placeholder")
    placeholder_prompt, _, _ = render_prompt(request, placeholder_spec, TEMPLATES)

    assert "Not provided" not in omitted_prompt
    assert "Not provided" in placeholder_prompt
