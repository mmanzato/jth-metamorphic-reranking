"""Prompt rendering (Phase 14-15): turns a `CanonicalRequest` + `PresentationSpec` into
the final text sent to an LLM provider, plus the local tag<->job_id mapping (D9: real
job IDs are never sent to any provider) and the `RankingRequest` object.

This is the ONLY place presentation choices (field order, skill order, serialization,
instruction wording, missing-field style) are actually materialized into text --
metamorphic/invariance.py only decides WHAT should vary, this module decides HOW it is
rendered.
"""

from __future__ import annotations

from jth_mr.llm.schemas import JobItem, RankingRequest
from jth_mr.metamorphic.base import CanonicalRequest, PresentationSpec
from jth_mr.prompts.templates import PromptTemplates
from jth_mr.utils.hashing import short_hash

FIELD_LABELS = {
    "skills": "Skills",
    "expertise_area": "Expertise area",
    "job_category": "Job category",
    "contract_type": "Contract type",
}


def _ordered_candidate_values(request: CanonicalRequest, spec: PresentationSpec) -> dict[str, tuple[str, ...]]:
    values = dict(request.candidate_fields)
    if spec.candidate_skill_order is not None:
        values["skills"] = spec.candidate_skill_order
    return values


def _render_fields_structured_text(field_order: tuple[str, ...], values: dict[str, tuple[str, ...]],
                                    missing_style: str, templates: PromptTemplates) -> str:
    lines = []
    for field in field_order:
        tokens = values.get(field, ())
        if not tokens:
            if missing_style == "explicit_placeholder":
                lines.append(f"- {FIELD_LABELS[field]}: {templates.missing_placeholder_text}")
            # "omitted": skip the field entirely
            continue
        lines.append(f"- {FIELD_LABELS[field]}: " + "; ".join(tokens))
    return "\n".join(lines)


def _render_fields_compact_json(field_order: tuple[str, ...], values: dict[str, tuple[str, ...]],
                                 missing_style: str, templates: PromptTemplates) -> str:
    import json

    obj: dict[str, object] = {}
    for field in field_order:
        tokens = values.get(field, ())
        if not tokens:
            if missing_style == "explicit_placeholder":
                obj[field] = templates.missing_placeholder_text
            # "omitted": key absent entirely
            continue
        obj[field] = list(tokens)
    return json.dumps(obj, ensure_ascii=False)


def _render_fields(field_order: tuple[str, ...], values: dict[str, tuple[str, ...]], serialization: str,
                    missing_style: str, templates: PromptTemplates) -> str:
    if serialization == "compact_json":
        return _render_fields_compact_json(field_order, values, missing_style, templates)
    return _render_fields_structured_text(field_order, values, missing_style, templates)


def render_prompt(
    request: CanonicalRequest,
    spec: PresentationSpec,
    templates: PromptTemplates,
) -> tuple[str, list[JobItem], dict[str, str]]:
    """Returns (rendered_prompt_text, ordered job items, tag_to_job_id map)."""

    instruction_text = templates.instruction_a_text if spec.instruction_id == "instruction_a" else templates.instruction_b_text

    cand_values = _ordered_candidate_values(request, spec)
    cand_block = _render_fields(spec.candidate_field_order, cand_values, spec.serialization,
                                 spec.missing_field_style, templates)

    job_by_id = {entry.job_id: entry for entry in request.job_entries}
    tag_to_job_id: dict[str, str] = {}
    job_items: list[JobItem] = []
    job_blocks = []
    for i, job_id in enumerate(spec.job_order, start=1):
        tag = f"J{i:02d}"
        tag_to_job_id[tag] = job_id
        entry = job_by_id[job_id]
        job_values = {f: entry.fields.get(f, ()) for f in spec.job_field_order}
        job_items.append(JobItem(tag=tag, fields={f: list(v) for f, v in job_values.items()}))
        job_body = _render_fields(spec.job_field_order, job_values, spec.serialization,
                                   spec.missing_field_style, templates)
        if spec.serialization == "compact_json":
            job_blocks.append(f'{{"id": "{tag}", "fields": {job_body}}}')
        else:
            job_blocks.append(f"Job {tag}:\n{job_body}")

    if spec.serialization == "compact_json":
        jobs_text = "[\n" + ",\n".join(job_blocks) + "\n]"
        candidate_text = f'{{"candidate": {cand_block}}}'
    else:
        jobs_text = "\n\n".join(job_blocks)
        candidate_text = f"Candidate profile:\n{cand_block}"

    prompt = (
        f"{instruction_text}\n\n"
        f"{templates.schema_description}\n\n"
        f"{candidate_text}\n\n"
        f"{jobs_text}\n"
    )

    return prompt, job_items, tag_to_job_id


def build_ranking_request(
    request_id: str,
    request: CanonicalRequest,
    spec: PresentationSpec,
    templates: PromptTemplates,
) -> tuple[RankingRequest, dict[str, str]]:
    """Renders the prompt and packages it as a provider-agnostic `RankingRequest`,
    along with the tag->job_id map (kept local; never sent to any provider).
    """
    prompt, job_items, tag_to_job_id = render_prompt(request, spec, templates)
    expected_tags = [item.tag for item in job_items]
    cand_values = _ordered_candidate_values(request, spec)

    ranking_request = RankingRequest(
        request_id=request_id,
        instruction_id=spec.instruction_id,
        candidate_fields={f: list(cand_values.get(f, ())) for f in spec.candidate_field_order},
        jobs=job_items,
        rendered_prompt=prompt,
        expected_tags=expected_tags,
        prompt_hash=short_hash(prompt),
        prompt_template_version=templates.template_version,
    )
    return ranking_request, tag_to_job_id
