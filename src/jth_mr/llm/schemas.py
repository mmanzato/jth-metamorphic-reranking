"""Provider-agnostic LLM request/response schemas (Phase 11-12).

A `RankingRequest` carries an already-fully-rendered prompt (built by
`src/jth_mr/prompts/builder.py` from the canonical semantic object plus whichever
metamorphic transformation is being applied) — providers never see candidate_id, raw
job_id, or any field outside the core professional allow-list (D1, D9).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class JobItem(BaseModel):
    """One job as it will be shown to the LLM: an opaque local tag (D9) plus only the
    core professional fields (D1), each an ordered list of tokens.
    """

    tag: str  # e.g. "J01" .. "J20" -- never the real job_id
    fields: dict[str, list[str]]


class RankingRequest(BaseModel):
    request_id: str  # local identifier: f"{query_id}__{condition}__{variant}__{replicate}"
    instruction_id: str  # e.g. "instruction_a" (source) or "instruction_b" (paraphrase)
    candidate_fields: dict[str, list[str]]
    jobs: list[JobItem]
    rendered_prompt: str
    expected_tags: list[str]  # exact set of tags that must appear exactly once in the response
    prompt_hash: str
    prompt_template_version: str


class RankingResponse(BaseModel):
    request_id: str
    ranking: list[str] = Field(default_factory=list)  # tags, most suitable first
    raw_response: Any = None
    model_requested: str
    model_served: str | None = None
    provider: str
    utc_timestamp: str
    provider_request_id: str | None = None
    prompt_hash: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    latency_seconds: float | None = None
    retry_count: int = 0
    status: str = "ok"  # "ok" | "error" | "invalid_ranking"
    error_message: str | None = None
    estimated_cost_usd: float | None = None
    accepted_api_params: dict[str, Any] = Field(default_factory=dict)


def validate_ranking(ranking: list[str], expected_tags: list[str]) -> tuple[bool, str | None]:
    """Local validation of an LLM's returned ranking (Phase 12): must contain every
    expected tag exactly once, and no unknown tag.
    """
    expected_set = set(expected_tags)
    if len(ranking) != len(expected_tags):
        return False, f"Expected {len(expected_tags)} tags, got {len(ranking)}."
    if len(set(ranking)) != len(ranking):
        return False, "Ranking contains duplicate tags."
    ranking_set = set(ranking)
    if ranking_set != expected_set:
        missing = expected_set - ranking_set
        unknown = ranking_set - expected_set
        return False, f"Missing tags: {sorted(missing)}; unknown tags: {sorted(unknown)}."
    return True, None
