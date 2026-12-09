"""Anthropic provider (D48, JBCS revision): Claude Haiku 5.5 replaces Gemini 3.8 Flash.

Design mirrors OpenAIProvider (GPT-5.6 Luna) so the two commercial conditions differ
as little as possible:

- the rendered prompt is sent byte-identical to every other provider (no appended
  format instructions -- the pre-D48 stub appended a "J01" example, now removed);
- native structured output (`output_config.format`, JSON schema) with the SAME schema
  as OpenAIProvider (`{"ranking": [string, ...]}`), validated locally afterwards;
- thinking disabled (`{"type": "disabled"}`, accepted on Haiku 5.5 at its default
  effort `medium`), mirroring Luna's `reasoning_effort=none`;
- no temperature/top_p/top_k: Claude models reject non-default sampling values, so the
  model's default sampling is used and recorded as such (as for Gemini, D45);
- the SDK's built-in retry handles 429/5xx (max_retries=5); a refusal or truncation
  stop_reason is recorded as an invalid response, never repaired.

Requires the optional `anthropic` package (`uv sync --extra anthropic`).
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

import anthropic

from jth_mr.llm.base import LLMProvider, ModelConfig
from jth_mr.llm.schemas import RankingRequest, RankingResponse, validate_ranking
from jth_mr.utils.logging import get_logger

logger = get_logger("jth_mr.llm.providers.anthropic")

# Identical to OpenAIProvider._RANKING_JSON_SCHEMA (D48: matched commercial conditions).
_RANKING_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "ranking": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["ranking"],
    "additionalProperties": False,
}


class AnthropicProvider(LLMProvider):
    """The API key is only required at the first actual `rank()` call (dry-run cost
    estimates work without credentials), matching OpenAIProvider.
    """

    def __init__(self):
        self._client: anthropic.Anthropic | None = None

    def _get_client(self) -> anthropic.Anthropic:
        if self._client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in.")
            self._client = anthropic.Anthropic(max_retries=5)
        return self._client

    def _error(self, request, model_config, start, params, exc_or_msg, status="error", raw=None):
        msg = str(exc_or_msg)
        return RankingResponse(
            request_id=request.request_id, ranking=[], raw_response=raw if raw is not None else msg,
            model_requested=model_config.model_id, provider="anthropic",
            utc_timestamp=datetime.now(timezone.utc).isoformat(), prompt_hash=request.prompt_hash,
            latency_seconds=time.monotonic() - start, status=status, error_message=msg,
            accepted_api_params=params,
        )

    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        start = time.monotonic()
        kwargs: dict = {
            "model": model_config.model_id,
            "max_tokens": model_config.max_output_tokens,
            "messages": [{"role": "user", "content": request.rendered_prompt}],
            "thinking": {"type": "disabled"},
            "output_config": {"format": {"type": "json_schema", "schema": _RANKING_JSON_SCHEMA}},
        }
        params = {k: v for k, v in kwargs.items() if k != "messages"}
        params["sampling_parameters"] = "model_default"

        try:
            resp = self._get_client().messages.create(**kwargs)
        except anthropic.APIError as exc:
            logger.error("Anthropic request failed for %s: %s", request.request_id, exc)
            return self._error(request, model_config, start, params, exc)

        latency = time.monotonic() - start
        raw = resp.model_dump()
        params["provider_request_id"] = getattr(resp, "_request_id", None)
        if resp.stop_reason in ("refusal", "max_tokens"):
            return self._error(request, model_config, start, params,
                               f"stop_reason={resp.stop_reason}", status="invalid_ranking", raw=raw)

        text = "".join(b.text for b in resp.content if b.type == "text")
        try:
            ranking = json.loads(text).get("ranking", [])
            parse_error = None
        except (json.JSONDecodeError, AttributeError) as exc:
            ranking, parse_error = [], f"JSON parse failed: {exc}"

        valid, error_msg = validate_ranking(ranking, request.expected_tags)
        usage = resp.usage
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        cached_tokens = getattr(usage, "cache_read_input_tokens", None)
        cost = None
        if input_tokens is not None and output_tokens is not None:
            cost = self.estimate_cost_usd(input_tokens, output_tokens, cached_tokens or 0, model_config)

        return RankingResponse(
            request_id=request.request_id, ranking=ranking, raw_response=raw,
            model_requested=model_config.model_id, model_served=getattr(resp, "model", None),
            provider="anthropic", utc_timestamp=datetime.now(timezone.utc).isoformat(),
            provider_request_id=getattr(resp, "id", None), prompt_hash=request.prompt_hash,
            input_tokens=input_tokens, output_tokens=output_tokens, cached_tokens=cached_tokens,
            latency_seconds=latency, status="ok" if valid else "invalid_ranking",
            error_message=parse_error or error_msg, estimated_cost_usd=cost, accepted_api_params=params,
        )
