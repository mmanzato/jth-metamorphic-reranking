"""Anthropic provider extension point (Phase 28). Disabled in configs/models.yaml until
a specific Claude model is designated for this study. Structurally ready: once enabled,
only `configs/models.yaml` needs a `model_id` and `enabled: true` -- no other project
code changes.

Requires the optional `anthropic` package (`pip install -e ".[anthropic]"` or
`uv sync --extra anthropic`).
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

from anthropic import Anthropic

from jth_mr.llm.base import LLMProvider, ModelConfig
from jth_mr.llm.schemas import RankingRequest, RankingResponse, validate_ranking
from jth_mr.utils.logging import get_logger

logger = get_logger("jth_mr.llm.providers.anthropic")

_SCHEMA_INSTRUCTIONS = (
    "\n\nRespond with ONLY a JSON object of the exact form "
    '{"ranking": ["J01", "J02", ...]} and nothing else.'
)


class AnthropicProvider(LLMProvider):
    """The API key is only required at the first actual `rank()` call, not at
    construction time -- see OpenAIProvider for the same pattern and rationale.
    """

    def __init__(self):
        self._client: Anthropic | None = None

    def _get_client(self) -> Anthropic:
        if self._client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in.")
            self._client = Anthropic(api_key=api_key)
        return self._client

    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        start = time.monotonic()
        kwargs: dict = {
            "model": model_config.model_id,
            "max_tokens": model_config.max_output_tokens,
            "messages": [{"role": "user", "content": request.rendered_prompt + _SCHEMA_INSTRUCTIONS}],
        }
        accepted_params = dict(kwargs)
        accepted_params.pop("messages")
        if model_config.temperature is not None:
            kwargs["temperature"] = model_config.temperature
            accepted_params["temperature"] = model_config.temperature

        try:
            resp = self._get_client().messages.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            latency = time.monotonic() - start
            logger.error("Anthropic request failed for %s: %s", request.request_id, exc)
            return RankingResponse(
                request_id=request.request_id, ranking=[], raw_response=str(exc),
                model_requested=model_config.model_id, provider="anthropic",
                utc_timestamp=datetime.now(timezone.utc).isoformat(), prompt_hash=request.prompt_hash,
                latency_seconds=latency, status="error", error_message=str(exc),
                accepted_api_params=accepted_params,
            )

        latency = time.monotonic() - start
        text = "".join(block.text for block in resp.content if getattr(block, "type", None) == "text")
        try:
            ranking = json.loads(text).get("ranking", [])
        except Exception:  # noqa: BLE001
            ranking = []

        valid, error_msg = validate_ranking(ranking, request.expected_tags)
        input_tokens = getattr(resp.usage, "input_tokens", None)
        output_tokens = getattr(resp.usage, "output_tokens", None)
        cached_tokens = getattr(resp.usage, "cache_read_input_tokens", None)
        cost = None
        if input_tokens is not None and output_tokens is not None:
            cost = self.estimate_cost_usd(input_tokens, output_tokens, cached_tokens or 0, model_config)

        return RankingResponse(
            request_id=request.request_id, ranking=ranking,
            raw_response=resp.model_dump() if hasattr(resp, "model_dump") else str(resp),
            model_requested=model_config.model_id, model_served=getattr(resp, "model", None),
            provider="anthropic", utc_timestamp=datetime.now(timezone.utc).isoformat(),
            provider_request_id=getattr(resp, "id", None), prompt_hash=request.prompt_hash,
            input_tokens=input_tokens, output_tokens=output_tokens, cached_tokens=cached_tokens,
            latency_seconds=latency, status="ok" if valid else "invalid_ranking", error_message=error_msg,
            estimated_cost_usd=cost, accepted_api_params=accepted_params,
        )
