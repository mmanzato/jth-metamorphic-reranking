"""Deterministic dummy provider for unit tests and pipeline smoke tests.

Never used for reported results. Produces a reproducible pseudo-ranking derived only
from the request's `prompt_hash`, so re-running the same request yields the same
ranking (useful for testing checkpointing/resume behavior) while different prompts
(e.g. under a metamorphic transformation) yield different, still-deterministic,
rankings -- useful for exercising the robustness-metric code paths in tests without
any network access or cost.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone

from jth_mr.llm.base import LLMProvider, ModelConfig
from jth_mr.llm.schemas import RankingRequest, RankingResponse


class DummyProvider(LLMProvider):
    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        rng = random.Random(request.prompt_hash)
        ranking = list(request.expected_tags)
        rng.shuffle(ranking)

        input_tokens = len(request.rendered_prompt.split())
        output_tokens = len(ranking) * 2

        return RankingResponse(
            request_id=request.request_id,
            ranking=ranking,
            raw_response={"ranking": ranking},
            model_requested=model_config.model_id,
            model_served=model_config.model_id,
            provider="dummy",
            utc_timestamp=datetime.now(timezone.utc).isoformat(),
            provider_request_id=None,
            prompt_hash=request.prompt_hash,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=0,
            latency_seconds=0.0,
            retry_count=0,
            status="ok",
            estimated_cost_usd=self.estimate_cost_usd(input_tokens, output_tokens, 0, model_config),
            accepted_api_params={},
        )
