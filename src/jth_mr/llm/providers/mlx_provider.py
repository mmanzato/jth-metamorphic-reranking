"""MLX provider extension point (Phase 28), for models run locally on Apple Silicon via
`mlx-lm` (e.g. future `gemma_local` / `qwen_local` entries in configs/models.yaml).

Disabled by default; the `mlx-lm` package and model weights are NOT installed or
downloaded by this project. When enabling this provider: `pip install mlx-lm`, set
`model_id` to a local path or an MLX-community HF repo id in configs/models.yaml, and
flip `enabled: true`. No other project code needs to change.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

from jth_mr.llm.base import LLMProvider, ModelConfig
from jth_mr.llm.schemas import RankingRequest, RankingResponse, validate_ranking
from jth_mr.utils.logging import get_logger

logger = get_logger("jth_mr.llm.providers.mlx")

_SCHEMA_INSTRUCTIONS = (
    '\n\nRespond with ONLY a JSON object of the exact form {"ranking": ["J01", "J02", ...]} '
    "and nothing else."
)


class MLXProvider(LLMProvider):
    def __init__(self):
        try:
            from mlx_lm import generate, load  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The 'mlx-lm' package is required for the MLX provider and is not installed. "
                "Install it with `pip install mlx-lm` (Apple Silicon only) before enabling an "
                "mlx model in configs/models.yaml."
            ) from exc
        self._generate = generate
        self._load = load
        self._cache: dict[str, tuple] = {}

    def _get_model(self, model_id: str):
        if model_id not in self._cache:
            logger.info("Loading local MLX model '%s' (first use only)...", model_id)
            self._cache[model_id] = self._load(model_id)
        return self._cache[model_id]

    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        start = time.monotonic()
        model, tokenizer = self._get_model(model_config.model_id)
        prompt = request.rendered_prompt + _SCHEMA_INSTRUCTIONS
        try:
            text = self._generate(model, tokenizer, prompt=prompt, max_tokens=model_config.max_output_tokens)
        except Exception as exc:  # noqa: BLE001
            latency = time.monotonic() - start
            logger.error("MLX generation failed for %s: %s", request.request_id, exc)
            return RankingResponse(
                request_id=request.request_id, ranking=[], raw_response=str(exc),
                model_requested=model_config.model_id, provider="mlx",
                utc_timestamp=datetime.now(timezone.utc).isoformat(), prompt_hash=request.prompt_hash,
                latency_seconds=latency, status="error", error_message=str(exc),
            )

        latency = time.monotonic() - start
        try:
            ranking = json.loads(text).get("ranking", [])
        except Exception:  # noqa: BLE001
            ranking = []
        valid, error_msg = validate_ranking(ranking, request.expected_tags)

        return RankingResponse(
            request_id=request.request_id, ranking=ranking, raw_response=text,
            model_requested=model_config.model_id, model_served=model_config.model_id,
            provider="mlx", utc_timestamp=datetime.now(timezone.utc).isoformat(),
            prompt_hash=request.prompt_hash, latency_seconds=latency,
            status="ok" if valid else "invalid_ranking", error_message=error_msg,
            estimated_cost_usd=0.0,  # local inference: no per-token API cost
        )
