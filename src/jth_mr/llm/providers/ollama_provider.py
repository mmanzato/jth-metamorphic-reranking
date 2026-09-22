"""Ollama provider extension point (Phase 28), for locally-served open-weight models
(e.g. a future `gpt_oss_local` entry in configs/models.yaml). Disabled by default; no
model is downloaded or served by this project. Talks to a local Ollama HTTP server
(default http://localhost:11434), which the user must install and run separately.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import requests

from jth_mr.llm.base import LLMProvider, ModelConfig
from jth_mr.llm.schemas import RankingRequest, RankingResponse, validate_ranking
from jth_mr.utils.logging import get_logger

logger = get_logger("jth_mr.llm.providers.ollama")

_SCHEMA_INSTRUCTIONS = (
    '\n\nRespond with ONLY a JSON object of the exact form {"ranking": ["J01", "J02", ...]} '
    "and nothing else."
)


class OllamaProvider(LLMProvider):
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url

    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        start = time.monotonic()
        payload = {
            "model": model_config.model_id,
            "prompt": request.rendered_prompt + _SCHEMA_INSTRUCTIONS,
            "stream": False,
            "format": "json",
        }
        if model_config.temperature is not None:
            payload["options"] = {"temperature": model_config.temperature}

        try:
            resp = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            latency = time.monotonic() - start
            logger.error("Ollama request failed for %s: %s", request.request_id, exc)
            return RankingResponse(
                request_id=request.request_id, ranking=[], raw_response=str(exc),
                model_requested=model_config.model_id, provider="ollama",
                utc_timestamp=datetime.now(timezone.utc).isoformat(), prompt_hash=request.prompt_hash,
                latency_seconds=latency, status="error", error_message=str(exc),
            )

        latency = time.monotonic() - start
        try:
            ranking = json.loads(data.get("response", "{}")).get("ranking", [])
        except Exception:  # noqa: BLE001
            ranking = []
        valid, error_msg = validate_ranking(ranking, request.expected_tags)

        return RankingResponse(
            request_id=request.request_id, ranking=ranking, raw_response=data,
            model_requested=model_config.model_id, model_served=data.get("model"),
            provider="ollama", utc_timestamp=datetime.now(timezone.utc).isoformat(),
            prompt_hash=request.prompt_hash,
            input_tokens=data.get("prompt_eval_count"), output_tokens=data.get("eval_count"),
            cached_tokens=0, latency_seconds=latency,
            status="ok" if valid else "invalid_ranking", error_message=error_msg,
            estimated_cost_usd=0.0,  # local inference: no per-token API cost
        )
