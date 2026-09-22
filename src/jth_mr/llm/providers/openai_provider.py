"""OpenAI provider, using the Responses API with Structured Outputs (Phase 12).

D10: `reasoning_effort` is requested as configured (default "none" for gpt-5.6-luna,
since this experiment measures ranking behavior, not chain-of-thought reasoning), but
`temperature` is NEVER assumed to be supported -- if the configured model rejects it,
the provider retries once without it and records which parameters were actually
accepted in `RankingResponse.accepted_api_params`, rather than guessing.

No web tools, no browsing, no external retrieval, no tool calls are ever attached to
the request. `store=False` is passed to disable server-side conversation storage where
supported (D9 / task Phase 12 privacy requirements).
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

from openai import APIStatusError, OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from jth_mr.llm.base import LLMProvider, ModelConfig
from jth_mr.llm.schemas import RankingRequest, RankingResponse, validate_ranking
from jth_mr.utils.logging import get_logger

logger = get_logger("jth_mr.llm.providers.openai")

_RANKING_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "ranking": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["ranking"],
    "additionalProperties": False,
}


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


class OpenAIProvider(LLMProvider):
    """The API key is only required at the first actual `rank()` call, not at
    construction time -- this lets `--dry-run` cost-estimate flows (which build a
    provider instance just to reach the estimate) work without any credentials
    configured yet.
    """

    def __init__(self):
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        if self._client is None:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")
            self._client = OpenAI(api_key=api_key)
        return self._client

    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        retry_count = 0
        accepted_params: dict = {}

        @retry(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(5),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            reraise=True,
        )
        def _call(include_temperature: bool):
            nonlocal retry_count, accepted_params
            kwargs: dict = {
                "model": model_config.model_id,
                "input": [{"role": "user", "content": request.rendered_prompt}],
                "max_output_tokens": model_config.max_output_tokens,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "job_ranking_v1",
                        "schema": _RANKING_JSON_SCHEMA,
                        "strict": True,
                    }
                },
                "store": not model_config.disable_server_side_storage,
            }
            if model_config.reasoning_effort and model_config.reasoning_effort != "none":
                kwargs["reasoning"] = {"effort": model_config.reasoning_effort}
            elif model_config.reasoning_effort == "none":
                kwargs["reasoning"] = {"effort": "none"}
            if include_temperature and model_config.temperature is not None:
                kwargs["temperature"] = model_config.temperature

            accepted_params = {k: v for k, v in kwargs.items() if k not in ("input",)}
            return self._get_client().responses.create(**kwargs)

        start = time.monotonic()
        try:
            try:
                resp = _call(include_temperature=True)
            except Exception as exc:  # noqa: BLE001 - provider-specific fallback, deliberately broad
                msg = str(exc).lower()
                if model_config.temperature is not None and "temperature" in msg:
                    logger.warning(
                        "Model %s rejected 'temperature'; retrying without it and recording the omission.",
                        model_config.model_id,
                    )
                    resp = _call(include_temperature=False)
                else:
                    raise
        except Exception as exc:  # noqa: BLE001
            latency = time.monotonic() - start
            logger.error("OpenAI request failed for %s: %s", request.request_id, exc)
            return RankingResponse(
                request_id=request.request_id,
                ranking=[],
                raw_response=str(exc),
                model_requested=model_config.model_id,
                provider="openai",
                utc_timestamp=datetime.now(timezone.utc).isoformat(),
                prompt_hash=request.prompt_hash,
                latency_seconds=latency,
                retry_count=retry_count,
                status="error",
                error_message=str(exc),
                accepted_api_params=accepted_params,
            )

        latency = time.monotonic() - start

        try:
            payload = json.loads(resp.output_text)
            ranking = payload.get("ranking", [])
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to parse structured output for %s: %s", request.request_id, exc)
            ranking = []

        usage = getattr(resp, "usage", None)
        input_tokens = getattr(usage, "input_tokens", None) if usage else None
        output_tokens = getattr(usage, "output_tokens", None) if usage else None
        cached_tokens = None
        if usage is not None:
            details = getattr(usage, "input_tokens_details", None)
            cached_tokens = getattr(details, "cached_tokens", None) if details else None

        valid, error_msg = validate_ranking(ranking, request.expected_tags)
        status = "ok" if valid else "invalid_ranking"
        if not valid:
            logger.warning("Invalid ranking for %s: %s", request.request_id, error_msg)

        cost = None
        if input_tokens is not None and output_tokens is not None:
            cost = self.estimate_cost_usd(input_tokens, output_tokens, cached_tokens or 0, model_config)

        return RankingResponse(
            request_id=request.request_id,
            ranking=ranking,
            raw_response=resp.model_dump() if hasattr(resp, "model_dump") else str(resp),
            model_requested=model_config.model_id,
            model_served=getattr(resp, "model", None),
            provider="openai",
            utc_timestamp=datetime.now(timezone.utc).isoformat(),
            provider_request_id=getattr(resp, "id", None),
            prompt_hash=request.prompt_hash,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            latency_seconds=latency,
            retry_count=retry_count,
            status=status,
            error_message=error_msg,
            estimated_cost_usd=cost,
            accepted_api_params=accepted_params,
        )
