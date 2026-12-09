"""Gemini 3.8 Flash provider, using the Google Gen AI Python SDK's `generate_content`
API with native structured JSON output (D45).

**Credential handling**: the API key is read ONLY from the `GEMINI_API_KEY`
environment variable, at first use (never at construction, so `--dry-run` cost-
estimate flows work without credentials configured). The key value is NEVER
logged, printed, serialized into any response/manifest/report, or included in any
exception message this module raises itself -- only presence is logged
("Gemini credential detected: yes/no"). If the underlying SDK's own exception
message happens to echo request details, this module does not add to that risk by
re-logging the raw exception body from an auth failure; only `exc.code`/`exc.status`
(never `exc.response`/raw payload) are logged on error.

**API surface (D45)**: `client.models.generate_content` (the "legacy" but "fully
supported" surface), not the newer `client.interactions.create` -- chosen because
the installed SDK (`google-genai==2.25.0`) backs `generate_content` with a mature,
fully-typed `GenerateContentConfig`/`GenerateContentResponse` Pydantic model family
(verified directly via `model_fields`, not assumed from documentation), while
`interactions.create`'s signature is a generic, untyped `**body: Any` passthrough in
this SDK version. Full tradeoff record: D45.

**Generation configuration (frozen before any Gemini result was examined, D45)**:
`thinking_level="low"` (the lowest level `gemini-3.8-flash` actually supports --
`minimal` returns an API error for this model). `temperature`/`top_p`/`top_k` are
NEVER explicitly set, per current Gemini 3.8 migration guidance and this project's
standing principle (D26/D35/D40) that generation policy is never inherited across
model families -- the model's own defaults are used, recorded as
`sampling_parameters: "model_default"`. This condition is "Gemini 3.8 Flash with
low thinking under native structured-output generation," never "non-thinking."

**Structured output**: the response schema constrains `ranking` to an array of
EXACTLY `len(expected_tags)` items (`min_items`/`max_items`), each item an `enum`
of the exact supplied tags -- verified directly that Gemini's `Schema` type has no
`unique_items` field, so duplicate-tag prevention is NOT schema-enforced here and
relies entirely on the project's existing `validate_ranking()`, exactly as it
already does for every other provider. No post-hoc repair.

**Semantic prompt preservation**: `request.rendered_prompt` (the frozen, already-
built prompt string) is sent as the entire `contents` -- no system_instruction, no
Gemini-specific rewriting. `request.prompt_hash` (the frozen semantic-prompt hash)
is recorded verbatim in `accepted_api_params["semantic_prompt_hash"]`, distinguished
from Gemini's own `model_version`/`response_id` (API-side metadata, not prompt
content) -- the same semantic-vs-serialization distinction already established for
Gemma 3/GPT-OSS (D34 item 4).
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from jth_mr.llm.base import LLMProvider, ModelConfig
from jth_mr.llm.schemas import RankingRequest, RankingResponse, validate_ranking
from jth_mr.utils.config import find_project_root, load_config
from jth_mr.utils.logging import get_logger
from jth_mr.utils.seeds import derive_seed

logger = get_logger("jth_mr.llm.providers.gemini")

# D45: frozen before any Gemini result was examined. Never inherited from another
# model family (D26/D35/D40's standing principle).
GEMINI_THINKING_LEVEL = "low"

# D45: standard-tier pricing, re-verified against ai.google.dev/gemini-api/docs/pricing
# at integration time, valid through 2026-12-31. Thinking tokens are billed as output.
GEMINI_PRICE_USD_PER_MILLION = {"input": 0.75, "output": 3.75}

_PAID_TRAFFIC_TYPE = "ON_DEMAND"  # must never be ON_DEMAND_PRIORITY (no Priority tier used)


def _is_retryable(exc: BaseException) -> bool:
    """Narrow retry policy (item 13): only transient infrastructure/API failures --
    429, documented transient 5xx, or a network timeout/connection failure. NEVER
    retries a structurally invalid ranking (that is a scientific result, not an
    infrastructure failure) -- handled entirely separately, outside this decorator.
    """
    try:
        from google.genai import errors
    except ImportError:
        return False
    if isinstance(exc, errors.APIError):
        return exc.code == 429 or exc.code >= 500
    # Network-level failures (httpx timeout/connection error) surface as generic
    # exceptions from the underlying transport; matched narrowly by class name to
    # avoid importing httpx as a hard dependency of this module.
    return type(exc).__name__ in ("ConnectError", "ConnectTimeout", "ReadTimeout", "TimeoutException")


class GeminiProvider(LLMProvider):
    def __init__(self):
        self._client = None
        self._credential_checked = False
        # D27 seed schedule, reused identically: the single frozen experiment seed
        # (configs/experiment.yaml: random_seed), read once here exactly the same way
        # MLXProvider/GemmaProvider/GptOssProvider read it -- never hardcoded.
        root = find_project_root()
        exp_cfg = load_config("experiment", root)
        self._base_seed = exp_cfg["random_seed"]

    def _get_client(self):
        if self._client is None:
            from google import genai

            api_key = os.environ.get("GEMINI_API_KEY")
            if not self._credential_checked:
                logger.info("Gemini credential detected: %s", "yes" if api_key else "no")
                self._credential_checked = True
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add it to .env before enabling a gemini model."
                )
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _build_schema(self, expected_tags: list[str]):
        from google.genai import types

        n = len(expected_tags)
        return types.Schema(
            type="OBJECT",
            properties={
                "ranking": types.Schema(
                    type="ARRAY",
                    items=types.Schema(type="STRING", enum=list(expected_tags)),
                    min_items=n,
                    max_items=n,
                ),
            },
            required=["ranking"],
        )

    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        from google.genai import types

        start = time.monotonic()
        client = self._get_client()

        # D27 seed schedule, reused identically: request_id already disambiguates
        # model + query_id + condition + variant + replicate. Passed to Gemini's
        # `seed` config field as a best-effort reproducibility control (D45 -- Google
        # does not guarantee determinism even with a fixed seed; documented, not
        # claimed as guaranteed).
        #
        # D45 integration finding: derive_seed() returns an unsigned 32-bit value
        # (up to 2**32-1), but Gemini's generation_config.seed is a protobuf
        # TYPE_INT32 (SIGNED, max 2**31-1) -- verified live: a derived seed above
        # that bound was rejected with a 400 INVALID_ARGUMENT
        # ("Invalid value at 'generation_config.seed' (TYPE_INT32)"). Reduced modulo
        # 2**31 HERE, in this provider only -- derive_seed() itself is a shared,
        # frozen utility used by unrelated stochastic operations project-wide and is
        # not changed. This remains a deterministic, reproducible function of the
        # same derived seed; the ~50% narrower space is negligible collision risk at
        # this project's request volumes (thousands, not billions).
        seed = derive_seed(self._base_seed, "gemini_generation", request.request_id) % (2**31)

        schema = self._build_schema(request.expected_tags)
        config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            response_mime_type="application/json",
            response_schema=schema,
            seed=seed,
            # temperature/top_p/top_k intentionally NOT set (D45) -- model defaults.
        )

        accepted_params = {
            "model_id": model_config.model_id,
            "thinking_level": GEMINI_THINKING_LEVEL,
            "sampling_parameters": "model_default",
            "seed": seed,
            "semantic_prompt_hash": request.prompt_hash,
        }

        # attempt_count tracks every invocation of _call(); retry_count (below, after
        # the try/except) is derived as attempt_count - 1, so an original attempt
        # that fails and is NOT retried (e.g. a non-retryable 400) correctly reports
        # retry_count=0 -- retry_count means "how many retries happened," not "how
        # many attempts were made."
        attempt_count = 0

        @retry(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(5),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            reraise=True,
        )
        def _call():
            nonlocal attempt_count
            attempt_count += 1
            return client.models.generate_content(
                model=model_config.model_id,
                contents=request.rendered_prompt,
                config=config,
            )

        try:
            resp = _call()
        except Exception as exc:  # noqa: BLE001
            retry_count = max(attempt_count - 1, 0)
            latency = time.monotonic() - start
            code = getattr(exc, "code", None)
            status = getattr(exc, "status", None)
            # Deliberately log only code/status/type -- never exc.response or the raw
            # payload, which could (in principle) echo request content back.
            logger.error(
                "Gemini request failed for %s (code=%s status=%s type=%s)",
                request.request_id, code, status, type(exc).__name__,
            )
            return RankingResponse(
                request_id=request.request_id, ranking=[], raw_response=f"{type(exc).__name__}: code={code}",
                model_requested=model_config.model_id, provider="gemini",
                utc_timestamp=datetime.now(timezone.utc).isoformat(), prompt_hash=request.prompt_hash,
                latency_seconds=latency, retry_count=retry_count, status="error",
                error_message=f"{type(exc).__name__} (code={code}, status={status})",
                accepted_api_params=accepted_params,
            )

        retry_count = max(attempt_count - 1, 0)
        latency = time.monotonic() - start

        ranking: list[str] = []
        parsed = None
        parse_error = None
        try:
            text = resp.text
            if text is None:
                raise ValueError("response.text is None (no candidate content returned)")
            parsed = json.loads(text.strip())
            ranking = parsed.get("ranking", []) if isinstance(parsed, dict) else []
        except Exception as exc:  # noqa: BLE001
            parse_error = f"JSON parse failed: {exc}"

        valid, validation_error = validate_ranking(ranking, request.expected_tags)
        status = "ok" if (valid and parse_error is None) else "invalid_ranking"
        error_msg = parse_error or validation_error
        if status != "ok":
            logger.warning("Invalid ranking for %s: %s", request.request_id, error_msg)

        usage = getattr(resp, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        visible_output_tokens = getattr(usage, "candidates_token_count", None) if usage else None
        thinking_tokens = getattr(usage, "thoughts_token_count", None) if usage else None
        cached_tokens = getattr(usage, "cached_content_token_count", None) if usage else None
        total_tokens = getattr(usage, "total_token_count", None) if usage else None
        traffic_type = getattr(usage, "traffic_type", None)

        accepted_params["model_version"] = getattr(resp, "model_version", None)
        accepted_params["response_id"] = getattr(resp, "response_id", None)
        accepted_params["traffic_type"] = str(traffic_type) if traffic_type is not None else None
        accepted_params["prompt_token_count"] = prompt_tokens
        accepted_params["candidates_token_count"] = visible_output_tokens
        accepted_params["thoughts_token_count"] = thinking_tokens
        accepted_params["cached_content_token_count"] = cached_tokens
        accepted_params["total_token_count"] = total_tokens
        if traffic_type is not None and str(traffic_type).split(".")[-1] != _PAID_TRAFFIC_TYPE:
            logger.warning(
                "Gemini traffic_type for %s was %s, not %s (Priority/other tier?) -- recording as-is.",
                request.request_id, traffic_type, _PAID_TRAFFIC_TYPE,
            )

        # D45 explicit cost formula (thinking tokens billed as output):
        #   input_cost  = billable_input_tokens * 0.75 / 1e6
        #   output_cost = (visible_output_tokens + thinking_tokens) * 3.75 / 1e6
        cost = None
        if prompt_tokens is not None and visible_output_tokens is not None:
            billable_input = max(prompt_tokens - (cached_tokens or 0), 0)
            billable_output = visible_output_tokens + (thinking_tokens or 0)
            cost = (billable_input / 1e6 * GEMINI_PRICE_USD_PER_MILLION["input"]
                    + billable_output / 1e6 * GEMINI_PRICE_USD_PER_MILLION["output"])
            accepted_params["estimated_list_price_cost_from_usage"] = cost
            # No independently-available actual billed charge exists via this API --
            # never claimed here; "actual_billed_cost" is deliberately absent.

        return RankingResponse(
            request_id=request.request_id,
            ranking=ranking if status == "ok" else [],
            raw_response={"text": getattr(resp, "text", None)},
            model_requested=model_config.model_id,
            model_served=getattr(resp, "model_version", None),
            provider="gemini",
            utc_timestamp=datetime.now(timezone.utc).isoformat(),
            provider_request_id=getattr(resp, "response_id", None),
            prompt_hash=request.prompt_hash,
            input_tokens=prompt_tokens,
            output_tokens=visible_output_tokens,
            cached_tokens=cached_tokens,
            latency_seconds=latency,
            retry_count=retry_count,
            status=status,
            error_message=error_msg,
            estimated_cost_usd=cost,
            accepted_api_params=accepted_params,
        )
