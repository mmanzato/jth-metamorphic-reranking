"""GPT-OSS 20B provider, for the model run locally on Apple Silicon via `mlx-lm`
(the same runtime as Qwen3-14B -- GPT-OSS is a text-only MoE checkpoint, unlike
Gemma 3's vision-language checkpoint, so it needs no separate `mlx-vlm` dependency).

Verified directly against the installed `mlx-lm==0.31.3` before writing this file
(D40): `mlx_lm.models.gpt_oss` already exists (native architecture support, no
version bump needed), `mlx-community/gpt-oss-20b-MXFP4-Q8` loads and generates
correctly, and `tokenizer.eos_token_ids` already resolves the full 3-token harmony
stop-set (`{<|return|>, <|call|>, <|endoftext|>}`) the same simple way it does for
Qwen3 -- no Gemma-style EOS-union workaround was needed here.

Chat template: GPT-OSS uses OpenAI's "harmony" response format. The template
auto-generates a `system` message (identity + `Reasoning: <level>` + the three valid
channels) from the `reasoning_effort` kwarg passed to `apply_chat_template` -- this
project supplies no system/developer content of its own, exactly the same
"our content goes entirely in the user turn" convention already used for every other
model (D34 item 4). `request.rendered_prompt` is therefore used completely
unmodified, byte-identical to every other provider.

Reasoning suppression (D40): `reasoning_effort="low"` is the officially documented
minimal setting (there is no "off"). Live-tested against 5 real frozen SOURCE
prompts: even at "low", the model's OWN unconstrained choice was to open a short
`<|channel|>analysis<|message|>...<|end|>` block before its final answer, and --
more seriously -- to frequently DROP job IDs it judged irrelevant rather than
returning all 20 as instructed (see D40 for the full unconstrained-behavior finding,
including one case of a completely empty `{"ranking": []}`). `constrain_preamble=True`
(D36's existing mechanism, reused unmodified) fixes both problems as a side effect of
its literal-schema-prefix constraint: because the model's very first legal tokens are
restricted to the `{"ranking": [ "` character set, it is structurally unable to open
an analysis-channel block at all (that requires emitting `<|channel|>`, which is not
in the allowed preamble character set) -- eliminating chain-of-thought leakage by
construction, not merely shortening it -- and it cannot close the array before
placing at least one tag, eliminating the empty-ranking case. This is a stronger
guarantee than `reasoning_effort` alone provides and is the reason
`constrain_preamble=True` is used for GPT-OSS from the start (not added reactively
after a smoke-test failure, unlike Gemma's D36 history) -- the failure mode was
already found and fixed during pre-integration live testing, before this provider
was written.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from jth_mr.llm.base import LLMProvider, ModelConfig, resolve_sampling, apply_mlx_memory_limits
from jth_mr.llm.providers.mlx_constrained_decoding import RankingConstraint
from jth_mr.llm.schemas import RankingRequest, RankingResponse, validate_ranking
from jth_mr.utils.config import find_project_root, load_config
from jth_mr.utils.logging import get_logger
from jth_mr.utils.seeds import derive_seed

logger = get_logger("jth_mr.llm.providers.gpt_oss")

# D40: officially recommended by OpenAI staff (HF discussion, openai/gpt-oss-120b
# #21: "The recommended sampling parameters are temp = 1.0 and top_p = 1"), NOT
# inherited from Qwen3 (D26) or Gemma 3 (D35). top_k=0 (disabled) per the reference
# implementation's convention and matches mlx-lm's own "0 = disabled" default.
# min_p=0.0 (disabled) for the same reason as D26/D35: no documented reason for a
# non-zero value, not copied from another model.
GPT_OSS_SAMPLING = {
    "temp": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
}

# D40: the officially documented minimal reasoning-effort setting (there is no
# "off"/"none" level for GPT-OSS's harmony format). Frozen before any GPT-OSS
# scientific result was examined.
GPT_OSS_REASONING_EFFORT = "low"


def _is_retryable_mlx_stream_race(exc: BaseException) -> bool:
    """D40: the specific transient MLX/Metal error observed during concurrent
    generation immediately after this provider's first cold model load in a
    process -- see the retry-site comment in rank() for the full finding. Matched
    narrowly on message text so no OTHER exception (a real generation failure, a
    genuine OOM, a code bug) is ever silently retried.
    """
    return "Stream(gpu" in str(exc) and "current thread" in str(exc)


class GptOssProvider(LLMProvider):
    def __init__(self):
        try:
            import mlx.core as mx  # type: ignore
            apply_mlx_memory_limits(mx)
            from mlx_lm import load, stream_generate  # type: ignore
            from mlx_lm.sample_utils import make_sampler  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The 'mlx' / 'mlx-lm' packages are required for the GPT-OSS provider and are "
                "not installed. Install with `uv sync --extra mlx` (Apple Silicon only) before "
                "enabling a gpt_oss model in configs/models.yaml."
            ) from exc
        self._mx = mx
        self._stream_generate = stream_generate
        self._load = load
        self._make_sampler = make_sampler
        self._cache: dict[str, tuple] = {}
        # Same rationale as MLXProvider/GemmaProvider: local MLX generation against a
        # single shared model instance is serialized under one lock, not because
        # concurrency is unsafe in principle but because it has never been verified
        # safe for this project's usage and a single GPU serializes the real compute
        # anyway.
        self._generation_lock = threading.Lock()

        root = find_project_root()
        exp_cfg = load_config("experiment", root)
        self._base_seed = exp_cfg["random_seed"]

    def _get_model(self, model_id: str):
        # Double-checked locking (same D27 rationale as MLXProvider/GemmaProvider).
        if model_id not in self._cache:
            with self._generation_lock:
                if model_id not in self._cache:
                    logger.info("Loading local GPT-OSS model '%s' (first use only)...", model_id)
                    t0 = time.monotonic()
                    self._cache[model_id] = self._load(model_id)
                    logger.info("Loaded '%s' in %.2fs.", model_id, time.monotonic() - t0)
        return self._cache[model_id]

    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        start = time.monotonic()
        model, tokenizer = self._get_model(model_config.model_id)

        # D40: reasoning_effort is passed to the CHAT TEMPLATE (renders as
        # "Reasoning: low" inside the harmony format's auto-generated system
        # message), not injected into the experimental prompt itself --
        # request.rendered_prompt is used completely unmodified, exactly the "our
        # content goes entirely in the user turn" convention already used for every
        # other model.
        messages = [{"role": "user", "content": request.rendered_prompt}]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, reasoning_effort=GPT_OSS_REASONING_EFFORT
            )
        except TypeError:
            raise RuntimeError(
                "This tokenizer's apply_chat_template() does not accept 'reasoning_effort'. "
                "Refusing to generate: the harmony reasoning level could not be verified (D40)."
            )

        seed = derive_seed(self._base_seed, "mlx_generation", request.request_id)
        sampling, sampling_override = resolve_sampling(GPT_OSS_SAMPLING, model_config, "temp")
        sampler = self._make_sampler(**sampling)

        use_constrained_decoding = bool(model_config.extra.get("constrained_decoding", False))
        logits_processors = None
        constraint = None
        if use_constrained_decoding:
            # D40: constrain_preamble=True from the start (not added reactively) --
            # live pre-integration testing found GPT-OSS at reasoning_effort="low"
            # both opens an analysis-channel CoT block and sometimes emits a
            # completely empty {"ranking": []} when left unconstrained; the literal
            # schema-prefix constraint prevents both by construction (see module
            # docstring). eos_token_ids=tokenizer.eos_token_ids is the correct,
            # already-complete stop-set for GPT-OSS (verified live: resolves to the
            # full 3-token harmony set, same simple pattern as Qwen3 -- no
            # Gemma-style union needed).
            constraint = RankingConstraint(
                tokenizer, request.expected_tags, eos_token_ids=tokenizer.eos_token_ids,
                constrain_preamble=True,
            )
            logits_processors = [constraint]

        accepted_params = {
            "model_id": model_config.model_id,
            "reasoning_effort": GPT_OSS_REASONING_EFFORT,
            **sampling,
            **({"sampling_override": sampling_override} if sampling_override else {}),
            "max_tokens": model_config.max_output_tokens,
            "mlx_seed": seed,
            "constrained_decoding": use_constrained_decoding,
        }

        # D40 (technical-stage finding): a transient MLX/Metal race --
        # "There is no Stream(gpu, N) in current thread." -- was observed during
        # concurrent generation immediately following the FIRST cold model load in a
        # process (a burst of ThreadPoolExecutor workers becoming runnable at once
        # right after _get_model()'s double-checked lock releases). Not reliably
        # reproducible in isolated single-shot testing; reproducible via the actual
        # pipeline scripts on repeated attempts; never observed once past the
        # initial burst. Retried here exactly like OpenAIProvider retries a
        # transient 429/5xx (same tenacity pattern, D-series precedent) rather than
        # surfacing as a hard error -- this is an infrastructure retry, not a
        # methodology change, and retry_count is honestly recorded, never hidden.
        retry_count = 0

        @retry(
            retry=retry_if_exception(_is_retryable_mlx_stream_race),
            stop=stop_after_attempt(5),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
            reraise=True,
        )
        def _generate():
            nonlocal retry_count
            full_text = ""
            last_resp = None
            try:
                with self._generation_lock:
                    self._mx.random.seed(seed)
                    gen_kwargs = dict(
                        prompt=prompt, max_tokens=model_config.max_output_tokens, sampler=sampler
                    )
                    if logits_processors is not None:
                        gen_kwargs["logits_processors"] = logits_processors
                    for resp in self._stream_generate(model, tokenizer, **gen_kwargs):
                        full_text += resp.text
                        last_resp = resp
            except Exception:
                retry_count += 1
                raise
            return full_text, last_resp

        try:
            full_text, last_resp = _generate()
            analysis_channel_seen = False
            if "<|channel|>analysis" in full_text:
                analysis_channel_seen = True
                logger.warning(
                    "GPT-OSS opened an analysis-channel (chain-of-thought) block for %s despite "
                    "constrain_preamble=True -- recording raw output as-is; this would only be "
                    "possible if the model reached the analysis channel from a position the "
                    "preamble constraint does not cover (e.g. mid-array, D40's guarantee is about "
                    "the RESPONSE PREFIX). Reported as a finding, never silently stripped.",
                    request.request_id,
                )
        except Exception as exc:  # noqa: BLE001
            latency = time.monotonic() - start
            logger.error("GPT-OSS generation failed for %s (after %d retries): %s",
                         request.request_id, retry_count, exc)
            return RankingResponse(
                request_id=request.request_id, ranking=[], raw_response=str(exc),
                model_requested=model_config.model_id, provider="gpt_oss",
                utc_timestamp=datetime.now(timezone.utc).isoformat(), prompt_hash=request.prompt_hash,
                latency_seconds=latency, retry_count=retry_count, status="error", error_message=str(exc),
                accepted_api_params=accepted_params,
            )

        latency = time.monotonic() - start

        ranking: list[str] = []
        parsed = None
        parse_error = None
        try:
            parsed = json.loads(full_text.strip())
            ranking = parsed.get("ranking", []) if isinstance(parsed, dict) else []
        except Exception as exc:  # noqa: BLE001
            parse_error = f"JSON parse failed: {exc}"

        valid, validation_error = validate_ranking(ranking, request.expected_tags)

        # D30 completion invariant, unchanged definition, applied identically here.
        all_tags_emitted_exactly_once = (
            parse_error is None
            and len(ranking) == len(request.expected_tags)
            and set(ranking) == set(request.expected_tags)
        )
        valid_json_closed = parse_error is None and isinstance(parsed, dict) and "ranking" in parsed
        finish_reason = getattr(last_resp, "finish_reason", None)
        eos_reached_without_trailing_content = parse_error is None and finish_reason == "stop"
        response_complete = (
            all_tags_emitted_exactly_once and valid_json_closed and eos_reached_without_trailing_content
        )

        error_msg = parse_error or validation_error
        status = "ok" if (valid and parse_error is None and response_complete) else "invalid_ranking"
        if status != "ok":
            logger.warning("Invalid ranking for %s: %s", request.request_id, error_msg)

        accepted_params["analysis_channel_detected"] = analysis_channel_seen
        accepted_params["all_tags_emitted_exactly_once"] = all_tags_emitted_exactly_once
        accepted_params["valid_json_closed"] = valid_json_closed
        accepted_params["eos_reached_without_trailing_content"] = eos_reached_without_trailing_content
        accepted_params["response_complete"] = response_complete
        if constraint is not None:
            accepted_params["constraint_completed_all_tags"] = constraint.completed_all_tags()
            accepted_params["constraint_remaining_tags"] = sorted(constraint.remaining)
            accepted_params["constraint_all_tags_emitted_exactly_once"] = constraint.all_tags_emitted_exactly_once()
            accepted_params["constraint_response_closed_legally"] = constraint.response_closed_legally()
        if last_resp is not None:
            accepted_params["generation_tps"] = getattr(last_resp, "generation_tps", None)
            accepted_params["prompt_tps"] = getattr(last_resp, "prompt_tps", None)
            accepted_params["peak_memory_gb"] = getattr(last_resp, "peak_memory", None)

        return RankingResponse(
            request_id=request.request_id,
            ranking=ranking if status == "ok" else [],
            raw_response={"text": full_text, "finish_reason": getattr(last_resp, "finish_reason", None)},
            model_requested=model_config.model_id,
            model_served=model_config.model_id,
            provider="gpt_oss",
            utc_timestamp=datetime.now(timezone.utc).isoformat(),
            prompt_hash=request.prompt_hash,
            input_tokens=getattr(last_resp, "prompt_tokens", None),
            output_tokens=getattr(last_resp, "generation_tokens", None),
            cached_tokens=0,
            latency_seconds=latency,
            retry_count=retry_count,
            status=status,
            error_message=error_msg,
            estimated_cost_usd=0.0,
            accepted_api_params=accepted_params,
        )
