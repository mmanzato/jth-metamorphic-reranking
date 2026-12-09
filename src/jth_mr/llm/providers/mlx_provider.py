"""MLX provider (Phase 28), for models run locally on Apple Silicon via `mlx-lm`.

First real integration: `qwen3_14b_mlx_4bit` (`mlx-community/Qwen3-14B-4bit`,
D26/D27). Disabled-by-default extension points for other local models
(`gemma_local`, `qwen_local` variants) remain available via the same class -- adding
another MLX model requires only a new `configs/models.yaml` entry, per this project's
standing "add a model without touching experiment code" requirement.

Generation parameters are NOT read from `configs/models.yaml` as free experimental
knobs: they are the model's own officially-documented non-thinking-mode recommendation
(D26), applied identically regardless of which specific MLX model is selected, so
that generation policy stays a property of "how do we correctly drive this model
family," not an ad hoc per-run choice. If a future MLX model's documentation
recommends different values, that is a new, separately-documented decision -- not a
silent per-model override here.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone

from jth_mr.llm.base import LLMProvider, ModelConfig, resolve_sampling, apply_mlx_memory_limits
from jth_mr.llm.providers.mlx_constrained_decoding import RankingConstraint
from jth_mr.llm.schemas import RankingRequest, RankingResponse, validate_ranking
from jth_mr.utils.config import find_project_root, load_config
from jth_mr.utils.logging import get_logger
from jth_mr.utils.seeds import derive_seed

logger = get_logger("jth_mr.llm.providers.mlx")

# D26: Qwen3 non-thinking-mode sampling recipe, verified against the official
# Qwen3-14B model card and against the installed mlx-lm==0.31.3
# `sample_utils.make_sampler` signature (all four parameters are natively supported;
# no substitution was needed). Applied uniformly for any MLX model using this
# provider; see the module docstring for why this is not per-model configurable here.
QWEN3_NON_THINKING_SAMPLING = {
    "temp": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
}


class MLXProvider(LLMProvider):
    def __init__(self):
        try:
            import mlx.core as mx  # type: ignore
            apply_mlx_memory_limits(mx)
            from mlx_lm import load, stream_generate  # type: ignore
            from mlx_lm.sample_utils import make_sampler  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The 'mlx' / 'mlx-lm' packages are required for the MLX provider and are not "
                "installed. Install with `uv sync --extra mlx` (Apple Silicon only) before "
                "enabling an mlx model in configs/models.yaml."
            ) from exc
        self._mx = mx
        self._stream_generate = stream_generate
        self._load = load
        self._make_sampler = make_sampler
        self._cache: dict[str, tuple] = {}
        # Local generation is serialized: mlx-lm's generate/stream_generate mutates
        # per-call state (KV cache construction, mx's lazy computation graph) against
        # a single shared model instance, and this project's experiment runners
        # (scripts/08, scripts/10) submit requests to a ThreadPoolExecutor sized for
        # network-bound remote providers (D-series `max_concurrency`). Concurrent
        # threads calling generation on the same MLX model object is not a supported/
        # verified-safe usage pattern, and there is no throughput benefit to it
        # anyway (a single GPU serializes the actual compute either way) -- so every
        # `rank()` call takes this lock for its generation section, making concurrent
        # requests queue safely instead of racing.
        self._generation_lock = threading.Lock()

        # D27: the base seed for this project's derive_seed() schedule is the single
        # global experiment seed (configs/experiment.yaml: random_seed) -- read here,
        # not hardcoded, so it always tracks the one source of truth the rest of the
        # pipeline (retriever negative sampling, MR_JOB_ORDER seeds, bootstrap, ...)
        # already uses.
        root = find_project_root()
        exp_cfg = load_config("experiment", root)
        self._base_seed = exp_cfg["random_seed"]

    def _get_model(self, model_id: str):
        # Double-checked locking: ThreadPoolExecutor callers (scripts/08, scripts/10)
        # can call rank() from several threads before the first load completes.
        # Without this lock, a plain "if model_id not in self._cache" race lets every
        # concurrent thread see the cache as empty and independently call self._load()
        # -- observed in practice as the model being loaded N times (N = worker
        # threads) simultaneously, wasting ~8GB x N of memory and load time, and (more
        # importantly) reintroducing exactly the "which model object is this thread
        # actually using" ambiguity D27's generation lock was written to avoid.
        if model_id not in self._cache:
            with self._generation_lock:
                if model_id not in self._cache:  # re-check: another thread may have just finished
                    logger.info("Loading local MLX model '%s' (first use only)...", model_id)
                    t0 = time.monotonic()
                    self._cache[model_id] = self._load(model_id)
                    logger.info("Loaded '%s' in %.2fs.", model_id, time.monotonic() - t0)
        return self._cache[model_id]

    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        start = time.monotonic()
        model, tokenizer = self._get_model(model_config.model_id)

        # D26: enable_thinking=False is passed to the CHAT TEMPLATE, not injected as
        # `/no_think` text into the experimental prompt -- `request.rendered_prompt`
        # (built by prompts/builder.py) is used completely unmodified, byte-identical
        # to what any other provider receives for this same request.
        messages = [{"role": "user", "content": request.rendered_prompt}]
        try:
            prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            # Defensive fallback only: if a future mlx-lm/tokenizer combination drops
            # support for the enable_thinking kwarg, fail loudly rather than silently
            # running in an unknown (possibly thinking-enabled) mode.
            raise RuntimeError(
                "This tokenizer's apply_chat_template() does not accept 'enable_thinking'. "
                "Refusing to generate: non-thinking mode could not be verified (D26)."
            )

        # D27: deterministic per-request seed. request.request_id is already exactly
        # f\"{model_key}__{strategy}__{query_id}__{condition}__{variant}__rep{replicate}\"
        # (scripts/08 and scripts/10's request_key()), so deriving from it covers
        # model + query_id + condition + variant + replicate in one reproducible,
        # collision-free string -- never derived from any model output.
        seed = derive_seed(self._base_seed, "mlx_generation", request.request_id)
        sampling, sampling_override = resolve_sampling(QWEN3_NON_THINKING_SAMPLING, model_config, "temp")
        sampler = self._make_sampler(**sampling)

        # D28 (Qwen3 output-validity investigation): constrained decoding is an
        # explicit opt-in via ModelConfig.extra, never a silent global behavior
        # change to qwen3_14b_mlx_4bit -- see
        # src/jth_mr/llm/providers/mlx_constrained_decoding.py for what it does and
        # does not guarantee. The prompt, pool, job identifiers, generation
        # parameters (temp/top_p/top_k/min_p), and seed schedule are all unchanged;
        # only the token-level sampling distribution at tag-content positions is
        # masked.
        use_constrained_decoding = bool(model_config.extra.get("constrained_decoding", False))
        logits_processors = None
        constraint = None
        if use_constrained_decoding:
            # D34: eos_token_ids is now an explicit, required parameter (the
            # constraint no longer reads tok.eos_token_ids itself) -- Qwen3's own
            # tokenizer.eos_token_ids remains the correct, authoritative source for
            # THIS provider (unlike Gemma 3/mlx-vlm, which needs its runtime's
            # resolved union set instead; see mlx_constrained_decoding.py
            # "Generalization"). Passing it explicitly here is the identical value
            # used implicitly before D34 -- no behavior change for Qwen3.
            constraint = RankingConstraint(tokenizer, request.expected_tags, eos_token_ids=tokenizer.eos_token_ids)
            logits_processors = [constraint]

        accepted_params = {
            "model_id": model_config.model_id,
            "enable_thinking": False,
            **sampling,
            **({"sampling_override": sampling_override} if sampling_override else {}),
            "max_tokens": model_config.max_output_tokens,
            "mlx_seed": seed,
            "constrained_decoding": use_constrained_decoding,
        }

        try:
            full_text = ""
            last_resp = None
            think_seen = False
            # Seed-set + generate must be atomic under the lock: another thread's
            # rank() call setting a different seed between these two lines would
            # silently break D27's reproducibility guarantee.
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
            if "<think>" in full_text or "</think>" in full_text:
                think_seen = True
                logger.warning(
                    "Non-thinking mode did not fully suppress <think> content for %s -- "
                    "recording raw output as-is; this is a technical incompatibility to "
                    "report, not something to silently strip (D-series claim discipline).",
                    request.request_id,
                )
        except Exception as exc:  # noqa: BLE001
            latency = time.monotonic() - start
            logger.error("MLX generation failed for %s: %s", request.request_id, exc)
            return RankingResponse(
                request_id=request.request_id, ranking=[], raw_response=str(exc),
                model_requested=model_config.model_id, provider="mlx",
                utc_timestamp=datetime.now(timezone.utc).isoformat(), prompt_hash=request.prompt_hash,
                latency_seconds=latency, status="error", error_message=str(exc),
                accepted_api_params=accepted_params,
            )

        latency = time.monotonic() - start

        # Strict local parsing: no repair of malformed output (task requirement --
        # same policy as every other provider's validate_ranking() gate). Note:
        # json.loads() on the FULL stripped text (not just its first value) already
        # rejects any trailing content after the JSON object as a parse error ("Extra
        # data") -- this is what the D30 response_complete invariant below relies on
        # for its "no trailing content" component.
        ranking: list[str] = []
        parsed = None
        parse_error = None
        try:
            parsed = json.loads(full_text.strip())
            ranking = parsed.get("ranking", []) if isinstance(parsed, dict) else []
        except Exception as exc:  # noqa: BLE001
            parse_error = f"JSON parse failed: {exc}"

        valid, validation_error = validate_ranking(ranking, request.expected_tags)

        # D30: explicit provider-level completion invariant, computed regardless of
        # whether constrained decoding is active (a general property of the response,
        # not just of the constraint object) -- see docs/METHODOLOGICAL_DECISIONS.md
        # D30. A response is only ever marked "ok" when this holds; never repaired
        # otherwise.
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

        accepted_params["think_tag_detected"] = think_seen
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
            provider="mlx",
            utc_timestamp=datetime.now(timezone.utc).isoformat(),
            prompt_hash=request.prompt_hash,
            input_tokens=getattr(last_resp, "prompt_tokens", None),
            output_tokens=getattr(last_resp, "generation_tokens", None),
            cached_tokens=0,
            latency_seconds=latency,
            retry_count=0,
            status=status,
            error_message=error_msg,
            estimated_cost_usd=0.0,  # local inference: no per-token billed API cost
            accepted_api_params=accepted_params,
        )
