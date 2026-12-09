"""Gemma 3 provider (Phase 32), for `mlx-community/gemma-3-12b-it-4bit` run locally on
Apple Silicon via `mlx-vlm`.

## Why `mlx-vlm`, not `mlx-lm` (verified, not assumed, D34)

`mlx-community/gemma-3-12b-it-4bit` is a VISION-LANGUAGE conversion (repo contains
`preprocessor_config.json`/`processor_config.json`, and `config.json`'s
`architectures` is `Gemma3ForConditionalGeneration` with a populated `vision_config`)
-- it can only be loaded through `mlx-vlm`, confirmed directly against the actual repo
file listing and `config.json`, not assumed from Qwen3's `mlx-lm` precedent. Text-only
generation IS valid without any image input: `mlx_vlm.generate`/`stream_generate`'s
`image` parameter defaults to `None` and this was verified empirically (a real
frozen prompt run end-to-end with `image=None` before this provider was written) --
this project never needs image input, so `image` is never passed by this provider.

## What differs from `MLXProvider` (Qwen3), and why (D34)

- **Chat template**: Gemma 3's template has no genuine system-turn role (a system
  message would be merged into the first user turn) -- irrelevant here, since this
  project has never used a system role for any provider (`request.rendered_prompt`
  is always sent as a single user message, verified by inspecting
  `src/jth_mr/prompts/builder.py`, which has no system-role concept at all).
  `apply_chat_template` is called explicitly by this provider (not left to
  `stream_generate` to infer), so the EXACT rendered string -- and its hash,
  recorded separately from the frozen prompt's own semantic `prompt_hash` -- is
  always known, per the task's explicit request to distinguish the two.
- **EOS token set**: Gemma's tokenizer alone reports only `{106}`
  (`<end_of_turn>`), but `mlx-vlm`'s actual generation loop stops on the UNION of
  that with the model config's `eos_token_id` (`{1, 106}`), resolved by the library
  itself and exposed at `tokenizer.stopping_criteria.eos_token_ids` after `load()`.
  This provider reads that field directly (the library's own ground truth) rather
  than assuming `tokenizer.eos_token_ids` alone is authoritative, as it is for Qwen3.
- **Generation parameters**: Gemma's own team (`google/gemma-3-12b-it` HF
  discussion #25) recommends `temperature=1.0, top_p=0.95, top_k=64` for AI-Studio
  -style general use (`generation_config.json` itself sets no sampling defaults at
  all) -- entirely independent of, and not inherited from, Qwen3's D26 values. See
  `docs/METHODOLOGICAL_DECISIONS.md` D35.
- **Constrained decoding**: uses the SAME `RankingConstraint`
  (`mlx_constrained_decoding.py`), generalized (D34) to work from each tokenizer's
  ACTUAL per-tag token sequence and an explicitly-supplied EOS set, rather than
  Qwen3's assumed `"J" + digit + digit` shape and single `tok.eos_token_ids` value.
  Verified empirically that Gemma's tokenizer also produces a 3-token `"J"` + digit +
  digit sequence per tag (not assumed) -- but the constraint code itself no longer
  depends on that being true.

Everything else -- the common `LLMProvider.rank()` interface, strict local JSON
parsing with no repair, the `response_complete` invariant, the double-checked-locking
model cache, the single shared generation lock, and the `derive_seed()` schedule --
is IDENTICAL in structure to `MLXProvider`, deliberately, so no downstream script
needs any Gemma-specific branch.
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
from jth_mr.utils.hashing import short_hash
from jth_mr.utils.logging import get_logger
from jth_mr.utils.seeds import derive_seed

logger = get_logger("jth_mr.llm.providers.gemma")

# D35: Gemma 3's own documented/recommended non-thinking-mode-equivalent sampling
# recipe (Gemma 3 has no "thinking" variant at this size -- there is no enable_thinking
# analog to disable). Verified against the official google/gemma-3-12b-it HF
# discussion #25 (a Google team member's direct reply) and cross-checked against
# multiple independent secondary summaries citing the same three values;
# `generation_config.json` itself sets no sampling defaults, so this is the model
# family's own out-of-band documented guidance, not a config-file default. NOT
# inherited from Qwen3 (D26: temp=0.7/top_p=0.8/top_k=20) -- entirely independent
# values for a different model family. min_p is left at 0.0 (disabled): no source
# found recommends a non-zero value, matching Qwen3's own min_p=0.0 by coincidence of
# both being "no documented reason for a non-zero value," not by inheritance.
GEMMA3_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "min_p": 0.0,
}


class GemmaProvider(LLMProvider):
    def __init__(self):
        try:
            import mlx.core as mx  # type: ignore
            apply_mlx_memory_limits(mx)
            from mlx_vlm import load  # type: ignore
            from mlx_vlm.generate.dispatch import stream_generate  # type: ignore
            from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The 'mlx' / 'mlx-vlm' packages are required for the Gemma provider and are "
                "not installed. Install with `uv sync --extra mlx --extra gemma` (Apple "
                "Silicon only) before enabling a gemma model in configs/models.yaml. "
                "mlx-vlm (not mlx-lm) is required because mlx-community/gemma-3-12b-it-4bit "
                "is a vision-language conversion (verified against its repo file listing)."
            ) from exc
        self._mx = mx
        self._stream_generate = stream_generate
        self._load = load
        self._apply_chat_template = apply_chat_template
        self._cache: dict[str, tuple] = {}
        # Same rationale as MLXProvider (D27 implementation note): mlx-vlm generation
        # is not a verified-safe concurrent-call pattern against one shared model
        # object, and local single-GPU inference has no throughput benefit from
        # concurrency anyway -- every rank() call serializes its generation section
        # under this lock.
        self._generation_lock = threading.Lock()

        root = find_project_root()
        exp_cfg = load_config("experiment", root)
        self._base_seed = exp_cfg["random_seed"]

    def _get_model(self, model_id: str):
        # Double-checked locking -- identical rationale and pattern to
        # MLXProvider._get_model (D27): without it, concurrent ThreadPoolExecutor
        # callers can each independently trigger a full model load.
        if model_id not in self._cache:
            with self._generation_lock:
                if model_id not in self._cache:
                    logger.info("Loading local Gemma model '%s' (first use only)...", model_id)
                    t0 = time.monotonic()
                    self._cache[model_id] = self._load(model_id)
                    logger.info("Loaded '%s' in %.2fs.", model_id, time.monotonic() - t0)
        return self._cache[model_id]

    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        start = time.monotonic()
        model, processor = self._get_model(model_config.model_id)
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

        # request.rendered_prompt is used completely unmodified, byte-identical to
        # what every other provider receives for this same request -- this project
        # has never used a system role (verified: src/jth_mr/prompts/builder.py has
        # no system-role concept), so a single user-turn message is semantically
        # complete; Gemma's template merging system-into-user content never applies.
        messages = [{"role": "user", "content": request.rendered_prompt}]
        rendered_prompt = self._apply_chat_template(
            processor, model.config, messages, add_generation_prompt=True
        )
        # D34: the SEMANTIC prompt hash (request.prompt_hash, from the frozen prompt
        # file, model-agnostic) is distinct from this MODEL-SPECIFIC chat-template
        # serialization hash -- recorded separately so the two are never conflated.
        chat_template_hash = short_hash(rendered_prompt)

        seed = derive_seed(self._base_seed, "mlx_generation", request.request_id)

        use_constrained_decoding = bool(model_config.extra.get("constrained_decoding", False))
        logits_processors = None
        constraint = None
        if use_constrained_decoding:
            # D34: eos_token_ids is Gemma/mlx-vlm's own RESOLVED runtime stop-set
            # (union of tokenizer.eos_token_ids={106} and model.config.eos_token_id=
            # [1,106] -- mlx-vlm's resolve_eos_token_ids, exposed at
            # tokenizer.stopping_criteria.eos_token_ids after load()) -- verified
            # empirically to differ from tok.eos_token_ids alone; using only the
            # latter would silently under-constrain generation.
            eos_ids = tokenizer.stopping_criteria.eos_token_ids
            # D36: constrain_preamble=True -- the Gemma 3 micro-test observed the
            # model wrapping its response in a markdown code fence (```json) before
            # the JSON object even started, entirely within the PREAMBLE phase.
            # Qwen3 never did this and MLXProvider leaves constrain_preamble at its
            # False default (unaffected). See mlx_constrained_decoding.py "D36" and
            # docs/METHODOLOGICAL_DECISIONS.md D36.
            constraint = RankingConstraint(
                tokenizer, request.expected_tags, eos_token_ids=eos_ids, constrain_preamble=True
            )
            logits_processors = [constraint]

        sampling, sampling_override = resolve_sampling(GEMMA3_SAMPLING, model_config, "temperature")
        accepted_params = {
            "model_id": model_config.model_id,
            **sampling,
            **({"sampling_override": sampling_override} if sampling_override else {}),
            "max_tokens": model_config.max_output_tokens,
            "mlx_seed": seed,
            "constrained_decoding": use_constrained_decoding,
            "chat_template_hash": chat_template_hash,
        }

        try:
            full_text = ""
            last_resp = None
            think_seen = False
            # Seed-set + generate atomic under the lock -- identical rationale to
            # MLXProvider (D27): another thread setting a different seed in between
            # would silently break per-request determinism.
            with self._generation_lock:
                self._mx.random.seed(seed)
                gen_kwargs = dict(
                    max_tokens=model_config.max_output_tokens,
                    temperature=sampling["temperature"],
                    top_p=sampling["top_p"],
                    top_k=sampling["top_k"],
                    min_p=sampling["min_p"],
                )
                if logits_processors is not None:
                    gen_kwargs["logits_processors"] = logits_processors
                for resp in self._stream_generate(model, processor, rendered_prompt, image=None, **gen_kwargs):
                    full_text += resp.text
                    last_resp = resp
            if "<think>" in full_text or "</think>" in full_text:
                # Gemma 3 12B is not a thinking model and has no enable_thinking
                # switch to disable -- this check exists purely as a defensive
                # trip-wire (matching the same D-series claim discipline as Qwen3's
                # think-tag check) in case some future template/runtime combination
                # ever introduces such content; never expected to fire in practice.
                think_seen = True
                logger.warning(
                    "Unexpected <think>/</think> content for %s -- recording raw output "
                    "as-is, not silently stripping it.",
                    request.request_id,
                )
        except Exception as exc:  # noqa: BLE001
            latency = time.monotonic() - start
            logger.error("Gemma generation failed for %s: %s", request.request_id, exc)
            return RankingResponse(
                request_id=request.request_id, ranking=[], raw_response=str(exc),
                model_requested=model_config.model_id, provider="gemma",
                utc_timestamp=datetime.now(timezone.utc).isoformat(), prompt_hash=request.prompt_hash,
                latency_seconds=latency, status="error", error_message=str(exc),
                accepted_api_params=accepted_params,
            )

        latency = time.monotonic() - start

        # Strict local parsing: no repair of malformed output -- identical policy to
        # every other provider's validate_ranking() gate.
        ranking: list[str] = []
        parsed = None
        parse_error = None
        try:
            parsed = json.loads(full_text.strip())
            ranking = parsed.get("ranking", []) if isinstance(parsed, dict) else []
        except Exception as exc:  # noqa: BLE001
            parse_error = f"JSON parse failed: {exc}"

        valid, validation_error = validate_ranking(ranking, request.expected_tags)

        # D30 response_complete invariant -- identical definition/logic to
        # MLXProvider, applied here too: a response is only ever marked "ok" when
        # this holds; never repaired otherwise.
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
            provider="gemma",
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
