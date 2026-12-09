"""Abstract LLM provider interface (Phase 11).

The experiment runner (scripts/08_run_source_condition.py,
scripts/10_run_metamorphic_experiment.py) only ever talks to this interface; it must
never branch on provider identity. Provider-specific code lives exclusively under
src/jth_mr/llm/providers/.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from jth_mr.llm.schemas import RankingRequest, RankingResponse


@dataclass
class ModelConfig:
    """Resolved configuration for one models.yaml entry."""

    key: str
    provider: str
    model_id: str
    reasoning_effort: str | None
    temperature: float | None
    max_output_tokens: int
    use_structured_outputs: bool
    disable_server_side_storage: bool
    pricing_usd_per_million_tokens: dict[str, float | None]
    extra: dict[str, Any]


class LLMProvider(ABC):
    """A provider adapter: given a fully-rendered `RankingRequest`, returns a
    `RankingResponse`. Implementations own all provider-specific API mechanics
    (auth, request shape, structured-output schema, retries, token/cost accounting).
    """

    @abstractmethod
    def rank(self, request: RankingRequest, model_config: ModelConfig) -> RankingResponse:
        ...

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int, cached_tokens: int,
                           model_config: ModelConfig) -> float | None:
        pricing = model_config.pricing_usd_per_million_tokens
        if pricing.get("input") is None or pricing.get("output") is None:
            return None
        cached = cached_tokens or 0
        billable_input = max(input_tokens - cached, 0)
        cost = billable_input / 1e6 * pricing["input"] + output_tokens / 1e6 * pricing["output"]
        if cached and pricing.get("cached_input") is not None:
            cost += cached / 1e6 * pricing["cached_input"]
        return cost


def resolve_sampling(defaults: dict, model_config, temp_key: str) -> tuple[dict, dict]:
    """D48 (JBCS revision, E2/E3): apply an optional `sampling_override` from
    configs/models.yaml (ModelConfig.extra) on top of a provider's frozen default
    sampling recipe. Only the temperature may be overridden (top_p/top_k/min_p stay at
    each model's documented defaults), so a temperature sweep varies exactly one
    factor. Absent override -> the defaults are returned unchanged (byte-identical
    behavior to every pre-D48 run). Returns (sampling_kwargs, override_record).
    """
    override = dict(model_config.extra.get("sampling_override") or {})
    unknown = set(override) - {"temperature"}
    if unknown:
        raise ValueError(f"sampling_override supports only 'temperature' (D48); got {sorted(unknown)}")
    sampling = dict(defaults)
    if "temperature" in override:
        sampling[temp_key] = float(override["temperature"])
    return sampling, override


def apply_mlx_memory_limits(mx) -> None:
    """D52: cap MLX's buffer cache (freed GPU buffers kept for reuse) so the runs leave
    memory for the rest of the machine. Only allocation reuse changes; computation and
    outputs are unaffected. JTH_MLX_CACHE_LIMIT_GB (default 2; set 'off' to disable)."""
    import os
    val = os.environ.get("JTH_MLX_CACHE_LIMIT_GB", "2")
    if val.lower() == "off":
        return
    setter = getattr(mx, "set_cache_limit", None) or getattr(getattr(mx, "metal", None), "set_cache_limit", None)
    if setter is not None:
        setter(int(float(val) * 1024**3))
