"""Model registry: resolves a `configs/models.yaml` entry into a `ModelConfig` and an
instantiated `LLMProvider` (Phase 11, Phase 28). Adding a new model requires only a new
entry in `models.yaml` (and a provider implementation, if the provider is new) — this
module is the only place that maps a provider *name* to a provider *class*.
"""

from __future__ import annotations

from typing import Any

from jth_mr.llm.base import LLMProvider, ModelConfig

_PROVIDER_REGISTRY: dict[str, type[LLMProvider]] = {}


def register_provider(name: str, cls: type[LLMProvider]) -> None:
    _PROVIDER_REGISTRY[name] = cls


def _ensure_builtin_providers_registered() -> None:
    if _PROVIDER_REGISTRY:
        return
    # Imported lazily so that, e.g., importing this module never requires the
    # `openai` package to be installed unless the openai provider is actually used.
    from jth_mr.llm.providers.dummy_provider import DummyProvider

    register_provider("dummy", DummyProvider)

    try:
        from jth_mr.llm.providers.openai_provider import OpenAIProvider
        register_provider("openai", OpenAIProvider)
    except ImportError:
        pass

    try:
        from jth_mr.llm.providers.anthropic_provider import AnthropicProvider
        register_provider("anthropic", AnthropicProvider)
    except ImportError:
        pass

    try:
        from jth_mr.llm.providers.ollama_provider import OllamaProvider
        register_provider("ollama", OllamaProvider)
    except ImportError:
        pass

    try:
        from jth_mr.llm.providers.mlx_provider import MLXProvider
        register_provider("mlx", MLXProvider)
    except ImportError:
        pass

    try:
        from jth_mr.llm.providers.gemma_provider import GemmaProvider
        register_provider("gemma", GemmaProvider)
    except ImportError:
        pass

    try:
        from jth_mr.llm.providers.gpt_oss_provider import GptOssProvider
        register_provider("gpt_oss", GptOssProvider)
    except ImportError:
        pass

    try:
        from jth_mr.llm.providers.gemini_provider import GeminiProvider
        register_provider("gemini", GeminiProvider)
    except ImportError:
        pass


def build_model_config(key: str, entry: dict[str, Any]) -> ModelConfig:
    known_fields = {
        "provider", "model_id", "reasoning_effort", "temperature", "max_output_tokens",
        "use_structured_outputs", "disable_server_side_storage", "pricing_usd_per_million_tokens",
        "enabled",
    }
    extra = {k: v for k, v in entry.items() if k not in known_fields}
    return ModelConfig(
        key=key,
        provider=entry["provider"],
        model_id=entry["model_id"],
        reasoning_effort=entry.get("reasoning_effort"),
        temperature=entry.get("temperature"),
        max_output_tokens=entry.get("max_output_tokens", 2048),
        use_structured_outputs=entry.get("use_structured_outputs", True),
        disable_server_side_storage=entry.get("disable_server_side_storage", True),
        pricing_usd_per_million_tokens=entry.get("pricing_usd_per_million_tokens", {}),
        extra=extra,
    )


def get_provider(provider_name: str) -> LLMProvider:
    _ensure_builtin_providers_registered()
    if provider_name not in _PROVIDER_REGISTRY:
        raise ValueError(
            f"Unknown or unavailable LLM provider '{provider_name}'. "
            f"Registered: {sorted(_PROVIDER_REGISTRY)}"
        )
    return _PROVIDER_REGISTRY[provider_name]()


def resolve_model(models_cfg: dict[str, Any], model_key: str) -> tuple[ModelConfig, LLMProvider]:
    models = models_cfg["models"]
    if model_key not in models:
        raise ValueError(f"Model '{model_key}' not found in configs/models.yaml. Known: {sorted(models)}")
    entry = models[model_key]
    if not entry.get("enabled", False):
        raise ValueError(f"Model '{model_key}' is disabled in configs/models.yaml (enabled: false).")
    model_config = build_model_config(model_key, entry)
    provider = get_provider(model_config.provider)
    return model_config, provider
