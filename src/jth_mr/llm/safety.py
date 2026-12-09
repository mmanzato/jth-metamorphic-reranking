"""Hard safety gate for paid/external LLM API execution (D22).

Every script capable of calling an external LLM provider MUST call
`require_paid_api_authorization()` after printing the cost-estimate block and BEFORE
constructing a provider or sending any request. Without an explicit, separate opt-in,
this raises and the script must exit non-zero. `DummyProvider` and local/free
providers (Ollama, MLX) are never blocked -- they cost nothing and make no external
network call to a billed API.
"""

from __future__ import annotations

# Providers that call a billed, external API. Adding a new paid provider (e.g. a
# second commercial API) means adding its name here -- nothing else needs to change
# for the gate to cover it. "gemini" (GeminiProvider, D45) would already be gated by
# the fail-safe default in requires_paid_authorization() even without this entry,
# but is listed explicitly for clarity/documentation, matching openai/anthropic.
PAID_PROVIDERS = {"openai", "anthropic", "gemini"}

# Providers that are always allowed to run without --allow-paid-api: DummyProvider
# (no network call, no cost) and local/free inference (no external billed API).
# "gemma" (GemmaProvider, mlx-vlm-based, Phase 32) and "gpt_oss" (GptOssProvider,
# mlx-lm-based, D40) are local/free exactly like "mlx" -- added here for the same
# reason, not a new category of exemption.
UNGATED_PROVIDERS = {"dummy", "ollama", "mlx", "gemma", "gpt_oss"}


class PaidApiNotAuthorizedError(Exception):
    """Raised when a script would construct/call a paid provider without explicit
    authorization. Callers must not catch this to silently retry -- it exists so a
    missing --allow-paid-api flag hard-stops execution before any request is sent.
    """


def requires_paid_authorization(provider_name: str) -> bool:
    if provider_name in UNGATED_PROVIDERS:
        return False
    if provider_name in PAID_PROVIDERS:
        return True
    # Unknown provider name: fail safe -- treat as paid/gated rather than silently
    # allowing an unrecognized (possibly future, possibly billed) provider through.
    return True


def require_paid_api_authorization(provider_name: str, allow_paid_api: bool) -> None:
    """Raise `PaidApiNotAuthorizedError` if `provider_name` needs authorization and
    `allow_paid_api` was not explicitly passed as True. Call this AFTER printing the
    cost-estimate block (provider, model, pending requests, estimated tokens,
    estimated cost, configured budget) and BEFORE building/calling the provider.
    """
    if requires_paid_authorization(provider_name) and not allow_paid_api:
        raise PaidApiNotAuthorizedError(
            f"Provider '{provider_name}' requires explicit authorization. "
            f"Re-run with --allow-paid-api to permit real, billed API calls. "
            f"(DummyProvider and local providers {sorted(UNGATED_PROVIDERS)} never "
            f"need this flag.)"
        )
