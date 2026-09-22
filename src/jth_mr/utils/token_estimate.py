"""Lightweight, pre-API token estimation for cost previews (Phase 13).

This is a documented APPROXIMATION (~4 characters/token for English text, a commonly
used rule of thumb), used only to print a cost estimate before any paid call is made.
It is never used to report actual token usage -- actual usage always comes from the
provider's own response (RankingResponse.input_tokens/output_tokens), which is what
every post-hoc cost/manifest calculation uses.
"""

from __future__ import annotations

_CHARS_PER_TOKEN = 4.0


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / _CHARS_PER_TOKEN))


def estimate_output_tokens_for_ranking(n_jobs: int) -> int:
    """Rough estimate of output tokens for a `{"ranking": ["J01", ..., "J20"]}`
    structured response: ~4 tokens per tag (quotes, comma, 3-char tag) plus a small
    fixed JSON overhead.
    """
    return round(n_jobs * 4 + 10)
