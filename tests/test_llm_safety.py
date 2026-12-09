"""Tests for the paid-API authorization gate (D22 / Issue 1).

CRITICAL: none of these tests may make a real network call. They test only the gate
logic (`require_paid_api_authorization`) and the DummyProvider path.
"""

from __future__ import annotations

import pytest

from jth_mr.llm.safety import (
    PAID_PROVIDERS,
    UNGATED_PROVIDERS,
    PaidApiNotAuthorizedError,
    require_paid_api_authorization,
    requires_paid_authorization,
)


def test_api_blocked_without_explicit_authorization():
    """A paid provider (openai) must be refused when --allow-paid-api was not passed."""
    with pytest.raises(PaidApiNotAuthorizedError):
        require_paid_api_authorization("openai", allow_paid_api=False)


def test_api_allowed_with_explicit_authorization():
    """The same paid provider must be permitted once explicitly authorized."""
    require_paid_api_authorization("openai", allow_paid_api=True)  # must not raise


def test_anthropic_also_gated():
    with pytest.raises(PaidApiNotAuthorizedError):
        require_paid_api_authorization("anthropic", allow_paid_api=False)


def test_gemini_also_gated():
    """D45: Gemini 3.8 Flash is a paid, commercial API exactly like openai/anthropic
    -- must require --allow-paid-api, never treated as a local/free provider.
    """
    with pytest.raises(PaidApiNotAuthorizedError):
        require_paid_api_authorization("gemini", allow_paid_api=False)
    require_paid_api_authorization("gemini", allow_paid_api=True)  # must not raise


def test_unknown_provider_fails_safe_as_gated():
    """An unrecognized provider name must be treated as requiring authorization
    (fail safe), never silently allowed through.
    """
    with pytest.raises(PaidApiNotAuthorizedError):
        require_paid_api_authorization("some_future_provider", allow_paid_api=False)


def test_dummy_provider_never_blocked():
    """DummyProvider must work with no flag at all -- it costs nothing and makes no
    external call.
    """
    require_paid_api_authorization("dummy", allow_paid_api=False)  # must not raise
    assert requires_paid_authorization("dummy") is False


def test_local_providers_never_blocked():
    """Local/free providers (ollama, mlx) must work without --allow-paid-api."""
    for provider in ("ollama", "mlx"):
        require_paid_api_authorization(provider, allow_paid_api=False)  # must not raise
        assert requires_paid_authorization(provider) is False


def test_paid_providers_set_matches_ungated_set_is_disjoint():
    assert PAID_PROVIDERS.isdisjoint(UNGATED_PROVIDERS)


def test_dry_run_never_calls_provider(monkeypatch):
    """Simulates scripts/08's control flow: when --dry-run is passed, the function
    that would call the provider must never be invoked, regardless of the
    authorization flag. This test does not import the real script (which requires a
    populated prompts/ directory); it verifies the invariant directly against the
    gate + a stand-in "provider call" counter, mirroring exactly how scripts/08 and
    scripts/10 are structured: `if args.dry_run: return` happens BEFORE
    `require_paid_api_authorization(...)` and before any loop that calls `provider.rank`.
    """
    calls = {"count": 0}

    def fake_provider_rank():
        calls["count"] += 1

    def run_like_script(dry_run: bool, allow_paid_api: bool, provider_name: str = "openai"):
        # Mirrors the exact order of checks in scripts/08_run_source_condition.py and
        # scripts/10_run_metamorphic_experiment.py.
        if dry_run:
            return "dry_run_stopped"
        require_paid_api_authorization(provider_name, allow_paid_api)
        fake_provider_rank()
        return "sent"

    result = run_like_script(dry_run=True, allow_paid_api=True)
    assert result == "dry_run_stopped"
    assert calls["count"] == 0

    result = run_like_script(dry_run=True, allow_paid_api=False)
    assert result == "dry_run_stopped"
    assert calls["count"] == 0


def test_resume_logic_skips_already_successful_requests(tmp_path):
    """(Issue 1 requirement #4 / Issue 12 test_cached_responses_not_recalled): a
    request whose cached raw-response file has status='ok' must be recognized as
    already done and never re-sent, regardless of --allow-paid-api. Exercises the
    same `already_done()` logic scripts/08 and scripts/10 use, without importing the
    script module directly (which requires sys.path/CLI setup) -- the function body
    is intentionally tiny and duplicated here 1:1 for a fast, isolated unit test; the
    integration-level guarantee is exercised by test_cached_responses_not_recalled
    in test_llm_providers.py against real files.
    """
    import json

    raw_dir = tmp_path / "raw_responses"
    raw_dir.mkdir()
    ok_path = raw_dir / "gpt56_luna__listwise__q1__source__source__rep1.json"
    ok_path.write_text(json.dumps({"status": "ok", "ranking": ["J01"]}), encoding="utf-8")
    err_path = raw_dir / "gpt56_luna__listwise__q2__source__source__rep1.json"
    err_path.write_text(json.dumps({"status": "error"}), encoding="utf-8")

    def already_done(path) -> bool:
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data.get("status") == "ok"
        except Exception:  # noqa: BLE001
            return False

    assert already_done(ok_path) is True
    assert already_done(err_path) is False
    assert already_done(raw_dir / "does_not_exist.json") is False
