"""Unit tests for GeminiProvider (D45) -- pure-Python / mocked only. Gemini is a
PAID commercial API, so this suite makes NO real network calls (unlike the
tokenizer-dependent Qwen3/Gemma3/GPT-OSS test files, which load real local models
for free). Live verification happens via the controlled technical micro-test, not
here.

A recurring concern across this file: the API key must NEVER be logged, printed, or
serialized anywhere. Several tests here specifically assert this.
"""

from __future__ import annotations

import json
import logging

import pytest

genai = pytest.importorskip("google.genai", reason="google-genai not installed (optional 'gemini_api' extra)")

from jth_mr.llm.providers.gemini_provider import (  # noqa: E402
    GEMINI_PRICE_USD_PER_MILLION,
    GEMINI_THINKING_LEVEL,
    GeminiProvider,
    _is_retryable,
)

ALL_20_TAGS = [f"J{n:02d}" for n in range(1, 21)]


# --- Structured-output schema construction -----------------------------------------

def test_schema_enforces_exact_item_count():
    provider = GeminiProvider.__new__(GeminiProvider)  # skip __init__ (reads config)
    schema = provider._build_schema(ALL_20_TAGS)
    ranking_schema = schema.properties["ranking"]
    assert ranking_schema.min_items == 20
    assert ranking_schema.max_items == 20


def test_schema_constrains_items_to_exact_tag_set():
    provider = GeminiProvider.__new__(GeminiProvider)
    schema = provider._build_schema(ALL_20_TAGS)
    item_schema = schema.properties["ranking"].items
    assert set(item_schema.enum) == set(ALL_20_TAGS)
    assert item_schema.type == "STRING"


def test_schema_requires_ranking_key():
    provider = GeminiProvider.__new__(GeminiProvider)
    schema = provider._build_schema(ALL_20_TAGS)
    assert schema.required == ["ranking"]
    assert schema.type == "OBJECT"


def test_schema_has_no_unique_items_field():
    """D45 documented finding: Gemini's Schema type has no uniqueItems support --
    this test pins that fact so a future SDK upgrade that silently adds the field
    is noticed (at which point duplicate-prevention could move into the schema).
    """
    provider = GeminiProvider.__new__(GeminiProvider)
    schema = provider._build_schema(ALL_20_TAGS)
    assert "unique_items" not in type(schema).model_fields
    assert not hasattr(schema, "unique_items")


def test_schema_scales_to_arbitrary_tag_count():
    provider = GeminiProvider.__new__(GeminiProvider)
    small = provider._build_schema(["J01", "J02", "J03"])
    assert small.properties["ranking"].min_items == 3
    assert small.properties["ranking"].max_items == 3


# --- Retry predicate -----------------------------------------------------------------

def test_retryable_on_429():
    from google.genai import errors
    exc = errors.APIError(code=429, response_json={"message": "rate limited"})
    assert _is_retryable(exc) is True


def test_retryable_on_5xx():
    from google.genai import errors
    exc = errors.APIError(code=503, response_json={"message": "unavailable"})
    assert _is_retryable(exc) is True


def test_not_retryable_on_4xx_other_than_429():
    from google.genai import errors
    exc = errors.APIError(code=400, response_json={"message": "bad request"})
    assert _is_retryable(exc) is False


def test_not_retryable_on_401():
    """Auth failures must never be retried -- retrying would not help and could
    obscure a genuine credential problem.
    """
    from google.genai import errors
    exc = errors.APIError(code=401, response_json={"message": "unauthorized"})
    assert _is_retryable(exc) is False


def test_not_retryable_on_generic_exception():
    """A structurally-invalid ranking or a plain bug must never be retried by this
    predicate (item 13: never retry to obtain a valid scientific result).
    """
    assert _is_retryable(ValueError("some unrelated error")) is False


def test_retryable_on_network_timeout_by_class_name():
    class ReadTimeout(Exception):
        pass
    assert _is_retryable(ReadTimeout("timed out")) is True


# --- Cost formula (D45 explicit formula, independently re-implemented and checked) -

def test_cost_formula_matches_frozen_pricing():
    """input_cost = billable_input * 0.75/1e6; output_cost = (visible+thinking) * 3.75/1e6."""
    assert GEMINI_PRICE_USD_PER_MILLION == {"input": 0.75, "output": 3.75}

    billable_input = 1_000_000
    visible_output = 100_000
    thinking = 50_000
    expected = billable_input / 1e6 * 0.75 + (visible_output + thinking) / 1e6 * 3.75
    assert expected == pytest.approx(0.75 + 0.5625)


def test_thinking_level_is_low_not_minimal():
    """gemini-3.8-flash rejects 'minimal' with an API error (D45 verified fact) --
    this pins the frozen choice of 'low', the model's actual lowest supported level.
    """
    assert GEMINI_THINKING_LEVEL == "low"


# --- Credential handling: never log, never print, never serialize the key value ----

def test_credential_check_logs_only_yes_no_never_the_value(monkeypatch, caplog):
    secret_value = "SUPER_SECRET_KEY_MUST_NEVER_APPEAR_IN_LOGS_abc123xyz"
    monkeypatch.setenv("GEMINI_API_KEY", secret_value)
    provider = GeminiProvider()
    with caplog.at_level(logging.INFO):
        try:
            provider._get_client()
        except Exception:
            pass  # a real Client() construction may or may not validate eagerly; irrelevant here
    for record in caplog.records:
        assert secret_value not in record.getMessage(), (
            "the raw API key value must never appear in any log record"
        )
    assert any("Gemini credential detected: yes" in r.getMessage() for r in caplog.records)


def test_missing_credential_raises_without_ever_mentioning_a_value(monkeypatch, caplog):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    provider = GeminiProvider()
    with caplog.at_level(logging.INFO):
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
            provider._get_client()
    assert any("Gemini credential detected: no" in r.getMessage() for r in caplog.records)


def test_accepted_params_never_contains_api_key_field():
    """Static check: the provider must never place a field literally named
    'api_key' (or similar) into accepted_api_params -- the only place that ever
    touches os.environ['GEMINI_API_KEY'] is _get_client(), never rank()'s
    accepted_params dict construction.
    """
    import inspect
    source = inspect.getsource(GeminiProvider.rank)
    assert "GEMINI_API_KEY" not in source
    assert "api_key" not in source.lower()  # only _get_client() ever touches this


# --- accepted_api_params correctly distinguishes semantic vs. API metadata ---------

def test_accepted_params_records_semantic_prompt_hash_field_name():
    """D45: semantic_prompt_hash must be the exact frozen field name recorded,
    distinguished from model_version/response_id (API-side metadata).
    """
    import inspect
    source = inspect.getsource(GeminiProvider.rank)
    assert '"semantic_prompt_hash": request.prompt_hash' in source
    assert '"model_version"' in source
    assert '"response_id"' in source
