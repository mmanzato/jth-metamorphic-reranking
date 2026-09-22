"""Tests for the LLM provider abstraction (Phase 30): DummyProvider determinism and
the model registry.
"""

from __future__ import annotations

import pytest

from jth_mr.llm.registry import build_model_config, get_provider, resolve_model
from jth_mr.llm.schemas import RankingRequest, validate_ranking


def _make_request(prompt_text: str) -> RankingRequest:
    return RankingRequest(
        request_id="req1",
        instruction_id="instruction_a",
        candidate_fields={"skills": ["python"]},
        jobs=[],
        rendered_prompt=prompt_text,
        expected_tags=["J01", "J02", "J03"],
        prompt_hash="deadbeef",
        prompt_template_version="v1",
    )


def _dummy_model_config():
    return build_model_config("dummy", {
        "provider": "dummy", "model_id": "dummy-v1", "enabled": True,
        "reasoning_effort": "none", "max_output_tokens": 100,
        "pricing_usd_per_million_tokens": {"input": 0.0, "output": 0.0, "cached_input": 0.0},
    })


def test_dummy_provider_is_deterministic_given_same_prompt_hash():
    provider = get_provider("dummy")
    config = _dummy_model_config()
    r1 = provider.rank(_make_request("hello"), config)
    r2 = provider.rank(_make_request("hello"), config)
    assert r1.ranking == r2.ranking


def test_dummy_provider_produces_a_valid_permutation():
    provider = get_provider("dummy")
    config = _dummy_model_config()
    response = provider.rank(_make_request("hello"), config)
    valid, err = validate_ranking(response.ranking, ["J01", "J02", "J03"])
    assert valid, err
    assert response.status == "ok"


def test_resolve_model_rejects_disabled_model():
    models_cfg = {"models": {"foo": {"provider": "dummy", "model_id": "x", "enabled": False}}}
    with pytest.raises(ValueError, match="disabled"):
        resolve_model(models_cfg, "foo")


def test_resolve_model_rejects_unknown_model():
    models_cfg = {"models": {}}
    with pytest.raises(ValueError, match="not found"):
        resolve_model(models_cfg, "nope")


def test_get_provider_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unknown or unavailable"):
        get_provider("not_a_real_provider")
