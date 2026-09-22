"""Tests for src/jth_mr/llm/schemas.py (Phase 12, Phase 30: LLM output validation)."""

from __future__ import annotations

from jth_mr.llm.schemas import validate_ranking


def test_validate_ranking_accepts_exact_permutation():
    expected = ["J01", "J02", "J03"]
    ok, err = validate_ranking(["J03", "J01", "J02"], expected)
    assert ok is True
    assert err is None


def test_validate_ranking_rejects_wrong_length():
    ok, err = validate_ranking(["J01", "J02"], ["J01", "J02", "J03"])
    assert ok is False
    assert "Expected 3" in err


def test_validate_ranking_rejects_duplicates():
    ok, err = validate_ranking(["J01", "J01", "J03"], ["J01", "J02", "J03"])
    assert ok is False
    assert "duplicate" in err.lower()


def test_validate_ranking_rejects_unknown_tag():
    ok, err = validate_ranking(["J01", "J02", "J99"], ["J01", "J02", "J03"])
    assert ok is False
    assert "unknown" in err.lower()


def test_validate_ranking_rejects_missing_tag():
    ok, err = validate_ranking(["J01", "J02"], ["J01", "J02", "J03"])
    assert ok is False
