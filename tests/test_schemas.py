"""Tests for src/jth_mr/data/schemas.py (Phase 30: stage-depth ordering, D3)."""

from __future__ import annotations

from jth_mr.data.schemas import (
    CORE_LIST_FIELDS,
    RARE_VALUE_SENTINELS,
    STAGE_DEPTH_MAP,
    STAGE_DEPTH_ORDER,
)


def test_stage_depth_order_matches_verified_funnel():
    """This order was derived empirically (DATASET_NOTES.md §7) from date-column
    monotonicity, NOT from alphabetic sorting -- assert it is not alphabetically
    sorted, as a guard against a future accidental regression to that shortcut.
    """
    assert STAGE_DEPTH_ORDER != sorted(STAGE_DEPTH_ORDER)
    assert STAGE_DEPTH_ORDER[0] == "Application Made"
    assert STAGE_DEPTH_ORDER[-1] == "Offer Accepted"


def test_stage_depth_map_is_zero_indexed_and_contiguous():
    assert STAGE_DEPTH_MAP["Application Made"] == 0
    assert STAGE_DEPTH_MAP["Offer Accepted"] == len(STAGE_DEPTH_ORDER) - 1
    assert sorted(STAGE_DEPTH_MAP.values()) == list(range(len(STAGE_DEPTH_ORDER)))


def test_core_list_fields_excludes_demographic_and_llm_fields():
    """D1: only these four fields may ever reach an LLM provider or the primary
    retriever.
    """
    assert set(CORE_LIST_FIELDS) == {"skills", "expertise_area", "job_category", "contract_type"}
    assert not any(f.startswith("llm_") for f in CORE_LIST_FIELDS)


def test_rare_value_sentinels_cover_exactly_three_fields():
    """D2 (revised): verified empirically that skills/expertise_area/job_category have
    a rare-value sentinel and contract_type does not.
    """
    assert set(RARE_VALUE_SENTINELS.keys()) == {"skills", "expertise_area", "job_category"}
    assert "contract_type" not in RARE_VALUE_SENTINELS
    for field, sentinel in RARE_VALUE_SENTINELS.items():
        assert sentinel.startswith("_rare_") and sentinel.endswith("_")
