"""Tests for src/jth_mr/features/human_features.py (D2 rare-value sentinels, Phase 30)."""

from __future__ import annotations

from jth_mr.features.human_features import (
    contract_match,
    coverage_ratio,
    has_suppressed_rare_value,
    parse_display_tokens,
    parse_field_set,
    parse_list_field,
    profile_completeness,
)


def test_parse_list_field_basic():
    assert parse_list_field("python;sql;java") == ["python", "sql", "java"]


def test_parse_list_field_handles_missing():
    assert parse_list_field(None) == []
    assert parse_list_field(float("nan")) == []
    assert parse_list_field("") == []


def test_parse_field_set_strips_rare_skill_sentinel():
    s = parse_field_set("_rare_skill_;python;sql", "skills")
    assert s == frozenset({"python", "sql"})


def test_parse_field_set_strips_rare_expertise_area_sentinel():
    s = parse_field_set("_rare_expertise_area_;data", "expertise_area")
    assert s == frozenset({"data"})


def test_parse_field_set_strips_rare_job_category_sentinel():
    s = parse_field_set("_rare_job_category_", "job_category")
    assert s == frozenset()


def test_parse_field_set_contract_type_has_no_sentinel_to_strip():
    # contract_type has no rare-value sentinel (verified empirically); an underscore
    # token here, if it ever occurred, would NOT be stripped.
    s = parse_field_set("permanent;freelance", "contract_type")
    assert s == frozenset({"permanent", "freelance"})


def test_two_unrelated_profiles_sharing_only_rare_sentinel_have_zero_overlap():
    """The core correctness property D2 exists to guarantee: two entities that both
    have SOME suppressed rare skill, but no other overlap, must not be scored as a
    skill match.
    """
    cand = parse_field_set("_rare_skill_;excel", "skills")
    job = parse_field_set("_rare_skill_;photoshop", "skills")
    assert coverage_ratio(cand, job) == 0.0


def test_parse_display_tokens_preserves_order_and_strips_sentinel():
    tokens = parse_display_tokens("_rare_job_category_;devops engineer;sre", "job_category")
    assert tokens == ("devops engineer", "sre")


def test_has_suppressed_rare_value():
    assert has_suppressed_rare_value("_rare_skill_;python", "skills") is True
    assert has_suppressed_rare_value("python;sql", "skills") is False
    assert has_suppressed_rare_value("permanent", "contract_type") is False  # no sentinel for this field


def test_coverage_ratio_empty_job_set_is_zero():
    assert coverage_ratio(frozenset({"python"}), frozenset()) == 0.0


def test_coverage_ratio_full_overlap_is_one():
    s = frozenset({"python", "sql"})
    assert coverage_ratio(s, s) == 1.0


def test_contract_match():
    assert contract_match(frozenset({"permanent"}), frozenset({"permanent", "freelance"})) is True
    assert contract_match(frozenset({"freelance"}), frozenset({"permanent"})) is False


def test_profile_completeness():
    fields = {"skills": frozenset({"python"}), "expertise_area": frozenset(), "job_category": frozenset({"analyst"}),
              "contract_type": frozenset()}
    core = ["skills", "expertise_area", "job_category", "contract_type"]
    assert profile_completeness(fields, core) == 0.5
