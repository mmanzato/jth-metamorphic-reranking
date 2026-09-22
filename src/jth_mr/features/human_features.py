"""Parsing and feature helpers for the core human-entered professional fields.

This is the single place where semicolon-separated list fields are parsed, where the
rare-value sentinels are stripped (D2), and where basic professional-match features
(coverage ratios, contract match) are computed. Both the primary retriever
(src/jth_mr/retrieval/logistic.py) and the prompt builder
(src/jth_mr/prompts/builder.py) depend on this module so their notion of "the
candidate's skills/expertise areas/job categories" is always identical.

D2 update (verified 2026-09-22): the rare-value sentinel pattern is NOT specific to
`skills`. Two more core fields carry an analogous sentinel for suppressed infrequent
values: `_rare_expertise_area_` (expertise_area) and `_rare_job_category_`
(job_category). `contract_type` has a small closed vocabulary (3 values) and no such
sentinel. See docs/DATASET_NOTES.md §6 and docs/METHODOLOGICAL_DECISIONS.md D2.
"""

from __future__ import annotations

from jth_mr.data.schemas import RARE_VALUE_SENTINELS


def parse_list_field(raw: str | float | None) -> list[str]:
    """Parse a raw semicolon-separated CSV field into an ordered list of trimmed,
    lower-cased, non-empty tokens. Preserves original order and duplicates for
    presentation purposes (use `parse_field_set` for matching).
    """
    if raw is None or (isinstance(raw, float)):
        return []
    text = str(raw).strip()
    if not text or text.lower() == "nan":
        return []
    return [tok.strip() for tok in text.split(";") if tok.strip()]


def parse_field_set(raw: str | float | None, field_name: str, *, drop_rare_sentinel: bool = True) -> frozenset[str]:
    """Parse a core list field into a set suitable for overlap/matching computations.

    D2: the field's rare-value sentinel (if any -- see `RARE_VALUE_SENTINELS`) is
    dropped by default because it represents suppressed rare-value information, not an
    actual shared value — see docs/METHODOLOGICAL_DECISIONS.md D2.
    """
    tokens = parse_list_field(raw)
    sentinel = RARE_VALUE_SENTINELS.get(field_name)
    if drop_rare_sentinel and sentinel is not None:
        tokens = [t for t in tokens if t != sentinel]
    return frozenset(tokens)


def parse_display_tokens(raw: str | float | None, field_name: str) -> tuple[str, ...]:
    """Order-preserving token list for PROMPT DISPLAY (as opposed to `parse_field_set`,
    which is for matching). The field's rare-value sentinel is stripped here too (D2):
    showing an uninterpretable literal token to the LLM risks it being misread as a
    real value, and it carries no professional information on its own.
    """
    tokens = parse_list_field(raw)
    sentinel = RARE_VALUE_SENTINELS.get(field_name)
    if sentinel is not None:
        tokens = [t for t in tokens if t != sentinel]
    return tuple(tokens)


def has_suppressed_rare_value(raw: str | float | None, field_name: str) -> bool:
    """Whether the raw field contains its rare-value sentinel (if the field has one),
    retained as a separate boolean signal rather than silently discarded (D2). Not
    sent to any LLM provider in the primary condition.
    """
    sentinel = RARE_VALUE_SENTINELS.get(field_name)
    if sentinel is None:
        return False
    return sentinel in parse_list_field(raw)


def coverage_ratio(candidate_set: frozenset[str], job_set: frozenset[str]) -> float:
    """Fraction of the job's required tokens that the candidate also has.

    Mirrors the official baseline's `skill_coverage`-style features
    (DATASET_NOTES.md §10) but always operates on rare-value-stripped sets.
    Returns 0.0 when the job set is empty (no denominator).
    """
    if not job_set:
        return 0.0
    return len(candidate_set & job_set) / len(job_set)


def contract_match(candidate_contracts: frozenset[str], job_contracts: frozenset[str]) -> bool:
    """Whether the candidate accepts at least one of the job's contract type(s)."""
    return bool(candidate_contracts & job_contracts)


def profile_completeness(fields: dict[str, frozenset[str] | list[str]], core_fields: list[str]) -> float:
    """Fraction of `core_fields` that are non-empty for this profile (Phase 7).

    `completeness = available_core_fields / len(core_fields)`. A field counts as
    "available" if its parsed value is non-empty.
    """
    if not core_fields:
        return 0.0
    available = sum(1 for f in core_fields if fields.get(f))
    return available / len(core_fields)
