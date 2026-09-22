"""Canonical schema definitions for the JTH dataset, verified empirically against the
downloaded v1.1 CSVs on 2026-09-22 (see docs/DATASET_NOTES.md). This module is the
single source of truth for column names, the funnel stage order, and the core
human-entered professional fields used throughout the project.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------------
# Verified column lists (DATASET_NOTES.md §4)
# ---------------------------------------------------------------------------------

CANDIDATE_ID_COL = "candidate_id"
JOB_ID_COL = "job_id"
APPLICATION_ID_COL = "application_id"

# Funnel date columns, in verified chronological order (DATASET_NOTES.md §7).
# This order was derived empirically from (1) 100% pairwise within-row monotonicity
# and (2) the non-null pattern per `last_stage_reached` label — NOT from string
# sorting of the stage labels.
FUNNEL_DATE_COLUMNS: list[str] = [
    "spontaneous_application_date",
    "shortlist_date",
    "qualification_date",
    "resume_sent_to_company_date",
    "1st_interview_date",
    "2nd_interview_date",
    "3rd_interview_date",
    "4th_interview_date",
    "job_offer_proposed_date",
    "job_offer_accepted_date",
]

# Terminal marker column: always chronologically last (or absent) but not itself a
# `last_stage_reached` label; excluded from FUNNEL_DATE_COLUMNS / stage_depth mapping,
# but included in process_start_time's min() for parity with the official
# binary_splitter.py (which does not special-case it either).
END_OF_PROCESS_COL = "end_of_process_date"

ALL_HISTORY_DATE_COLUMNS: list[str] = [*FUNNEL_DATE_COLUMNS, END_OF_PROCESS_COL]

LAST_STAGE_REACHED_COL = "last_stage_reached"
APPLICATION_SOURCE_COL = "application_source"

HISTORY_COLUMNS: list[str] = [
    APPLICATION_ID_COL,
    CANDIDATE_ID_COL,
    JOB_ID_COL,
    *ALL_HISTORY_DATE_COLUMNS,
    LAST_STAGE_REACHED_COL,
    APPLICATION_SOURCE_COL,
]

# Verified funnel order -> stage_depth mapping (DATASET_NOTES.md §7, table).
# depth 0 = shallowest (Application Made), depth 9 = deepest (Offer Accepted).
STAGE_DEPTH_ORDER: list[str] = [
    "Application Made",
    "Shortlist",
    "Qualification",
    "Resume Sent",
    "1st Interview",
    "2nd Interview",
    "3rd Interview",
    "4th Interview",
    "Offer Received",
    "Offer Accepted",
]
STAGE_DEPTH_MAP: dict[str, int] = {label: i for i, label in enumerate(STAGE_DEPTH_ORDER)}

# --- Core human-entered professional fields (D1, D7) ---
# These are the ONLY fields sent to any LLM provider and the ONLY fields used by the
# primary retriever. Semicolon-separated list fields vs. scalar fields are marked.
CORE_LIST_FIELDS: list[str] = ["skills", "expertise_area", "job_category", "contract_type"]
CORE_CANDIDATE_FIELDS: list[str] = CORE_LIST_FIELDS
CORE_JOB_FIELDS: list[str] = CORE_LIST_FIELDS

# Other human-entered (non-LLM-inferred) columns that exist but are NOT sent to any
# LLM provider and are NOT used as retriever/profile-completeness fields in the
# primary experiment (D1): candidate_id, source, salary fields, zipcode, years_experience.
CANDIDATE_CORE_COLUMNS: list[str] = [
    CANDIDATE_ID_COL, "create_date", "skills", "expertise_area", "job_category",
    "years_experience", "actual_salary", "actual_daily_salary", "contract_type",
    "zipcode", "source",
]
JOB_CORE_COLUMNS: list[str] = [
    JOB_ID_COL, "create_date", "job_category", "skills", "contract_type",
    "expertise_area", "years_experience", "zipcode", "salary", "daily_rate", "source",
]

# Rare-value sentinels (D2, DATASET_NOTES.md §6): represent suppressed infrequent
# values for anonymity, never a real shared/matchable value. Verified empirically to
# exist for THREE of the four core list fields (skills, expertise_area, job_category);
# contract_type has a small closed vocabulary (3 values) and no such sentinel.
RARE_SKILL_SENTINEL = "_rare_skill_"
RARE_VALUE_SENTINELS: dict[str, str] = {
    "skills": RARE_SKILL_SENTINEL,
    "expertise_area": "_rare_expertise_area_",
    "job_category": "_rare_job_category_",
}

# All llm_* columns are explicitly excluded from the primary experiment (D1). This
# constant exists so validation/EDA code can enumerate them for descriptive purposes
# without ever routing them into prompts or retriever features.
LLM_COLUMN_PREFIX = "llm_"


class CandidateProfile(BaseModel):
    """Canonical semantic representation of a candidate's core professional profile.

    This is the object every metamorphic transformation operates on internally before
    any presentation-specific rendering — the "canonical semantic object" referenced in
    the design brief's Phase 15.
    """

    candidate_id: str
    skills: frozenset[str] = Field(default_factory=frozenset)
    expertise_area: frozenset[str] = Field(default_factory=frozenset)
    job_category: frozenset[str] = Field(default_factory=frozenset)
    contract_type: frozenset[str] = Field(default_factory=frozenset)

    model_config = {"frozen": True}


class JobProfile(BaseModel):
    """Canonical semantic representation of a job's core professional profile."""

    job_id: str
    skills: frozenset[str] = Field(default_factory=frozenset)
    expertise_area: frozenset[str] = Field(default_factory=frozenset)
    job_category: frozenset[str] = Field(default_factory=frozenset)
    contract_type: frozenset[str] = Field(default_factory=frozenset)

    model_config = {"frozen": True}
