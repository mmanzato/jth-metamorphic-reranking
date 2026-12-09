"""Canonical semantic objects and presentation specs for the metamorphic engine
(Phase 15).

The key architectural split (per the design brief): a `CanonicalRequest` holds only
*semantic* content (candidate profile, job profiles, the set of jobs in the pool) and
is never mutated by an invariance transformation. A `PresentationSpec` holds only
*presentation* choices (display order of jobs/fields/skills, serialization style,
instruction wording) and is what every invariance metamorphic relation (MR_JOB_ORDER,
MR_CANDIDATE_SKILL_ORDER, MR_CANDIDATE_FIELD_ORDER, MR_JOB_FIELD_ORDER,
MR_SERIALIZATION, MR_INSTRUCTION_PARAPHRASE, MR_MISSING_REPRESENTATION) actually
transforms. Because invariance MRs only ever return a new `PresentationSpec` and never
touch the `CanonicalRequest`, `canonicalize(source) == canonicalize(transformed)` holds
by construction for every invariance MR -- the audit engine (audit.py) verifies this
was not violated by a buggy transformation.

The monotonicity MR (Phase 16) is architecturally different: it DOES produce a new
`CanonicalRequest` (one skill added to the candidate profile) and lives in its own
module (`monotonicity.py`), never sharing a code path with the invariance MRs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from jth_mr.data.schemas import CORE_LIST_FIELDS
from jth_mr.utils.hashing import content_hash

DEFAULT_FIELD_ORDER: tuple[str, ...] = tuple(CORE_LIST_FIELDS)  # skills, expertise_area, job_category, contract_type


@dataclass(frozen=True)
class CanonicalJobEntry:
    job_id: str
    fields: dict[str, tuple[str, ...]]  # field_name -> ordered tuple of raw tokens (order preserved from source)


@dataclass(frozen=True)
class CanonicalRequest:
    """The semantic content of one (query, condition-independent) re-ranking request."""

    query_id: str
    candidate_id: str
    candidate_fields: dict[str, tuple[str, ...]]
    job_entries: tuple[CanonicalJobEntry, ...]  # order here is arbitrary/pool order, NOT display order


@dataclass(frozen=True)
class PresentationSpec:
    """Everything about HOW a `CanonicalRequest` is rendered into a prompt -- the only
    thing invariance metamorphic relations are allowed to change.
    """

    condition: str  # "source", "MR_JOB_ORDER", "MR_CANDIDATE_SKILL_ORDER", ...
    variant: str  # e.g. "seed101", "variant_b", "replicate_1"
    job_order: tuple[str, ...]  # job_ids in display order
    candidate_field_order: tuple[str, ...] = DEFAULT_FIELD_ORDER
    job_field_order: tuple[str, ...] = DEFAULT_FIELD_ORDER
    candidate_skill_order: tuple[str, ...] | None = None  # None = use candidate_fields["skills"] order as-is
    serialization: str = "structured_text"  # "structured_text" | "compact_json"
    instruction_id: str = "instruction_a"  # "instruction_a" (source) | "instruction_b" (paraphrase)
    missing_field_style: str = "omitted"  # "omitted" | "explicit_placeholder"
    # D48 (JBCS revision, E4): explicit display tags aligned with `job_order` (tag of
    # the job shown at position i). None = the original positional scheme
    # (J01..J20 by display position), so every pre-D48 prompt renders byte-identically.
    job_tags: tuple[str, ...] | None = None
    seed: int | None = None
    metadata: dict = field(default_factory=dict)


def canonical_dict(request: CanonicalRequest) -> dict:
    """Order-independent, presentation-independent dict representation used for
    content hashing (Phase 18/30's `canonicalize()` requirement).
    """
    return {
        "query_id": request.query_id,
        "candidate_id": request.candidate_id,
        "candidate_fields": {k: sorted(v) for k, v in request.candidate_fields.items()},
        "job_entries": sorted(
            (
                {
                    "job_id": entry.job_id,
                    "fields": {k: sorted(v) for k, v in entry.fields.items()},
                }
                for entry in request.job_entries
            ),
            key=lambda e: e["job_id"],
        ),
    }


def canonicalize(request: CanonicalRequest) -> str:
    """Content hash of the canonical (order/presentation-independent) semantic content.

    `canonicalize(source) == canonicalize(MR_X(source))` must hold for every invariance
    MR (tested in tests/test_metamorphic_invariance.py), since invariance MRs never
    construct a new CanonicalRequest -- they only vary the PresentationSpec.
    """
    return content_hash(canonical_dict(request))


@dataclass
class AuditResult:
    """Result of auditing one metamorphic condition.

    `status` is the authoritative three-way outcome (added 2026-09-23, see
    docs/METHODOLOGICAL_DECISIONS.md D18):

    - "PASSED": the transformation is applicable, was genuinely applied (differs from
      source in exactly its intended dimension), and no unexpected field changed.
    - "NOT_APPLICABLE": no non-identity transformation was mathematically possible for
      this query (e.g. permuting a candidate's single-skill list). Not a bug, not a
      valid test case -- must be excluded from statistical summaries, never counted as
      passed.
    - "FAILED": either the transformation was applicable but did not actually change
      anything (a no-op that should have been a real transformation), or it changed
      something outside its intended dimension. The pipeline must not send this
      prompt to any provider (`run_audit_or_raise`).

    `passed` is kept as a simple boolean convenience (`status == "PASSED"`) for
    call sites that only need a yes/no gate.
    """

    mr_name: str
    passed: bool
    details: dict
    status: str = "PASSED"
