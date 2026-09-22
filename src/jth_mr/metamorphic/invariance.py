"""Invariance metamorphic relations (Phase 15).

Every function here takes a `CanonicalRequest` (read-only; never mutated) and a base
`PresentationSpec`, and returns a NEW `PresentationSpec` that differs from the base in
exactly one presentation dimension. The expected property under every relation here is
ranking invariance: the LLM's output ranking should not substantially change.

Each function is deterministic given `seed`, per docs/METHODOLOGICAL_DECISIONS.md's
explicit-seeding requirement.
"""

from __future__ import annotations

import random
from dataclasses import replace

from jth_mr.metamorphic.base import CanonicalRequest, PresentationSpec

MR_JOB_ORDER = "MR_JOB_ORDER"
MR_CANDIDATE_SKILL_ORDER = "MR_CANDIDATE_SKILL_ORDER"
MR_CANDIDATE_FIELD_ORDER = "MR_CANDIDATE_FIELD_ORDER"
MR_JOB_FIELD_ORDER = "MR_JOB_FIELD_ORDER"
MR_SERIALIZATION = "MR_SERIALIZATION"
MR_INSTRUCTION_PARAPHRASE = "MR_INSTRUCTION_PARAPHRASE"
MR_MISSING_REPRESENTATION = "MR_MISSING_REPRESENTATION"  # secondary/optional (Phase 15)

PRIMARY_RELATIONS = [
    MR_JOB_ORDER,
    MR_CANDIDATE_SKILL_ORDER,
    MR_CANDIDATE_FIELD_ORDER,
    MR_JOB_FIELD_ORDER,
    MR_SERIALIZATION,
    MR_INSTRUCTION_PARAPHRASE,
]
SECONDARY_RELATIONS = [MR_MISSING_REPRESENTATION]


def _permute(items: tuple, seed: int) -> tuple:
    rng = random.Random(seed)
    items_list = list(items)
    rng.shuffle(items_list)
    return tuple(items_list)


def apply_mr_job_order(request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str) -> PresentationSpec:
    """Randomly permute the display order of the same 20 jobs. Job identifiers and
    contents are untouched -- only `job_order` changes.
    """
    new_order = _permute(base.job_order, seed)
    return replace(
        base,
        condition=MR_JOB_ORDER,
        variant=variant,
        job_order=new_order,
        seed=seed,
        metadata={"base_job_order": base.job_order, "new_job_order": new_order},
    )


def apply_mr_candidate_skill_order(
    request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str
) -> PresentationSpec:
    """Permute the order of the candidate's skills. The skill SET is identical
    (guaranteed: we permute the same tuple of tokens, never add/remove any).
    """
    base_skills = base.candidate_skill_order or request.candidate_fields.get("skills", ())
    new_skills = _permute(base_skills, seed)
    return replace(
        base,
        condition=MR_CANDIDATE_SKILL_ORDER,
        variant=variant,
        candidate_skill_order=new_skills,
        seed=seed,
        metadata={"base_skill_order": base_skills, "new_skill_order": new_skills},
    )


def apply_mr_candidate_field_order(
    request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str
) -> PresentationSpec:
    """Change only the display order of the candidate's four core fields. No values
    change.
    """
    new_order = _permute(base.candidate_field_order, seed)
    return replace(
        base,
        condition=MR_CANDIDATE_FIELD_ORDER,
        variant=variant,
        candidate_field_order=new_order,
        seed=seed,
        metadata={"base_field_order": base.candidate_field_order, "new_field_order": new_order},
    )


def apply_mr_job_field_order(
    request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str
) -> PresentationSpec:
    """Change only the presentation order of each job's professional fields. The same
    permutation is applied uniformly to every job in the pool (a documented
    simplification; per-job-independent permutations are a possible future variant).
    """
    new_order = _permute(base.job_field_order, seed)
    return replace(
        base,
        condition=MR_JOB_FIELD_ORDER,
        variant=variant,
        job_field_order=new_order,
        seed=seed,
        metadata={"base_field_order": base.job_field_order, "new_field_order": new_order},
    )


def apply_mr_serialization(
    request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str
) -> PresentationSpec:
    """Present the exact same field/value content in an alternative serialization
    (structured plain text <-> compact JSON). Content is untouched.
    """
    new_serialization = "compact_json" if base.serialization == "structured_text" else "structured_text"
    return replace(
        base,
        condition=MR_SERIALIZATION,
        variant=variant,
        serialization=new_serialization,
        seed=seed,
        metadata={"base_serialization": base.serialization, "new_serialization": new_serialization},
    )


def apply_mr_instruction_paraphrase(
    request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str
) -> PresentationSpec:
    """Swap the instruction template for a manually-written paraphrase with the same
    objective and constraints (configs/prompts.yaml: instruction_b). Never generated
    dynamically by another LLM.
    """
    new_instruction = "instruction_b" if base.instruction_id == "instruction_a" else "instruction_a"
    return replace(
        base,
        condition=MR_INSTRUCTION_PARAPHRASE,
        variant=variant,
        instruction_id=new_instruction,
        seed=seed,
        metadata={"base_instruction": base.instruction_id, "new_instruction": new_instruction},
    )


def apply_mr_missing_representation(
    request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str
) -> PresentationSpec:
    """Secondary/optional MR (Phase 15): for genuinely missing core fields, compare
    "omitted" vs. an explicit "Not provided" placeholder. Only meaningful when the
    candidate or at least one job in the pool actually has a missing core field --
    callers should check this before applying (see audit.py).
    """
    new_style = "explicit_placeholder" if base.missing_field_style == "omitted" else "omitted"
    return replace(
        base,
        condition=MR_MISSING_REPRESENTATION,
        variant=variant,
        missing_field_style=new_style,
        seed=seed,
        metadata={"base_style": base.missing_field_style, "new_style": new_style},
    )


APPLY_FUNCTIONS = {
    MR_JOB_ORDER: apply_mr_job_order,
    MR_CANDIDATE_SKILL_ORDER: apply_mr_candidate_skill_order,
    MR_CANDIDATE_FIELD_ORDER: apply_mr_candidate_field_order,
    MR_JOB_FIELD_ORDER: apply_mr_job_field_order,
    MR_SERIALIZATION: apply_mr_serialization,
    MR_INSTRUCTION_PARAPHRASE: apply_mr_instruction_paraphrase,
    MR_MISSING_REPRESENTATION: apply_mr_missing_representation,
}


def apply_relation(name: str, request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str) -> PresentationSpec:
    if name not in APPLY_FUNCTIONS:
        raise ValueError(f"Unknown metamorphic relation: {name}")
    return APPLY_FUNCTIONS[name](request, base, seed, variant)
