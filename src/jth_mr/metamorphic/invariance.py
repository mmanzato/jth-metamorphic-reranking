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

# D48 (JBCS revision, E4): factorial decomposition of MR_JOB_ORDER, which changes
# display position AND the positional temporary tag together. With the SAME seed:
#   MR_JOB_ORDER_FIXED_ID  -- position changes, every job keeps its SOURCE tag;
#   MR_ID_PERMUTATION      -- position unchanged, every job receives the tag it gets
#                             under MR_JOB_ORDER(seed);
#   MR_NEUTRAL_ID          -- position unchanged, tags replaced by non-ordinal codes.
# MR_JOB_ORDER(seed) = position change + tag change, so {SOURCE, FIXED_ID, ID_PERM,
# JOB_ORDER} at one seed is a full 2x2 design over (position, tag).
MR_JOB_ORDER_FIXED_ID = "MR_JOB_ORDER_FIXED_ID"
MR_ID_PERMUTATION = "MR_ID_PERMUTATION"
MR_NEUTRAL_ID = "MR_NEUTRAL_ID"
TAG_DECOMPOSITION_RELATIONS = [MR_JOB_ORDER_FIXED_ID, MR_ID_PERMUTATION, MR_NEUTRAL_ID]

# Neutral codes: prefix "X" + a 2-digit number drawn without replacement from 10..99,
# in random order, so codes carry no ordinal relation to display position and fall
# outside the J01..J20 range. Letter-only codes were tried first and broke the local
# constrained decoders (context-dependent BPE segmentation of letter trigrams); the
# "letter + two digits" shape tokenizes like the J-tags. Equal-length -> prefix-free.
NEUTRAL_TAG_PREFIX = "X"
NEUTRAL_TAG_NUMBERS = range(10, 100)

PRIMARY_RELATIONS = [
    MR_JOB_ORDER,
    MR_CANDIDATE_SKILL_ORDER,
    MR_CANDIDATE_FIELD_ORDER,
    MR_JOB_FIELD_ORDER,
    MR_SERIALIZATION,
    MR_INSTRUCTION_PARAPHRASE,
]
SECONDARY_RELATIONS = [MR_MISSING_REPRESENTATION]


MAX_NON_IDENTITY_RETRIES = 50


def _permute(items: tuple, seed: int) -> tuple:
    """Legacy single-shuffle permutation (kept only as the seed-0 building block for
    `permute_non_identity`; do not call directly for a metamorphic transformation --
    it can land on the identity permutation by chance and silently produce a no-op
    test case. See D18 in docs/METHODOLOGICAL_DECISIONS.md, the correction found on
    2026-09-23.
    """
    rng = random.Random(seed)
    items_list = list(items)
    rng.shuffle(items_list)
    return tuple(items_list)


def permute_non_identity(items: tuple, seed: int) -> tuple | None:
    """Deterministically produce a permutation of `items` that is GUARANTEED to differ
    from `items` itself (D18), or return `None` if no such permutation exists (i.e.
    `len(items) <= 1`, or -- pathologically -- all elements are equal).

    Algorithm: shuffle with `seed`; if the result equals the input, deterministically
    derive a new seed (`derive_seed(seed, "retry", attempt)`) and reshuffle, up to
    `MAX_NON_IDENTITY_RETRIES` times; if still stuck (astronomically unlikely for
    n >= 3, possible for n == 2 only if repeatedly unlucky), fall back to a forced
    swap of the first two elements that differ, which is guaranteed non-identity
    whenever at least two elements are distinct.
    """
    from jth_mr.utils.seeds import derive_seed

    n = len(items)
    if n <= 1:
        return None

    candidate = _permute(items, seed)
    attempt = 0
    while candidate == items and attempt < MAX_NON_IDENTITY_RETRIES:
        attempt += 1
        candidate = _permute(items, derive_seed(seed, "retry", attempt))

    if candidate != items:
        return candidate

    # Forced fallback: swap the first pair of positions holding different values.
    items_list = list(items)
    for i in range(n):
        for j in range(i + 1, n):
            if items_list[i] != items_list[j]:
                items_list[i], items_list[j] = items_list[j], items_list[i]
                return tuple(items_list)
    return None  # all elements are equal -- no non-identity permutation is possible


def apply_mr_job_order(request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str) -> PresentationSpec:
    """Randomly permute the display order of the same 20 jobs. Job identifiers and
    contents are untouched -- only `job_order` changes. Guaranteed non-identity (D18)
    unless the pool has <= 1 job, in which case `applicable=False` is recorded.
    """
    new_order = permute_non_identity(base.job_order, seed)
    applicable = len(base.job_order) > 1
    transformed = new_order is not None and new_order != base.job_order
    final_order = new_order if new_order is not None else base.job_order
    return replace(
        base,
        condition=MR_JOB_ORDER,
        variant=variant,
        job_order=final_order,
        seed=seed,
        metadata={"base_job_order": base.job_order, "new_job_order": final_order,
                  "applicable": applicable, "transformation_applied": transformed},
    )


def apply_mr_candidate_skill_order(
    request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str
) -> PresentationSpec:
    """Permute the order of the candidate's skills. The skill SET is identical
    (guaranteed: we permute the same tuple of tokens, never add/remove any).
    `applicable=False` when the candidate has <= 1 skill token (D18) -- no non-identity
    ordering exists in that case.
    """
    base_skills = base.candidate_skill_order or request.candidate_fields.get("skills", ())
    new_skills = permute_non_identity(base_skills, seed)
    applicable = len(base_skills) > 1
    transformed = new_skills is not None and new_skills != base_skills
    final_skills = new_skills if new_skills is not None else base_skills
    return replace(
        base,
        condition=MR_CANDIDATE_SKILL_ORDER,
        variant=variant,
        candidate_skill_order=final_skills,
        seed=seed,
        metadata={"base_skill_order": base_skills, "new_skill_order": final_skills,
                  "applicable": applicable, "transformation_applied": transformed},
    )


def apply_mr_candidate_field_order(
    request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str
) -> PresentationSpec:
    """Change only the display order of the candidate's four core fields. No values
    change. The four field NAMES are always distinct, so this is always applicable
    and `permute_non_identity` guarantees a genuine reordering (D18).
    """
    new_order = permute_non_identity(base.candidate_field_order, seed)
    applicable = len(base.candidate_field_order) > 1
    transformed = new_order is not None and new_order != base.candidate_field_order
    final_order = new_order if new_order is not None else base.candidate_field_order
    return replace(
        base,
        condition=MR_CANDIDATE_FIELD_ORDER,
        variant=variant,
        candidate_field_order=final_order,
        seed=seed,
        metadata={"base_field_order": base.candidate_field_order, "new_field_order": final_order,
                  "applicable": applicable, "transformation_applied": transformed},
    )


def apply_mr_job_field_order(
    request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str
) -> PresentationSpec:
    """Change only the presentation order of each job's professional fields. The same
    permutation is applied uniformly to every job in the pool (a documented
    simplification; per-job-independent permutations are a possible future variant).
    Always applicable (4 distinct field names); guaranteed non-identity (D18).
    """
    new_order = permute_non_identity(base.job_field_order, seed)
    applicable = len(base.job_field_order) > 1
    transformed = new_order is not None and new_order != base.job_field_order
    final_order = new_order if new_order is not None else base.job_field_order
    return replace(
        base,
        condition=MR_JOB_FIELD_ORDER,
        variant=variant,
        job_field_order=final_order,
        seed=seed,
        metadata={"base_field_order": base.job_field_order, "new_field_order": final_order,
                  "applicable": applicable, "transformation_applied": transformed},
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
        metadata={"base_serialization": base.serialization, "new_serialization": new_serialization,
                  "applicable": True, "transformation_applied": new_serialization != base.serialization},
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
        metadata={"base_instruction": base.instruction_id, "new_instruction": new_instruction,
                  "applicable": True, "transformation_applied": new_instruction != base.instruction_id},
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
        metadata={"base_style": base.missing_field_style, "new_style": new_style,
                  "applicable": True, "transformation_applied": new_style != base.missing_field_style},
    )


def positional_tags(n: int) -> tuple[str, ...]:
    return tuple(f"J{i:02d}" for i in range(1, n + 1))


def effective_tags(spec: PresentationSpec) -> tuple[str, ...]:
    """Tags actually rendered for each display position of `spec`."""
    return spec.job_tags if spec.job_tags is not None else positional_tags(len(spec.job_order))


def tag_of_job(spec: PresentationSpec) -> dict[str, str]:
    return dict(zip(spec.job_order, effective_tags(spec)))


def apply_mr_job_order_fixed_id(request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str) -> PresentationSpec:
    """Same permutation as MR_JOB_ORDER(seed), but each job keeps its SOURCE tag."""
    source_tags = tag_of_job(base)
    new_order = permute_non_identity(base.job_order, seed)
    applicable = len(base.job_order) > 1
    final_order = new_order if new_order is not None else base.job_order
    new_tags = tuple(source_tags[j] for j in final_order)
    return replace(
        base, condition=MR_JOB_ORDER_FIXED_ID, variant=variant, job_order=final_order,
        job_tags=new_tags, seed=seed,
        metadata={"applicable": applicable, "transformation_applied": final_order != base.job_order},
    )


def apply_mr_id_permutation(request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str) -> PresentationSpec:
    """Display order unchanged; each job receives the tag MR_JOB_ORDER(seed) gives it."""
    new_order = permute_non_identity(base.job_order, seed)
    applicable = len(base.job_order) > 1
    final_order = new_order if new_order is not None else base.job_order
    tag_under_job_order = dict(zip(final_order, positional_tags(len(final_order))))
    new_tags = tuple(tag_under_job_order[j] for j in base.job_order)
    return replace(
        base, condition=MR_ID_PERMUTATION, variant=variant, job_tags=new_tags, seed=seed,
        metadata={"applicable": applicable, "transformation_applied": new_tags != effective_tags(base)},
    )


def neutral_tags(n: int, seed: int) -> tuple[str, ...]:
    rng = random.Random(seed)
    return tuple(f"{NEUTRAL_TAG_PREFIX}{k:02d}" for k in rng.sample(list(NEUTRAL_TAG_NUMBERS), n))


def apply_mr_neutral_id(request: CanonicalRequest, base: PresentationSpec, seed: int, variant: str) -> PresentationSpec:
    """Display order unchanged; J01..J20 replaced by random non-ordinal codes."""
    new_tags = neutral_tags(len(base.job_order), seed)
    return replace(
        base, condition=MR_NEUTRAL_ID, variant=variant, job_tags=new_tags, seed=seed,
        metadata={"applicable": len(base.job_order) > 0, "transformation_applied": new_tags != effective_tags(base)},
    )


APPLY_FUNCTIONS = {
    MR_JOB_ORDER_FIXED_ID: apply_mr_job_order_fixed_id,
    MR_ID_PERMUTATION: apply_mr_id_permutation,
    MR_NEUTRAL_ID: apply_mr_neutral_id,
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
