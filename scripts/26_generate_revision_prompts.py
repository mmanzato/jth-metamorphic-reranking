#!/usr/bin/env python3
"""Generate the JBCS-revision prompts (D48) into artifacts/prompts/revision/.

Two prompt families, both built from the SAME frozen final sample, candidate pools and
CanonicalRequest construction as scripts/07_generate_prompts.py:

E4 -- order/identifier decomposition of MR_JOB_ORDER (all 500 queries):
    MR_JOB_ORDER_FIXED_ID  x seeds 101/202/303  (position changes, tags stay)
    MR_ID_PERMUTATION      x seeds 101/202/303  (tags change, position stays)
    MR_NEUTRAL_ID          x 1                  (non-ordinal codes, position stays)

E6 -- permutation self-consistency (PSC) mitigation:
    PSC_B_JOB_ORDER x seeds 404/505/606 (all 500 queries). Together with SOURCE rep2
        (from E1) this is an independent second set of 4 presentations, mirroring
        set A = {SOURCE rep1, MR_JOB_ORDER seeds 101/202/303} of the original run.
    PSC_<MR> x seeds 101/202/303 for 4 always-applicable MRs on a frozen 200-query
        subset: the MR applied first, then the same job-order permutation as set A.
        With the original MR prompt (v1) this gives a 4-presentation set under the MR.

Integrity gate: before writing anything, every ORIGINAL final prompt (SOURCE + all MRs)
is re-rendered with the current code and its prompt_hash compared against the file on
disk; any mismatch aborts (the D48 code changes must not alter a single pre-existing
prompt).

Condition names are deliberately disjoint from the original ones, and the revision
runner writes to separate raw_responses/rankings directories (`--which revision` in
scripts/10), so no pre-existing analysis can pick these rows up.

Usage:
    python scripts/26_generate_revision_prompts.py
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from jth_mr.data.preprocess import read_canonical_parquet  # noqa: E402
from jth_mr.metamorphic.audit import MetamorphicAuditError, audit_invariance, run_audit_or_raise  # noqa: E402
from jth_mr.metamorphic.base import PresentationSpec  # noqa: E402
from jth_mr.metamorphic.invariance import (  # noqa: E402
    MR_CANDIDATE_FIELD_ORDER,
    MR_ID_PERMUTATION,
    MR_INSTRUCTION_PARAPHRASE,
    MR_JOB_FIELD_ORDER,
    MR_JOB_ORDER,
    MR_JOB_ORDER_FIXED_ID,
    MR_MISSING_REPRESENTATION,
    MR_NEUTRAL_ID,
    MR_SERIALIZATION,
    apply_relation,
)
from jth_mr.metamorphic.monotonicity import first_valid_monotonicity_case  # noqa: E402
from jth_mr.prompts.builder import build_ranking_request  # noqa: E402
from jth_mr.prompts.templates import load_prompt_templates  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.seeds import derive_seed  # noqa: E402

logger = get_logger("scripts.26_generate_revision_prompts")

E4_SEEDS = [101, 202, 303]  # identical to MR_JOB_ORDER's frozen seeds (experiment.yaml)
PSC_B_SEEDS = [404, 505, 606]
PSC_MRS = [MR_SERIALIZATION, MR_JOB_FIELD_ORDER, MR_INSTRUCTION_PARAPHRASE, MR_CANDIDATE_FIELD_ORDER]
PSC_SUBSET_N = 200
PSC_SUBSET_SEED_LABEL = "D48_psc_subset"


def _load_07():
    spec = importlib.util.spec_from_file_location("gen07", Path(__file__).resolve().parent / "07_generate_prompts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def psc_subset(query_ids: list[str], base_seed: int) -> set[str]:
    rng = random.Random(derive_seed(base_seed, PSC_SUBSET_SEED_LABEL))
    return set(rng.sample(sorted(query_ids), PSC_SUBSET_N))


def main() -> None:
    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    templates = load_prompt_templates(root)
    gen07 = _load_07()
    seed = exp_cfg["random_seed"]
    mr_cfg = exp_cfg["metamorphic"]

    processed_dir = root / paths_cfg["processed_data_dir"]
    final_dir = root / paths_cfg["prompts_dir"] / "final"
    out_dir = root / paths_cfg["prompts_dir"] / "revision"

    sample = pd.read_parquet(processed_dir / "sample_final.parquet")
    pools = pd.read_parquet(root / paths_cfg["candidate_pools_dir"] / "candidate_pools.parquet")
    pools["pool_job_ids"] = pools["pool_job_ids"].apply(json.loads)
    pools = pools.set_index("query_id")
    candidates_df = read_canonical_parquet(processed_dir / "candidates.parquet")
    jobs_df = read_canonical_parquet(processed_dir / "jobs.parquet")

    query_ids = sorted(sample["query_id"])
    psc_ids = psc_subset(query_ids, seed)

    # ---------------- Integrity gate: original prompts must re-render identically ----------------
    original = {}
    for f in final_dir.glob("*.json"):
        with f.open(encoding="utf-8") as fh:
            d = json.load(fh)
        original[d["request_id"]] = d["ranking_request"]["prompt_hash"]

    payloads: list[tuple[str, dict]] = []
    n_checked, mismatches = 0, []

    def check(req_id: str, request, spec):
        nonlocal n_checked
        rr, _ = build_ranking_request(req_id, request, spec, templates)
        if req_id in original:
            n_checked += 1
            if rr.prompt_hash != original[req_id]:
                mismatches.append(req_id)

    def emit(req_id: str, query_id: str, request, base_spec: PresentationSpec, spec: PresentationSpec,
             mr_name: str, variant: str, audit_pairs: list[tuple[PresentationSpec, PresentationSpec]], extra=None):
        for a, b in audit_pairs:
            result = audit_invariance(request, a, b)
            if result.status != "PASSED":
                raise MetamorphicAuditError(f"{req_id}: audit {result.status} {result.details}")
            run_audit_or_raise(result)
        rr, tag_map = build_ranking_request(req_id, request, spec, templates)
        payloads.append((req_id, {
            "request_id": req_id, "query_id": query_id, "mr_name": mr_name, "variant": variant,
            "ranking_request": rr.model_dump(), "tag_to_job_id": tag_map, "extra": extra or {},
        }))

    for row in sample.itertuples(index=False):
        qid = row.query_id
        pool_ids = pools.loc[qid, "pool_job_ids"]
        request = gen07.build_canonical_request(qid, row.candidate_id, pool_ids, candidates_df, jobs_df)
        base = PresentationSpec(condition="source", variant="source", job_order=tuple(pool_ids))

        # --- integrity gate: SOURCE + every original MR ---
        check(f"{qid}__source__source", request, base)
        for mr in mr_cfg["enabled_relations"] + mr_cfg.get("secondary_relations", []):
            if mr == MR_JOB_ORDER:
                sv = [(s, f"seed{s}") for s in mr_cfg["job_order_seeds"]]
            else:
                sv = [(derive_seed(seed, qid, mr), "v1")]
            for s, v in sv:
                if mr == MR_MISSING_REPRESENTATION and not gen07.has_any_missing_core_field(request):
                    continue
                t = apply_relation(mr, request, base, s, v)
                if audit_invariance(request, base, t).status == "PASSED":
                    check(f"{qid}__{mr}__{v}", request, t)
        case = first_valid_monotonicity_case(request, base.job_order)
        if case is not None:
            mono = PresentationSpec(condition="MR_MONOTONICITY", variant="v1", job_order=base.job_order)
            check(f"{qid}__MR_MONOTONICITY__v1", case.new_request, mono)

        # --- E4: order / identifier decomposition ---
        for s in E4_SEEDS:
            for mr in (MR_JOB_ORDER_FIXED_ID, MR_ID_PERMUTATION):
                t = apply_relation(mr, request, base, s, f"seed{s}")
                emit(f"{qid}__{mr}__seed{s}", qid, request, base, t, mr, f"seed{s}", [(base, t)])
        t = apply_relation(MR_NEUTRAL_ID, request, base, derive_seed(seed, qid, MR_NEUTRAL_ID), "v1")
        emit(f"{qid}__{MR_NEUTRAL_ID}__v1", qid, request, base, t, MR_NEUTRAL_ID, "v1", [(base, t)])

        # --- E6: PSC set B (independent job-order permutations) ---
        for s in PSC_B_SEEDS:
            t = apply_relation(MR_JOB_ORDER, request, base, s, f"seed{s}")
            t = replace(t, condition="PSC_B_JOB_ORDER")
            emit(f"{qid}__PSC_B_JOB_ORDER__seed{s}", qid, request, base, t, "PSC_B_JOB_ORDER", f"seed{s}",
                 [(base, replace(t, condition=MR_JOB_ORDER))])

        # --- E6: PSC under MR (MR first, then the set-A job-order permutation) ---
        if qid in psc_ids:
            for mr in PSC_MRS:
                mr_spec = apply_relation(mr, request, base, derive_seed(seed, qid, mr), "v1")
                for s in mr_cfg["job_order_seeds"]:
                    jo_on_mr = apply_relation(MR_JOB_ORDER, request, mr_spec, s, f"seed{s}")
                    final = replace(jo_on_mr, condition=f"PSC_{mr}")
                    # audit both steps: base->MR (the MR itself) and MR->MR+JO (job order only)
                    emit(f"{qid}__PSC_{mr}__seed{s}", qid, request, base, final, f"PSC_{mr}", f"seed{s}",
                         [(base, mr_spec), (mr_spec, jo_on_mr)], extra={"psc_subset": True})

    logger.info("Integrity gate: %d original prompts re-rendered, %d mismatches (of %d on disk).",
                n_checked, len(mismatches), len(original))
    if mismatches or n_checked != len(original):
        logger.error("ABORT: original prompts changed or not all re-rendered: %s", mismatches[:10])
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.json"):
        stale.unlink()
    counts: dict[str, int] = {}
    for req_id, payload in payloads:
        with (out_dir / f"{req_id}.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        counts[payload["mr_name"]] = counts.get(payload["mr_name"], 0) + 1
    with (out_dir.parent / "revision_psc_subset_query_ids.json").open("w", encoding="utf-8") as fh:
        json.dump({"n": len(psc_ids), "query_ids": sorted(psc_ids)}, fh, indent=2)
    for k, v in sorted(counts.items()):
        logger.info("  %-40s %d", k, v)
    logger.info("Wrote %d revision prompts to %s", len(payloads), out_dir)


if __name__ == "__main__":
    main()
