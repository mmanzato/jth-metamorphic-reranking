#!/usr/bin/env python3
"""D50: pool-size variation on JTH (K = 10 and K = 40), answering R2's "fixed Top-20".

Subset: the frozen 200-query PSC subset (D48). For each query:
  K=10: the first 10 jobs of the frozen top-20 pool (retriever order);
  K=40: the frozen retriever's top-40 (scripts/05 logic, k=40); its first 20 must equal
        the frozen top-20 pool exactly (checked; abort otherwise).
Per K, prompts: SOURCE (x3 replicates at run time), MR_JOB_ORDER x 101/202/303,
MR_SERIALIZATION, MR_JOB_FIELD_ORDER, MR_INSTRUCTION_PARAPHRASE. Query IDs are suffixed
("q_123@k10") so every K is its own unit. Output: artifacts/prompts/poolsize/; run with
`--which poolsize`. The K=20 reference is the original final run on the same queries.
Note: with K=10 the held-out job can fall outside the pool, so this part reports
sensitivity (Delta/TOST) only.
"""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from jth_mr.data.preprocess import read_canonical_parquet  # noqa: E402
from jth_mr.metamorphic.audit import audit_invariance  # noqa: E402
from jth_mr.metamorphic.base import PresentationSpec  # noqa: E402
from jth_mr.metamorphic.invariance import (  # noqa: E402
    MR_INSTRUCTION_PARAPHRASE,
    MR_JOB_FIELD_ORDER,
    MR_JOB_ORDER,
    MR_SERIALIZATION,
    apply_relation,
)
from jth_mr.prompts.builder import build_ranking_request  # noqa: E402
from jth_mr.prompts.templates import load_prompt_templates  # noqa: E402
from jth_mr.retrieval.eligibility import JobEligibilityIndex  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.seeds import derive_seed  # noqa: E402

logger = get_logger("scripts.29_build_poolsize_prompts")
SEED = 42
KS = [10, 40]
MRS = [MR_SERIALIZATION, MR_JOB_FIELD_ORDER, MR_INSTRUCTION_PARAPHRASE]


def main() -> None:
    root = find_project_root()
    paths = load_config("paths", root)
    templates = load_prompt_templates(root)
    spec07 = importlib.util.spec_from_file_location("gen07", root / "scripts/07_generate_prompts.py")
    gen07 = importlib.util.module_from_spec(spec07)
    spec07.loader.exec_module(gen07)

    processed = root / paths["processed_data_dir"]
    candidates = read_canonical_parquet(processed / "candidates.parquet")
    jobs = read_canonical_parquet(processed / "jobs.parquet")
    sample = pd.read_parquet(processed / "sample_final.parquet").set_index("query_id")
    pools = pd.read_parquet(root / paths["candidate_pools_dir"] / "candidate_pools.parquet").set_index("query_id")
    subset = json.load(open(root / "artifacts/prompts/revision_psc_subset_query_ids.json"))["query_ids"]
    with (root / "artifacts/models/logistic_retriever.pkl").open("rb") as fh:
        retriever = pickle.load(fh)
    eligibility = JobEligibilityIndex(jobs)

    out = root / paths["prompts_dir"] / "poolsize"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.json"):
        f.unlink()

    n = 0
    for qid in subset:
        row = pools.loc[qid]
        top20 = json.loads(row["pool_job_ids"])
        query_time = pd.Timestamp(row["query_time"]) if not isinstance(row["query_time"], pd.Timestamp) else row["query_time"]
        eligible = eligibility.eligible_job_ids(query_time).tolist()
        top40 = retriever.top_k(row["candidate_id"], query_time, eligible, candidates, jobs, k=40)
        if list(top40[:20]) != list(top20):
            raise SystemExit(f"{qid}: retriever top-40 prefix differs from the frozen top-20 pool")
        for k, ids in ((10, top20[:10]), (40, list(top40))):
            kq = f"{qid}@k{k}"
            request = gen07.build_canonical_request(kq, sample.loc[qid, "candidate_id"], ids, candidates, jobs)
            base = PresentationSpec(condition="source", variant="source", job_order=tuple(ids))
            specs = [("source", None, "source")] + [(MR_JOB_ORDER, s, f"seed{s}") for s in (101, 202, 303)] + \
                    [(mr, derive_seed(SEED, qid, mr), "v1") for mr in MRS]
            for mr, s, v in specs:
                spec = base if mr == "source" else apply_relation(mr, request, base, s, v)
                if mr != "source":
                    res = audit_invariance(request, base, spec)
                    if res.status != "PASSED":
                        raise SystemExit(f"audit {res.status} {kq} {mr}")
                if k == 40:
                    spec = spec  # tags J01..J40 rendered positionally by the builder
                req_id = f"{kq}__{mr}__{v}"
                rr, tag_map = build_ranking_request(req_id, request, spec, templates)
                with (out / f"{req_id}.json").open("w", encoding="utf-8") as fh:
                    json.dump({"request_id": req_id, "query_id": kq, "mr_name": mr, "variant": v,
                               "ranking_request": rr.model_dump(), "tag_to_job_id": tag_map,
                               "extra": {"base_query_id": qid, "pool_size": k}}, fh, indent=2, ensure_ascii=False)
                n += 1
    with (root / paths["manifests_dir"] / "sample_poolsize_query_ids.json").open("w") as fh:
        json.dump({"query_ids": [f"{q}@k{k}" for q in subset for k in KS]}, fh, indent=2)
    logger.info("Wrote %d pool-size prompts for %d queries x K=%s", n, len(subset), KS)


if __name__ == "__main__":
    main()
