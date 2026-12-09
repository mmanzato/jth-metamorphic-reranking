#!/usr/bin/env python3
"""D49: build the Djinni sensitivity replication (sample, pools, prompts).

Data: Djinni Recruitment Dataset, English subsets (lang-uk/recruitment-dataset-
{candidate-profiles,job-descriptions}-english, MIT license; Drushchak & Romanyshyn,
UNLP 2024), downloaded to data/raw/djinni/. There are NO application records, so this
replication measures metamorphic sensitivity only (no effectiveness, no monotonicity).

Fields (each rendered exactly like a JTH field; one value per field):
  candidate: position, primary_keyword, experience, english_level, summary
  job:       position, primary_keyword, experience, english_level, summary
`summary` = candidate "Moreinfo" / job "Long Description", whitespace-normalized and
truncated to the last word boundary within SUMMARY_CHARS characters (+ " ...").

Sample: N_QUERIES candidates, stratified by Primary Keyword (proportional allocation,
largest remainder), seed 42, after excluding profiles with an empty Position or a
Moreinfo shorter than MIN_SUMMARY_CHARS.
Pools: TF-IDF (unigrams+bigrams, sublinear tf, English stop words, min_df=2) cosine
between the candidate's full text (Position + Primary Keyword + Moreinfo + Looking For
+ Highlights) and the job's full text (Position + Primary Keyword + Long Description);
top-20 jobs, displayed in retriever order (SOURCE), exact-duplicate postings removed.

Relations: MR_JOB_ORDER (seeds 101/202/303), MR_CANDIDATE_FIELD_ORDER,
MR_JOB_FIELD_ORDER, MR_SERIALIZATION, MR_INSTRUCTION_PARAPHRASE,
MR_MISSING_REPRESENTATION (applicable when a field is genuinely missing, e.g. a job
without an English-level requirement). MR_CANDIDATE_SKILL_ORDER is not applicable
(no skill list) and is not generated.

Usage: python scripts/28_build_djinni_replication.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from jth_mr.metamorphic.audit import audit_invariance  # noqa: E402
from jth_mr.metamorphic.base import CanonicalJobEntry, CanonicalRequest, PresentationSpec  # noqa: E402
from jth_mr.metamorphic.invariance import (  # noqa: E402
    MR_CANDIDATE_FIELD_ORDER,
    MR_INSTRUCTION_PARAPHRASE,
    MR_JOB_FIELD_ORDER,
    MR_JOB_ORDER,
    MR_MISSING_REPRESENTATION,
    MR_SERIALIZATION,
    apply_relation,
)
from jth_mr.prompts.builder import build_ranking_request  # noqa: E402
from jth_mr.prompts.templates import load_prompt_templates  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.seeds import derive_seed  # noqa: E402

logger = get_logger("scripts.28_build_djinni_replication")

SEED = 42
N_QUERIES = 500
POOL_SIZE = 20
SUMMARY_CHARS = 400
MIN_SUMMARY_CHARS = 100
FIELDS = ("position", "primary_keyword", "experience", "english_level", "summary")
JOB_ORDER_SEEDS = [101, 202, 303]
OTHER_MRS = [MR_CANDIDATE_FIELD_ORDER, MR_JOB_FIELD_ORDER, MR_SERIALIZATION, MR_INSTRUCTION_PARAPHRASE,
             MR_MISSING_REPRESENTATION]
EXP_LABEL = {"no_exp": "no experience required", "1y": "1+ years", "2y": "2+ years", "3y": "3+ years",
             "5y": "5+ years"}


def clean(text) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return re.sub(r"\s+", " ", str(text).replace("**", "")).strip()


def truncate(text: str, n: int = SUMMARY_CHARS) -> str:
    if len(text) <= n:
        return text
    cut = text[:n]
    cut = cut[: cut.rfind(" ")] if " " in cut else cut
    return cut.rstrip(" ,;:.-") + " ..."


def one(v: str) -> tuple[str, ...]:
    return (v,) if v else ()


def candidate_fields(r) -> dict[str, tuple[str, ...]]:
    years = r["Experience Years"]
    exp = "" if pd.isna(years) else f"{float(years):g} year" + ("" if float(years) == 1.0 else "s")
    return {"position": one(clean(r["Position"])), "primary_keyword": one(clean(r["Primary Keyword"])),
            "experience": one(exp), "english_level": one(clean(r["English Level"])),
            "summary": one(truncate(clean(r["Moreinfo"])))}


def job_fields(r) -> dict[str, tuple[str, ...]]:
    return {"position": one(clean(r["Position"])), "primary_keyword": one(clean(r["Primary Keyword"])),
            "experience": one(EXP_LABEL.get(clean(r["Exp Years"]), clean(r["Exp Years"]))),
            "english_level": one(clean(r["English Level"])),
            "summary": one(truncate(clean(r["Long Description"])))}


def stratified_sample(df: pd.DataFrame, n: int, col: str, seed: int) -> pd.DataFrame:
    counts = df[col].value_counts()
    quota = counts / counts.sum() * n
    alloc = np.floor(quota).astype(int)
    for k in (quota - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
        alloc[k] += 1
    parts = [df[df[col] == k].sample(int(m), random_state=derive_seed(seed, "djinni_sample", k))
             for k, m in alloc.items() if m > 0]
    return pd.concat(parts).sort_values("id").reset_index(drop=True)


def main() -> None:
    root = find_project_root()
    paths = load_config("paths", root)
    templates = load_prompt_templates(root)
    raw = root / "data/raw/djinni"
    out_prompts = root / paths["prompts_dir"] / "djinni"
    out_meta = root / "artifacts/djinni"
    out_meta.mkdir(parents=True, exist_ok=True)

    cands = pd.read_parquet(raw / "candidates_en.parquet")
    jobs = pd.read_parquet(raw / "jobs_en.parquet")
    jobs = jobs.drop_duplicates(["Position", "Company Name", "Long Description"]).reset_index(drop=True)

    eligible = cands[(cands["Position"].fillna("").str.strip() != "")
                     & (cands["Moreinfo"].fillna("").str.len() >= MIN_SUMMARY_CHARS)]
    sample = stratified_sample(eligible, N_QUERIES, "Primary Keyword", SEED)
    logger.info("Eligible candidates %d of %d; sampled %d across %d keywords.",
                len(eligible), len(cands), len(sample), sample["Primary Keyword"].nunique())

    def ctext(r):
        return " ".join(clean(r[c]) for c in ["Position", "Primary Keyword", "Moreinfo", "Looking For", "Highlights"])

    def jtext(r):
        return " ".join(clean(r[c]) for c in ["Position", "Primary Keyword", "Long Description"])

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=2,
                          max_features=500_000, dtype=np.float32)
    J = vec.fit_transform(jobs.apply(jtext, axis=1))
    Q = vec.transform(sample.apply(ctext, axis=1))
    sims = (Q @ J.T).toarray()

    pools, n_prompts, n_na = [], 0, 0
    if out_prompts.exists():
        for f in out_prompts.glob("*.json"):
            f.unlink()
    out_prompts.mkdir(parents=True, exist_ok=True)

    def save(req_id, qid, mr, variant, request, spec):
        nonlocal n_prompts
        rr, tag_map = build_ranking_request(req_id, request, spec, templates)
        with (out_prompts / f"{req_id}.json").open("w", encoding="utf-8") as fh:
            json.dump({"request_id": req_id, "query_id": qid, "mr_name": mr, "variant": variant,
                       "ranking_request": rr.model_dump(), "tag_to_job_id": tag_map, "extra": {}},
                      fh, indent=2, ensure_ascii=False)
        n_prompts += 1

    for i, r in sample.iterrows():
        qid = f"dj_{i:03d}"
        top = np.argsort(-sims[i])[:POOL_SIZE]
        pool_ids = [str(jobs.loc[k, "id"]) for k in top]
        pools.append({"query_id": qid, "candidate_id": r["id"], "primary_keyword": r["Primary Keyword"],
                      "pool_job_ids": json.dumps(pool_ids), "top1_sim": float(sims[i, top[0]]),
                      "top20_sim": float(sims[i, top[-1]])})
        request = CanonicalRequest(
            query_id=qid, candidate_id=r["id"], candidate_fields=candidate_fields(r),
            job_entries=tuple(CanonicalJobEntry(job_id=str(jobs.loc[k, "id"]), fields=job_fields(jobs.loc[k]))
                              for k in top))
        base = PresentationSpec(condition="source", variant="source", job_order=tuple(pool_ids),
                                candidate_field_order=FIELDS, job_field_order=FIELDS)
        save(f"{qid}__source__source", qid, "source", "source", request, base)

        specs = [(MR_JOB_ORDER, s, f"seed{s}") for s in JOB_ORDER_SEEDS] + \
                [(mr, derive_seed(SEED, qid, mr), "v1") for mr in OTHER_MRS]
        for mr, s, v in specs:
            if mr == MR_MISSING_REPRESENTATION:
                has_missing = any(not x for x in request.candidate_fields.values()) or \
                    any(not x for e in request.job_entries for x in e.fields.values())
                if not has_missing:
                    n_na += 1
                    continue
            t = apply_relation(mr, request, base, s, v)
            res = audit_invariance(request, base, t)
            if res.status == "NOT_APPLICABLE":
                n_na += 1
                continue
            if res.status != "PASSED":
                raise SystemExit(f"audit {res.status} for {qid} {mr}: {res.details}")
            save(f"{qid}__{mr}__{v}", qid, mr, v, request, t)

    pd.DataFrame(pools).to_csv(out_meta / "djinni_pools.csv", index=False)
    sample[["id", "Primary Keyword", "Experience Years", "English Level"]].assign(
        query_id=[f"dj_{i:03d}" for i in range(len(sample))]).to_csv(out_meta / "djinni_sample.csv", index=False)
    with (root / paths["manifests_dir"] / "sample_djinni_query_ids.json").open("w") as fh:
        json.dump({"query_ids": [f"dj_{i:03d}" for i in range(len(sample))]}, fh, indent=2)
    logger.info("Wrote %d prompts (%d not applicable/skipped) to %s", n_prompts, n_na, out_prompts)


if __name__ == "__main__":
    main()
