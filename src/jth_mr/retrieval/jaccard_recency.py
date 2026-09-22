"""Secondary retriever (Phase 26 sensitivity analysis): unsupervised Jaccard overlap
on core professional fields + job recency. No training data required beyond the
candidate/job profiles themselves, so `fit()` is a no-op.

Used to test whether metamorphic-robustness conclusions depend on which first-stage
retriever generated the candidate pools — never used as the primary retriever.
"""

from __future__ import annotations

import pandas as pd

from jth_mr.retrieval.base import Retriever


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


class JaccardRecencyRetriever(Retriever):
    name = "jaccard_recency"

    def __init__(self, recency_weight: float = 0.1, recency_halflife_days: float = 180.0):
        self.recency_weight = recency_weight
        self.recency_halflife_days = recency_halflife_days

    def fit(self, train_df: pd.DataFrame, candidates: pd.DataFrame, jobs: pd.DataFrame) -> None:
        # Unsupervised: nothing to fit. Present for interface parity with LogisticRetriever.
        return None

    def score(
        self,
        candidate_id: str,
        query_time: pd.Timestamp,
        eligible_job_ids: list[str],
        candidates: pd.DataFrame,
        jobs: pd.DataFrame,
    ) -> pd.Series:
        cand_idx = candidates.set_index("candidate_id") if candidates.index.name != "candidate_id" else candidates
        job_idx = jobs.set_index("job_id") if jobs.index.name != "job_id" else jobs

        if candidate_id not in cand_idx.index:
            return pd.Series(0.0, index=eligible_job_ids)
        cand_row = cand_idx.loc[candidate_id]

        scores = {}
        for jid in eligible_job_ids:
            if jid not in job_idx.index:
                continue
            job_row = job_idx.loc[jid]
            overlap = (
                jaccard(cand_row["skills_set"], job_row["skills_set"])
                + jaccard(cand_row["expertise_area_set"], job_row["expertise_area_set"])
                + jaccard(cand_row["job_category_set"], job_row["job_category_set"])
            ) / 3.0
            if pd.notna(job_row["create_date"]):
                age_days = max((query_time - job_row["create_date"]).days, 0)
                recency_score = 0.5 ** (age_days / self.recency_halflife_days)
            else:
                recency_score = 0.0
            scores[jid] = (1 - self.recency_weight) * overlap + self.recency_weight * recency_score

        return pd.Series(scores)
