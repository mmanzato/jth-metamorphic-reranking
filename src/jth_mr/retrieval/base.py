"""Abstract first-stage retriever interface (Phase 8).

Every retriever implementation (logistic regression primary, Jaccard+recency
secondary) satisfies this interface so `scripts/05_build_candidate_pools.py` and any
downstream code never need to know which retriever produced a pool.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Retriever(ABC):
    """A trained first-stage retriever that scores (candidate, job) pairs at a given
    query time, used to build Top-K candidate pools before any LLM sees the jobs.
    """

    name: str

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, candidates: pd.DataFrame, jobs: pd.DataFrame) -> None:
        """Fit the retriever using only rows/timestamps available in `train_df`."""

    @abstractmethod
    def score(
        self,
        candidate_id: str,
        query_time: pd.Timestamp,
        eligible_job_ids: list[str],
        candidates: pd.DataFrame,
        jobs: pd.DataFrame,
    ) -> pd.Series:
        """Return a pandas Series indexed by job_id -> relevance score for exactly the
        given `eligible_job_ids` (already temporally filtered by the caller).
        """

    def top_k(
        self,
        candidate_id: str,
        query_time: pd.Timestamp,
        eligible_job_ids: list[str],
        candidates: pd.DataFrame,
        jobs: pd.DataFrame,
        k: int,
    ) -> list[str]:
        scores = self.score(candidate_id, query_time, eligible_job_ids, candidates, jobs)
        return scores.sort_values(ascending=False).head(k).index.tolist()
