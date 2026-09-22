"""Primary first-stage retriever: Logistic Regression on human-entered professional
match features only (D7), with temporally-safe negative sampling (D5).

This deliberately diverges from the official JTH baseline's negative sampling, which is
uniform over the entire job universe with no temporal filter (DATASET_NOTES.md §10) —
see docs/METHODOLOGICAL_DECISIONS.md D5 for the rationale.

Performance note: feature extraction avoids per-row `DataFrame.loc[label]` lookups
(which have high constant overhead and do not scale to millions of pair evaluations);
candidate/job rows are converted to plain dicts once via `to_dict('index')` and accessed
by O(1) dict lookup in every hot loop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from jth_mr.features.human_features import contract_match, coverage_ratio
from jth_mr.retrieval.base import Retriever
from jth_mr.retrieval.eligibility import JobEligibilityIndex
from jth_mr.utils.logging import get_logger
from jth_mr.utils.seeds import make_rng

logger = get_logger("jth_mr.retrieval.logistic")

FEATURE_NAMES = [
    "skill_coverage",
    "expertise_area_coverage",
    "job_category_coverage",
    "contract_match",
    "job_recency_days",
]


def _pair_features(cand_rec: dict, job_rec: dict, query_time: pd.Timestamp, include_recency: bool) -> list[float]:
    skill_cov = coverage_ratio(cand_rec["skills_set"], job_rec["skills_set"])
    expertise_cov = coverage_ratio(cand_rec["expertise_area_set"], job_rec["expertise_area_set"])
    category_cov = coverage_ratio(cand_rec["job_category_set"], job_rec["job_category_set"])
    c_match = float(contract_match(cand_rec["contract_type_set"], job_rec["contract_type_set"]))
    job_create_date = job_rec["create_date"]
    if include_recency and pd.notna(job_create_date):
        recency_days = float((query_time - job_create_date).days)
    else:
        recency_days = 0.0
    return [skill_cov, expertise_cov, category_cov, c_match, recency_days]


_NEEDED_CAND_COLS = ["skills_set", "expertise_area_set", "job_category_set", "contract_type_set"]
_NEEDED_JOB_COLS = ["skills_set", "expertise_area_set", "job_category_set", "contract_type_set", "create_date"]


def _to_record_dict(df: pd.DataFrame, id_col: str, needed_cols: list[str]) -> dict[str, dict]:
    """Convert only the columns actually needed by `_pair_features` to a dict-of-dicts.

    Critical performance note: `DataFrame.to_dict('index')` cost scales with
    n_rows * n_columns. The canonical candidates/jobs Parquet files carry ~35-50
    columns (raw + normalized representations); subsetting to the 4-5 columns
    `_pair_features` actually reads before calling `to_dict` is what makes this
    tractable at thousands-of-queries scale (a full-column version was ~50x slower).
    """
    idx = df.set_index(id_col) if df.index.name != id_col else df
    return idx[needed_cols].to_dict("index")


def sample_negative_ids(
    eligible_ids: np.ndarray,
    exclude_ids: set[str],
    n: int,
    rng: np.random.Generator,
) -> list[str]:
    """Sample up to `n` job IDs from `eligible_ids` excluding `exclude_ids`, via
    vectorized rejection sampling (fast even when `exclude_ids` is non-trivial).
    """
    if len(eligible_ids) == 0:
        return []
    pool = eligible_ids if not exclude_ids else np.array([j for j in eligible_ids if j not in exclude_ids])
    if len(pool) == 0:
        return []
    n = min(n, len(pool))
    idx = rng.choice(len(pool), size=n, replace=False)
    return pool[idx].tolist()


class LogisticRetriever(Retriever):
    name = "logistic_regression"

    def __init__(self, negative_ratio: int = 5, include_recency: bool = True, seed: int = 42):
        self.negative_ratio = negative_ratio
        self.include_recency = include_recency
        self.seed = seed
        self.pipeline: Pipeline | None = None
        # Cached (id -> feature-relevant fields) dicts, built once and reused across
        # every fit()/score() call -- see _to_record_dict's performance note.
        self._cand_dict: dict[str, dict] | None = None
        self._job_dict: dict[str, dict] | None = None

    def fit(self, train_df: pd.DataFrame, candidates: pd.DataFrame, jobs: pd.DataFrame) -> None:
        cand_dict = _to_record_dict(candidates, "candidate_id", _NEEDED_CAND_COLS)
        job_dict = _to_record_dict(jobs, "job_id", _NEEDED_JOB_COLS)
        self._cand_dict = cand_dict
        self._job_dict = job_dict
        eligibility = JobEligibilityIndex(jobs)

        rng = make_rng(self.seed, "retriever_negatives")

        train_sorted = train_df.sort_values("process_start_time", kind="mergesort")
        observed_so_far: dict[str, set[str]] = {}

        X: list[list[float]] = []
        y: list[int] = []
        skipped = 0
        for row in train_sorted.itertuples(index=False):
            cid, jid, t = row.candidate_id, row.job_id, row.process_start_time
            if cid not in cand_dict or jid not in job_dict or pd.isna(t):
                skipped += 1
                continue
            cand_rec = cand_dict[cid]
            job_rec = job_dict[jid]

            X.append(_pair_features(cand_rec, job_rec, t, self.include_recency))
            y.append(1)

            prior_obs = observed_so_far.get(cid, set())
            exclude = prior_obs | {jid}
            eligible_ids = eligibility.eligible_job_ids(t)
            negs = sample_negative_ids(eligible_ids, exclude, self.negative_ratio, rng)
            for nj in negs:
                X.append(_pair_features(cand_rec, job_dict[nj], t, self.include_recency))
                y.append(0)

            observed_so_far.setdefault(cid, set()).add(jid)

        if skipped:
            logger.warning("Skipped %d training rows with unresolvable candidate/job/date.", skipped)

        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        logger.info("Training LogisticRetriever on %d rows (%d positive, %d negative)...",
                    len(y_arr), int(y_arr.sum()), int((1 - y_arr).sum()))

        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=10000, random_state=self.seed)),
        ])
        self.pipeline.fit(X_arr, y_arr)

    def score(
        self,
        candidate_id: str,
        query_time: pd.Timestamp,
        eligible_job_ids: list[str],
        candidates: pd.DataFrame,
        jobs: pd.DataFrame,
    ) -> pd.Series:
        if self.pipeline is None:
            raise RuntimeError("LogisticRetriever must be fit() before scoring.")
        # Reuse the dicts cached at fit() time rather than rebuilding them from the
        # passed-in DataFrames on every call (see _to_record_dict's performance note).
        # Falls back to building them from the passed frames only if never cached.
        cand_dict = self._cand_dict if self._cand_dict is not None else _to_record_dict(
            candidates, "candidate_id", _NEEDED_CAND_COLS)
        job_dict = self._job_dict if self._job_dict is not None else _to_record_dict(
            jobs, "job_id", _NEEDED_JOB_COLS)

        if candidate_id not in cand_dict:
            return pd.Series(0.0, index=eligible_job_ids)
        cand_rec = cand_dict[candidate_id]

        feats = []
        valid_ids = []
        for jid in eligible_job_ids:
            if jid not in job_dict:
                continue
            feats.append(_pair_features(cand_rec, job_dict[jid], query_time, self.include_recency))
            valid_ids.append(jid)

        if not feats:
            return pd.Series(dtype=float)

        proba = self.pipeline.predict_proba(np.asarray(feats, dtype=float))[:, 1]
        return pd.Series(proba, index=valid_ids)
