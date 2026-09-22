"""Fast temporal-eligibility lookups for jobs (Phase 8-9).

`job.create_date <= t` is checked for every training row's negative sampling, every
retriever evaluation query, and every candidate-pool query. Naively boolean-filtering
the full jobs table per query does not scale to thousands of queries, so eligibility is
precomputed once as jobs sorted by `create_date`, queried via binary search.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class JobEligibilityIndex:
    def __init__(self, jobs: pd.DataFrame, job_id_col: str = "job_id", date_col: str = "create_date"):
        valid = jobs.dropna(subset=[date_col])
        order = np.argsort(valid[date_col].values, kind="mergesort")
        self.sorted_job_ids = valid[job_id_col].values[order]
        self.sorted_create_dates = valid[date_col].values[order]

    def eligible_job_ids(self, query_time) -> np.ndarray:
        """Job IDs with create_date <= query_time, as a NumPy array (no order
        guarantee beyond ascending create_date).
        """
        t = np.datetime64(pd.Timestamp(query_time))
        idx = int(np.searchsorted(self.sorted_create_dates, t, side="right"))
        return self.sorted_job_ids[:idx]
