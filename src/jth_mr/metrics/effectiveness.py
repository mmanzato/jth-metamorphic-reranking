"""Offline ranking-effectiveness metrics (Phase 19). All operate on a single ranked
list of job_ids and a single held-out target job_id -- "offline recommendation
effectiveness" in the sense of docs/METHODOLOGICAL_DECISIONS.md D15, never a claim
about real-world employment outcomes.
"""

from __future__ import annotations

import math


def hit_rate_at_k(ranking: list[str], target_job_id: str, k: int) -> float:
    return 1.0 if target_job_id in ranking[:k] else 0.0


def reciprocal_rank(ranking: list[str], target_job_id: str) -> float:
    if target_job_id in ranking:
        return 1.0 / (ranking.index(target_job_id) + 1)
    return 0.0


def ndcg_at_k(ranking: list[str], target_job_id: str, k: int) -> float:
    """Binary-relevance NDCG@K with a single relevant item: IDCG = 1 (best case is
    rank 1), so NDCG@K = 1/log2(rank+1) if the target is within the top K, else 0.
    """
    if target_job_id in ranking[:k]:
        rank = ranking.index(target_job_id) + 1
        return 1.0 / math.log2(rank + 1)
    return 0.0


def recall_at_k(hit: bool) -> float:
    """Recall with exactly one relevant item per query is equivalent to HitRate@K."""
    return 1.0 if hit else 0.0


def effectiveness_summary(ranking: list[str], target_job_id: str, ks: list[int] = (1, 5, 10)) -> dict[str, float]:
    summary = {f"hit_rate_at_{k}": hit_rate_at_k(ranking, target_job_id, k) for k in ks}
    summary["mrr"] = reciprocal_rank(ranking, target_job_id)
    summary["ndcg_at_10"] = ndcg_at_k(ranking, target_job_id, 10)
    return summary
