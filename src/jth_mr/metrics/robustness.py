"""Metamorphic robustness metrics (Phase 20). All functions compare a source ranking
`R` against a transformed ranking `R'` over the SAME finite set of job_ids (both always
contain exactly the candidate pool's job_ids, per the audit engine's guarantees in
metamorphic/audit.py).
"""

from __future__ import annotations

from scipy.stats import kendalltau


def rank_biased_overlap(ranking_a: list[str], ranking_b: list[str], p: float = 0.9) -> float:
    """Rank-Biased Overlap (Webber, Moffat & Zobel, 2010, ACM TOIS, Eq. 32) for two
    complete rankings of equal depth `l` over the IDENTICAL item set (D12).

    The plain base formula `(1-p) * sum_{d=1}^{l} p^(d-1) * X_d/d` alone only reaches
    `1 - p^l` (not 1.0) for two identical lists, because it does not know the lists are
    complete -- it is designed for indefinite/truncated rankings. Since this project's
    two rankings always cover the exact same finite item set at the same depth `l`
    (both are permutations of the same candidate pool), Webber et al.'s extrapolated
    correction term for this equal-depth case reduces to a single extra `p^l` term
    (because `X_l / l == 1` whenever both lists contain the same `l` items), which is
    what is added below. This was caught via a repeat-control sanity check where two
    byte-identical rankings produced RBO < 1 before this fix -- see
    tests/test_metrics_robustness.py::test_rbo_identical_rankings_equals_one.
    """
    if set(ranking_a) != set(ranking_b):
        raise ValueError("rank_biased_overlap requires both rankings to cover the same item set.")
    length = len(ranking_a)
    if length == 0:
        return 1.0

    seen_a: set[str] = set()
    seen_b: set[str] = set()
    agreement_sum = 0.0
    for d in range(1, length + 1):
        seen_a.add(ranking_a[d - 1])
        seen_b.add(ranking_b[d - 1])
        overlap = len(seen_a & seen_b)
        agreement_sum += (p ** (d - 1)) * (overlap / d)
    base = (1 - p) * agreement_sum
    return base + (p ** length)  # extrapolation term; X_l/l == 1 by construction here


def kendall_tau(ranking_a: list[str], ranking_b: list[str]) -> float:
    """Kendall's tau-b rank correlation between two complete rankings of the same
    items, computed via the shared item's rank positions.
    """
    if set(ranking_a) != set(ranking_b):
        raise ValueError("kendall_tau requires both rankings to cover the same item set.")
    rank_a = {job_id: i for i, job_id in enumerate(ranking_a)}
    rank_b = {job_id: i for i, job_id in enumerate(ranking_b)}
    x = [rank_a[job_id] for job_id in ranking_a]
    y = [rank_b[job_id] for job_id in ranking_a]
    tau, _ = kendalltau(x, y)
    return float(tau) if tau == tau else 0.0  # NaN-safe (constant input -> tau undefined)


def jaccard_at_k(ranking_a: list[str], ranking_b: list[str], k: int) -> float:
    set_a = set(ranking_a[:k])
    set_b = set(ranking_b[:k])
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)


def mean_absolute_rank_displacement(ranking_a: list[str], ranking_b: list[str]) -> float:
    """MARD = mean over jobs of |rank_R(job) - rank_R'(job)|, rank 1 = best (Phase 20)."""
    if set(ranking_a) != set(ranking_b):
        raise ValueError("mean_absolute_rank_displacement requires both rankings to cover the same item set.")
    rank_a = {job_id: i + 1 for i, job_id in enumerate(ranking_a)}
    rank_b = {job_id: i + 1 for i, job_id in enumerate(ranking_b)}
    displacements = [abs(rank_a[job_id] - rank_b[job_id]) for job_id in ranking_a]
    return sum(displacements) / len(displacements) if displacements else 0.0


def target_dropout(ranking_source: list[str], ranking_transformed: list[str], target_job_id: str, k: int) -> bool:
    """Target Dropout@K: target was in the source ranking's Top-K but is NOT in the
    transformed ranking's Top-K (Phase 20). Interpreted as offline opportunity-ranking
    instability, never as demonstrated real-world exposure loss (D15).
    """
    return target_job_id in ranking_source[:k] and target_job_id not in ranking_transformed[:k]


def robustness_summary(ranking_source: list[str], ranking_transformed: list[str], target_job_id: str | None,
                        rbo_p: float = 0.9, jaccard_ks: list[int] = (5, 10),
                        dropout_ks: list[int] = (5, 10)) -> dict[str, float | bool]:
    summary: dict[str, float | bool] = {
        "rbo": rank_biased_overlap(ranking_source, ranking_transformed, p=rbo_p),
        "kendall_tau": kendall_tau(ranking_source, ranking_transformed),
        "mard": mean_absolute_rank_displacement(ranking_source, ranking_transformed),
    }
    for k in jaccard_ks:
        summary[f"jaccard_at_{k}"] = jaccard_at_k(ranking_source, ranking_transformed, k)
    if target_job_id is not None:
        for k in dropout_ks:
            summary[f"target_dropout_at_{k}"] = target_dropout(ranking_source, ranking_transformed, target_job_id, k)
    return summary
