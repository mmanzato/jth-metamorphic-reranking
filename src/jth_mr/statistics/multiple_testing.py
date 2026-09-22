"""Benjamini-Hochberg FDR correction (Phase 22, D13) for families of comparisons (e.g.,
"every MR tested against the repeat-control baseline").
"""

from __future__ import annotations

from statsmodels.stats.multitest import multipletests


def benjamini_hochberg(p_values: list[float], alpha: float = 0.05) -> dict[str, list]:
    if not p_values:
        return {"rejected": [], "adjusted_p_values": [], "alpha": alpha}
    rejected, adjusted, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
    return {
        "rejected": [bool(r) for r in rejected],
        "adjusted_p_values": [float(p) for p in adjusted],
        "alpha": alpha,
    }
