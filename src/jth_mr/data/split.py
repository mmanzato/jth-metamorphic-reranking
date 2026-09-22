"""Temporal splitting (Phase 6).

Two splits are produced:

1. `official_binary_split()` — a sanity-check reproduction of the official
   `code/utils/binary_splitter.py` logic (80/20 by row count after sorting on
   `min_date`), used only to confirm our understanding of the dataset's temporal
   ordering matches the published tool, never used as the experimental split itself.

2. `experimental_temporal_split()` — the actual 70/10/20 train/validation/test split
   used by this project, at the same row granularity (one `history.csv` row =
   one candidate-job process; D4), ordered by `process_start_time`.

Both operate on row-count cutoffs (matching the official tool's `int(len(df) * frac)`
behavior), not calendar-date cutoffs — this is a deliberate parity choice with the
official splitter for the sanity check, and is kept consistent for the experimental
split too so both are described by the same splitting semantics.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class SplitResult:
    train: pd.DataFrame
    validation: pd.DataFrame | None
    test: pd.DataFrame
    cutoffs: dict[str, str]


def official_binary_split(history_with_start_time: pd.DataFrame, train_fraction: float = 0.80) -> SplitResult:
    """Reproduce `binary_splitter.py`: sort by `process_start_time` ascending, first
    `train_fraction` of ROWS -> train, remainder -> test. No validation split.
    """
    df = history_with_start_time.dropna(subset=["process_start_time"]).sort_values(
        "process_start_time", kind="mergesort"
    ).reset_index(drop=True)
    cutoff = int(len(df) * train_fraction)
    train_df = df.iloc[:cutoff].copy()
    test_df = df.iloc[cutoff:].copy()
    cutoffs = {
        "train_end": str(train_df["process_start_time"].max()) if len(train_df) else None,
        "test_start": str(test_df["process_start_time"].min()) if len(test_df) else None,
    }
    return SplitResult(train=train_df, validation=None, test=test_df, cutoffs=cutoffs)


def experimental_temporal_split(
    history_with_start_time: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.10,
    test_fraction: float = 0.20,
) -> SplitResult:
    """The project's actual 70/10/20 split, ordered by `process_start_time`, at the
    candidate-job PROCESS granularity (one row of history.csv per process; D4).
    """
    total = train_fraction + validation_fraction + test_fraction
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1.0, got {total}")

    df = history_with_start_time.dropna(subset=["process_start_time"]).sort_values(
        "process_start_time", kind="mergesort"
    ).reset_index(drop=True)

    n = len(df)
    train_end = int(n * train_fraction)
    val_end = train_end + int(n * validation_fraction)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    cutoffs = {
        "train_start": str(train_df["process_start_time"].min()) if len(train_df) else None,
        "train_end": str(train_df["process_start_time"].max()) if len(train_df) else None,
        "validation_start": str(val_df["process_start_time"].min()) if len(val_df) else None,
        "validation_end": str(val_df["process_start_time"].max()) if len(val_df) else None,
        "test_start": str(test_df["process_start_time"].min()) if len(test_df) else None,
        "test_end": str(test_df["process_start_time"].max()) if len(test_df) else None,
    }
    return SplitResult(train=train_df, validation=val_df, test=test_df, cutoffs=cutoffs)


def split_summary(result: SplitResult) -> dict[str, dict]:
    """Manifest-ready summary: row counts, unique candidates/jobs, date ranges per
    split. Candidates/jobs may legitimately appear in more than one split (only the
    *process* is split); this is documented, not treated as an error (see Phase 6).
    """

    def _describe(df: pd.DataFrame | None) -> dict | None:
        if df is None:
            return None
        return {
            "n_processes": int(len(df)),
            "n_unique_candidates": int(df["candidate_id"].nunique()),
            "n_unique_jobs": int(df["job_id"].nunique()),
            "date_min": str(df["process_start_time"].min()) if len(df) else None,
            "date_max": str(df["process_start_time"].max()) if len(df) else None,
        }

    return {
        "train": _describe(result.train),
        "validation": _describe(result.validation),
        "test": _describe(result.test),
        "cutoffs": result.cutoffs,
    }


def assert_no_future_leakage(result: SplitResult) -> None:
    """Hard invariant check: no split's max(process_start_time) may exceed the next
    split's max, and the temporal order train < validation < test must hold at the
    process level (not just by construction) — guards against a future refactor
    silently breaking the sort/order assumption.
    """
    parts = [p for p in [result.train, result.validation, result.test] if p is not None and len(p)]
    for earlier, later in zip(parts, parts[1:]):
        if earlier["process_start_time"].max() > later["process_start_time"].min():
            raise AssertionError(
                "Temporal leakage detected: a later split contains a process that starts "
                "before the end of an earlier split."
            )
