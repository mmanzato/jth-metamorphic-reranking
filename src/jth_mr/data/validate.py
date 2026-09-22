"""Dataset validation (Phase 4). Every check here is empirical — it measures the
actual downloaded CSVs and writes the results to artifacts/tables/, rather than
asserting the documented values from the README/dataset_card, which were found to
diverge from reality in places (DATASET_NOTES.md §5).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from jth_mr.data.schemas import (
    ALL_HISTORY_DATE_COLUMNS,
    CANDIDATE_ID_COL,
    JOB_ID_COL,
    LAST_STAGE_REACHED_COL,
    RARE_VALUE_SENTINELS,
    STAGE_DEPTH_MAP,
)


def validate_uniqueness(df: pd.DataFrame, id_col: str, name: str) -> dict[str, Any]:
    n_rows = len(df)
    n_unique = df[id_col].nunique()
    return {
        "dataset": name,
        "n_rows": n_rows,
        "n_unique_ids": int(n_unique),
        "id_column_is_unique_key": bool(n_rows == n_unique),
    }


def validate_foreign_keys(history: pd.DataFrame, candidates: pd.DataFrame, jobs: pd.DataFrame) -> dict[str, Any]:
    cand_ok = history[CANDIDATE_ID_COL].isin(candidates[CANDIDATE_ID_COL])
    job_ok = history[JOB_ID_COL].isin(jobs[JOB_ID_COL])
    return {
        "history_candidate_id_fk_rate": float(cand_ok.mean()),
        "history_job_id_fk_rate": float(job_ok.mean()),
        "n_orphan_candidate_refs": int((~cand_ok).sum()),
        "n_orphan_job_refs": int((~job_ok).sum()),
    }


def validate_duplicate_processes(history: pd.DataFrame) -> dict[str, Any]:
    dup_mask = history.duplicated(subset=[CANDIDATE_ID_COL, JOB_ID_COL], keep=False)
    n_unique_pairs = history.drop_duplicates(subset=[CANDIDATE_ID_COL, JOB_ID_COL]).shape[0]
    return {
        "n_history_rows": int(len(history)),
        "n_unique_candidate_job_pairs": int(n_unique_pairs),
        "n_duplicated_pair_rows": int(dup_mask.sum()),
    }


def validate_date_parsing(history_raw: pd.DataFrame) -> dict[str, Any]:
    """`history_raw` must have the date columns already parsed via pd.to_datetime with
    errors='coerce'; this reports how many values failed to parse (became NaT) versus
    how many were originally non-empty strings.
    """
    report = {}
    for col in ALL_HISTORY_DATE_COLUMNS:
        report[col] = {
            "n_missing_or_unparseable": int(history_raw[col].isna().sum()),
            "missing_rate": float(history_raw[col].isna().mean()),
        }
    return report


def validate_chronological_consistency(history_with_dates: pd.DataFrame) -> dict[str, Any]:
    """Row-wise: among the non-null funnel dates, verify they are non-decreasing in
    the verified funnel order (DATASET_NOTES.md §7). Returns violation count.
    """
    cols = ALL_HISTORY_DATE_COLUMNS
    violations = 0
    for _, row in history_with_dates[cols].iterrows():
        prev = None
        for c in cols:
            cur = row[c]
            if pd.isna(cur):
                continue
            if prev is not None and cur < prev:
                violations += 1
                break
            prev = cur
    return {"n_rows_checked": int(len(history_with_dates)), "n_monotonicity_violations": int(violations)}


def missingness_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        s = df[col]
        if s.dtype == object:
            empty = s.isna() | (s.astype(str).str.strip() == "")
        else:
            empty = s.isna()
        rows.append({"column": col, "missing_rate": float(empty.mean()), "n_missing": int(empty.sum()), "n_total": int(len(s))})
    return pd.DataFrame(rows)


def stage_distribution_table(history: pd.DataFrame) -> pd.DataFrame:
    counts = history[LAST_STAGE_REACHED_COL].value_counts(dropna=False)
    df = counts.rename_axis("last_stage_reached").reset_index(name="count")
    df["stage_depth"] = df["last_stage_reached"].map(STAGE_DEPTH_MAP)
    df["fraction"] = df["count"] / df["count"].sum()
    return df.sort_values("stage_depth", na_position="last")


def rare_value_sentinel_stats(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Prevalence of `col`'s rare-value sentinel (D2). `col` must be a key of
    RARE_VALUE_SENTINELS (skills, expertise_area, or job_category).
    """
    sentinel = RARE_VALUE_SENTINELS[col]
    s = df[col].fillna("")
    has_rare = s.str.contains(sentinel, regex=False)
    return {
        "column": col,
        "sentinel": sentinel,
        "n_rows_with_sentinel": int(has_rare.sum()),
        "rate_with_sentinel": float(has_rare.mean()),
    }


def malformed_semicolon_stats(df: pd.DataFrame, col: str) -> dict[str, Any]:
    s = df[col].dropna()
    if s.empty:
        return {"column": col, "n_checked": 0}
    return {
        "column": col,
        "n_checked": int(len(s)),
        "n_double_semicolon": int(s.str.contains(";;").sum()),
        "n_leading_semicolon": int(s.str.startswith(";").sum()),
        "n_trailing_semicolon": int(s.str.endswith(";").sum()),
        "n_whitespace_padded_tokens": int(s.apply(lambda x: any(t != t.strip() for t in x.split(";"))).sum()),
    }


def build_data_summary(candidates: pd.DataFrame, jobs: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    rows = [
        validate_uniqueness(candidates, CANDIDATE_ID_COL, "candidates"),
        validate_uniqueness(jobs, JOB_ID_COL, "jobs"),
        {"dataset": "history", "n_rows": len(history), "n_unique_ids": history["application_id"].nunique(),
         "id_column_is_unique_key": history["application_id"].nunique() == len(history)},
    ]
    return pd.DataFrame(rows)


def write_table(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
