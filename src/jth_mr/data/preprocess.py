"""Canonical preprocessing: raw CSV -> Parquet with both raw and normalized
representations, plus derived `process_start_time` and `stage_depth` for history rows
(Phase 5).

Normalization is limited to whitespace trimming, case folding, and empty-token removal
(already applied by `parse_list_field`/`parse_field_set`) — no semantic rewriting,
embeddings, or synonym expansion, and no LLM is used at this stage, per the task brief.
Raw string columns are preserved unchanged for prompt display.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from jth_mr.data.schemas import (
    ALL_HISTORY_DATE_COLUMNS,
    CORE_LIST_FIELDS,
    LAST_STAGE_REACHED_COL,
    RARE_VALUE_SENTINELS,
    STAGE_DEPTH_MAP,
)
from jth_mr.features.human_features import has_suppressed_rare_value, parse_field_set
from jth_mr.utils.logging import get_logger

logger = get_logger("jth_mr.data.preprocess")


def load_candidates_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df["create_date"] = pd.to_datetime(df["create_date"], errors="coerce")
    return df


def load_jobs_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df["create_date"] = pd.to_datetime(df["create_date"], errors="coerce")
    return df


def load_history_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    for col in ALL_HISTORY_DATE_COLUMNS:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def add_process_start_time(history_df: pd.DataFrame) -> pd.DataFrame:
    """process_start_time = min over all funnel date columns (D3), replicating
    `binary_splitter.py`'s `min_date` semantics exactly (verified in DATASET_NOTES.md).
    """
    df = history_df.copy()
    df["process_start_time"] = df[ALL_HISTORY_DATE_COLUMNS].min(axis=1)
    return df


def add_stage_depth(history_df: pd.DataFrame) -> pd.DataFrame:
    """stage_depth = verified funnel-order index of last_stage_reached (D3). Rows with
    an unrecognized label (should not occur given DATASET_NOTES.md §7, but checked
    defensively) get stage_depth = NaN rather than a silently wrong guess.
    """
    df = history_df.copy()
    df["stage_depth"] = df[LAST_STAGE_REACHED_COL].map(STAGE_DEPTH_MAP)
    unmapped = df["stage_depth"].isna().sum()
    if unmapped:
        bad_labels = sorted(df.loc[df["stage_depth"].isna(), LAST_STAGE_REACHED_COL].dropna().unique())
        logger.warning(
            "%d history rows have a last_stage_reached label not in the verified "
            "funnel order and will have stage_depth=NaN: %s", unmapped, bad_labels,
        )
    return df


def add_core_field_sets(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """For each core list field, add a `<field>_set` column (rare-value-sentinel-
    stripped, normalized frozenset) alongside the untouched raw string column, plus a
    `has_suppressed_rare_<field>` boolean for every field that has a rare-value
    sentinel (skills, expertise_area, job_category; not contract_type -- D2).
    """
    out = df.copy()
    for field in CORE_LIST_FIELDS:
        if field not in out.columns:
            continue
        out[f"{field}_set"] = out[field].apply(lambda v, f=field: parse_field_set(v, f))
        if field in RARE_VALUE_SENTINELS:
            out[f"has_suppressed_rare_{field}"] = out[field].apply(lambda v, f=field: has_suppressed_rare_value(v, f))
    return out


def build_canonical_candidates(raw_path: Path) -> pd.DataFrame:
    df = load_candidates_raw(raw_path)
    return add_core_field_sets(df, id_col="candidate_id")


def build_canonical_jobs(raw_path: Path) -> pd.DataFrame:
    df = load_jobs_raw(raw_path)
    return add_core_field_sets(df, id_col="job_id")


def build_canonical_history(raw_path: Path) -> pd.DataFrame:
    df = load_history_raw(raw_path)
    df = add_process_start_time(df)
    df = add_stage_depth(df)
    return df


def read_canonical_parquet(path: Path) -> pd.DataFrame:
    """Read a canonical candidates/jobs Parquet file, re-wrapping any `*_set` column
    (stored as a sorted list for Arrow compatibility) back into a frozenset so matching
    code (coverage_ratio, contract_match, etc.) can use set operators directly.
    """
    df = pd.read_parquet(path)
    for col in df.columns:
        if col.endswith("_set"):
            df[col] = df[col].apply(lambda v: frozenset(v) if v is not None else frozenset())
    return df


def write_parquet(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # frozenset columns are not Arrow-native; store as sorted lists for Parquet, and
    # rely on downstream code to re-wrap as frozenset when needed for matching.
    df_out = df.copy()
    for col in df_out.columns:
        if df_out[col].apply(lambda v: isinstance(v, frozenset)).any():
            df_out[col] = df_out[col].apply(lambda v: sorted(v) if isinstance(v, frozenset) else v)
    df_out.to_parquet(out_path, index=False)
    logger.info("Wrote %s (%d rows)", out_path, len(df_out))
