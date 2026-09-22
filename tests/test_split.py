"""Tests for src/jth_mr/data/split.py (Phase 30: no future-job/candidate leakage)."""

from __future__ import annotations

import pandas as pd
import pytest

from jth_mr.data.split import (
    assert_no_future_leakage,
    experimental_temporal_split,
    official_binary_split,
    split_summary,
)


def _make_history(n=100, seed=0):
    rng = pd.Series(range(n))
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "candidate_id": [f"c{i % 10}" for i in range(n)],
        "job_id": [f"j{i % 5}" for i in range(n)],
        "process_start_time": dates,
    })


def test_experimental_split_fractions_sum_validation():
    df = _make_history()
    with pytest.raises(ValueError):
        experimental_temporal_split(df, train_fraction=0.5, validation_fraction=0.5, test_fraction=0.5)


def test_experimental_split_no_future_leakage():
    df = _make_history(200)
    result = experimental_temporal_split(df, 0.7, 0.1, 0.2)
    assert_no_future_leakage(result)  # must not raise


def test_experimental_split_row_counts_approximately_match_fractions():
    df = _make_history(1000)
    result = experimental_temporal_split(df, 0.7, 0.1, 0.2)
    assert abs(len(result.train) - 700) <= 1
    assert abs(len(result.validation) - 100) <= 1
    assert abs(len(result.test) - 200) <= 1


def test_experimental_split_is_temporally_ordered():
    df = _make_history(300)
    result = experimental_temporal_split(df, 0.7, 0.1, 0.2)
    assert result.train["process_start_time"].max() <= result.validation["process_start_time"].min()
    assert result.validation["process_start_time"].max() <= result.test["process_start_time"].min()


def test_official_binary_split_matches_expected_fraction():
    df = _make_history(1000)
    result = official_binary_split(df, train_fraction=0.80)
    assert abs(len(result.train) - 800) <= 1
    assert result.validation is None


def test_split_summary_reports_unique_candidates_and_jobs():
    df = _make_history(100)
    result = experimental_temporal_split(df, 0.7, 0.1, 0.2)
    summary = split_summary(result)
    assert summary["train"]["n_unique_candidates"] <= 10
    assert summary["train"]["n_unique_jobs"] <= 5
    assert summary["cutoffs"]["train_end"] is not None


def test_rows_with_nan_process_start_time_are_excluded():
    df = _make_history(50)
    df.loc[0:5, "process_start_time"] = pd.NaT
    result = experimental_temporal_split(df, 0.7, 0.1, 0.2)
    total = len(result.train) + len(result.validation) + len(result.test)
    assert total == 44  # 50 - 6 NaT rows
