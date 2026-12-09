"""Regression tests for the canonical primary repeat-control ID helper (D47).

These tests pin the fix for the bug found during the post-hoc five-model
cross-model integrity audit (`artifacts/reports/FINAL_CROSS_MODEL_INTEGRITY_AUDIT.md`,
`artifacts/reports/FINAL_70TEST_CORRECTION_REPORT.md`): the primary n=100
repeat-control query-ID set must be derived ONLY from the frozen,
model-independent final query population, never from a model's own
effectiveness table (or any other validity-dependent source) -- doing the
latter silently breaks whenever that table has fewer than the full population
size, as happened for Gemini 3.8 Flash (one invalid SOURCE response correctly
excluded, D46 rule 2).

Tests A, B, E, and the two structural-assertion tests are self-contained (a
synthetic fake project root under `tmp_path`, no real project data required).
Tests C and D are integration tests against this project's own real, already-
cached final-run artifacts; they make no API call and skip gracefully if that
cached data is not present (matching the precedent in test_llm_providers.py).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest
import yaml

from jth_mr.utils.repeat_control import load_primary_repeat_control_ids

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_root(tmp_path: Path, population: list[str], n: int = 100, seed: int = 42,
                     which: str = "final") -> Path:
    root = tmp_path
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = \"fake\"\n", encoding="utf-8")
    (root / "configs" / "paths.yaml").write_text(
        yaml.dump({"manifests_dir": "artifacts/manifests"}), encoding="utf-8")
    (root / "configs" / "experiment.yaml").write_text(
        yaml.dump({"random_seed": seed, "repeat_control": {"pilot_queries": 30, "final_queries": n}}),
        encoding="utf-8")
    (root / "artifacts" / "manifests" / f"sample_{which}_query_ids.json").write_text(
        json.dumps({"query_ids": population}), encoding="utf-8")
    return root


@pytest.fixture
def population_500() -> list[str]:
    return [f"q_{i:05d}" for i in range(500)]


@pytest.fixture
def fake_root_500(tmp_path: Path, population_500: list[str]) -> Path:
    return _make_fake_root(tmp_path, population_500, n=100, seed=42, which="final")


# --- Test A: an effectiveness table losing a query must not affect canonical ids ---

def test_A_removing_source_valid_query_does_not_change_canonical_ids(fake_root_500, population_500):
    canonical = load_primary_repeat_control_ids(root=fake_root_500, which="final")

    # Reproduce the OLD buggy pattern directly (pre-D47), to prove the bug was
    # real and that the fixed helper does not reproduce it:
    full_eff_ids = sorted(population_500)
    reduced_eff_ids = sorted(q for q in population_500 if q != population_500[0])
    old_buggy_full = set(random.Random(42).sample(full_eff_ids, 100))
    old_buggy_reduced = set(random.Random(42).sample(reduced_eff_ids, 100))

    assert old_buggy_full != old_buggy_reduced, (
        "sanity check on the test fixture itself: the old eff-table-derived "
        "pattern really is sensitive to population changes"
    )
    assert canonical == old_buggy_full, "canonical ids must match the undamaged (full-population) case"

    # The fixed helper's signature takes no effectiveness table at all, so it is
    # unaffected by construction -- confirm determinism across repeated calls:
    assert canonical == load_primary_repeat_control_ids(root=fake_root_500, which="final")


# --- Test B: canonical ids identical across all five models, pre-validity-filter ---

def test_B_canonical_ids_identical_for_all_five_models(fake_root_500):
    per_model = {
        m: load_primary_repeat_control_ids(root=fake_root_500, which="final")
        for m in ["GPT", "Qwen", "Gemma", "GPTOSS", "Gemini"]
    }
    ids = list(per_model.values())
    assert all(s == ids[0] for s in ids)
    assert len(ids[0]) == 100


# --- Test C: Gemini's actual generated repeat-response files match the canonical set

_RAW_RESPONSES_DIR = _PROJECT_ROOT / "artifacts" / "raw_responses"
_MANIFEST_PATH = _PROJECT_ROOT / "artifacts" / "manifests" / "sample_final_query_ids.json"

_HAS_GEMINI_FINAL_DATA = (
    _RAW_RESPONSES_DIR.exists()
    and any(_RAW_RESPONSES_DIR.glob("gemini_3_8_flash_final__listwise__*__source__source__rep2.json"))
    and _MANIFEST_PATH.exists()
)

skip_without_gemini_final = pytest.mark.skipif(
    not _HAS_GEMINI_FINAL_DATA,
    reason="No cached gemini_3_8_flash_final raw responses present (artifacts/ is "
           "git-ignored); this test verifies already-cached responses only and "
           "never triggers a new API call.",
)


@skip_without_gemini_final
def test_C_gemini_actual_generated_repeat_set_matches_canonical():
    canonical = load_primary_repeat_control_ids(root=_PROJECT_ROOT, which="final")
    actual = set()
    for f in _RAW_RESPONSES_DIR.glob("gemini_3_8_flash_final__listwise__*__source__source__rep2.json"):
        m = re.search(r"listwise__(q_\d+)__source__source__rep2", f.name)
        if m:
            actual.add(m.group(1))
    assert actual == canonical


# --- Test D: GPT/Qwen's extra 23 historical repeat queries never enter the primary set

_HAS_GPT_FINAL_DATA = (
    _RAW_RESPONSES_DIR.exists()
    and any(_RAW_RESPONSES_DIR.glob("gpt56_luna__listwise__*__source__source__rep2.json"))
)

skip_without_gpt_final = pytest.mark.skipif(
    not _HAS_GPT_FINAL_DATA,
    reason="No cached gpt56_luna final raw responses present; skipped, never "
           "triggers a new API call.",
)


@skip_without_gpt_final
def test_D_gpt_extra_historical_repeat_queries_excluded_from_primary_set():
    canonical = load_primary_repeat_control_ids(root=_PROJECT_ROOT, which="final")
    assert len(canonical) == 100

    actual_gpt = set()
    for f in _RAW_RESPONSES_DIR.glob("gpt56_luna__listwise__*__source__source__rep2.json"):
        m = re.search(r"listwise__(q_\d+)__source__source__rep2", f.name)
        if m:
            actual_gpt.add(m.group(1))

    # D25 froze 123 physical repeats; D48 (JBCS revision, E1) extended them to the whole
    # 500-query final sample. The physical set may also hold stale pilot-era files that
    # analyses filter out, so only containment is asserted, never an exact count.
    final_sample = set(json.loads(
        (_PROJECT_ROOT / "artifacts" / "manifests" / "sample_final_query_ids.json").read_text()
    )["query_ids"])
    assert canonical <= actual_gpt, "the canonical 100 must be a subset of GPT's actual repeats"
    assert final_sample <= actual_gpt, "D48 E1: every final-sample query must have a repeat"
    extra = actual_gpt - canonical
    assert len(extra) >= 23
    assert canonical.isdisjoint(extra)
    # The primary set is still exactly the frozen 100 (D25), unaffected by the extension.
    assert len(load_primary_repeat_control_ids(root=_PROJECT_ROOT, which="final")) == 100


# --- Test E: a hypothetical invalid SOURCE within the population leaves the -------
# --- canonical set unchanged; only downstream pairwise intersections may shrink n --

def test_E_hypothetical_invalid_source_leaves_canonical_set_unchanged(tmp_path):
    population = [f"q_{i:05d}" for i in range(500)]
    root = _make_fake_root(tmp_path, population, n=100, seed=42, which="final")
    canonical_before = load_primary_repeat_control_ids(root=root, which="final")

    # The manifest records query POPULATION membership, never response validity --
    # a hypothetical invalid SOURCE ranking for any query never touches it.
    manifest = json.loads((root / "artifacts" / "manifests" / "sample_final_query_ids.json").read_text())
    assert len(manifest["query_ids"]) == 500

    canonical_after = load_primary_repeat_control_ids(root=root, which="final")
    assert canonical_before == canonical_after
    assert len(canonical_after) == 100


# --- Structural assertions on the helper itself -------------------------------------

def test_helper_returns_100_ids_all_within_population(fake_root_500, population_500):
    ids = load_primary_repeat_control_ids(root=fake_root_500, which="final")
    assert len(ids) == 100
    assert ids <= set(population_500)


def test_helper_rejects_unexpected_population_size(tmp_path):
    bad_population = [f"q_{i:05d}" for i in range(499)]  # not the expected 500
    root = _make_fake_root(tmp_path, bad_population, n=100, seed=42, which="final")
    with pytest.raises(AssertionError):
        load_primary_repeat_control_ids(root=root, which="final")


def test_helper_matches_project_real_canonical_final_set():
    """Sanity-checks the real project data directly: the helper's output against
    the real `sample_final_query_ids.json` must have exactly 100 IDs, all drawn
    from the frozen 500-query final sample.
    """
    if not _MANIFEST_PATH.exists():
        pytest.skip("Real artifacts/manifests/sample_final_query_ids.json not present.")
    ids = load_primary_repeat_control_ids(root=_PROJECT_ROOT, which="final")
    population = set(json.loads(_MANIFEST_PATH.read_text())["query_ids"])
    assert len(population) == 500
    assert len(ids) == 100
    assert ids <= population
