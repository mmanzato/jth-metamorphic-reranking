"""Tests for the cache-integrity correction (D42/D-series): a cached response is
only reusable if BOTH its status is "ok" AND its stored prompt_hash matches the
prompt currently being requested for this exact request_id. Imports
already_done() from scripts/08_run_source_condition.py and
scripts/10_run_metamorphic_experiment.py as modules (they have no CLI side effects
at import time -- all work happens inside main()) via importlib, mirroring
tests/test_artifact_provenance.py's existing pattern.

This is the permanent regression test for the exact finding that prompted the
GPT-5.6 Luna / Qwen3-14B final cache-integrity audit: request_id equality
(model_key/strategy/query_id/condition/variant/replicate) does NOT guarantee
prompt-content equality across a pilot/final (or any other) artifact-regeneration
boundary -- 8 stale responses per model were found and corrected because the old
already_done() checked only request_id + status, never prompt_hash.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_module(script_name: str, module_name: str):
    script_path = _ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(_ROOT / "src"))
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def source_module():
    return _load_module("08_run_source_condition.py", "cache_integrity_source_module")


@pytest.fixture(scope="module")
def metamorphic_module():
    return _load_module("10_run_metamorphic_experiment.py", "cache_integrity_metamorphic_module")


def _write_response(dir_path: Path, key: str, status: str, prompt_hash: str, ranking: bool = True) -> None:
    """Write a raw response and (by default) its sibling ranking file. D51: the
    runners derive rankings/ from raw_responses/, so tests must use that layout."""
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / f"{key}.json").write_text(json.dumps({"status": status, "prompt_hash": prompt_hash}))
    if ranking:
        rdir = dir_path.parent / dir_path.name.replace("raw_responses", "rankings", 1)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / f"{key}.json").write_text(json.dumps({"ranking": []}))


MODULE_FIXTURES = ["source_module", "metamorphic_module"]


@pytest.mark.parametrize("module_fixture", MODULE_FIXTURES)
def test_matching_prompt_hash_is_reusable(module_fixture, request, tmp_path):
    module = request.getfixturevalue(module_fixture)
    _write_response(tmp_path / "raw_responses", "k1", "ok", "abc123")
    assert module.already_done(tmp_path / "raw_responses", "k1", "abc123") is True


@pytest.mark.parametrize("module_fixture", MODULE_FIXTURES)
def test_same_request_id_different_prompt_hash_is_not_reusable(module_fixture, request, tmp_path):
    """The core D42 regression test: a response with the SAME request identifier
    (same file, same key) but a prompt_hash that does not match what is CURRENTLY
    being requested must be treated as NOT done -- exactly the stale-pilot-cache
    scenario found in the GPT/Qwen final audit.
    """
    module = request.getfixturevalue(module_fixture)
    _write_response(tmp_path / "raw_responses", "k1", "ok", "old_stale_hash")
    assert module.already_done(tmp_path / "raw_responses", "k1", "new_current_hash") is False


@pytest.mark.parametrize("module_fixture", MODULE_FIXTURES)
def test_invalid_status_is_final_when_prompt_hash_matches(module_fixture, request, tmp_path):
    """D46/D51: an invalid ranking is a final outcome, never re-sampled."""
    module = request.getfixturevalue(module_fixture)
    _write_response(tmp_path / "raw_responses", "k1", "invalid_ranking", "abc123")
    assert module.already_done(tmp_path / "raw_responses", "k1", "abc123") is True


@pytest.mark.parametrize("module_fixture", MODULE_FIXTURES)
def test_invalid_status_with_stale_prompt_hash_is_not_reusable(module_fixture, request, tmp_path):
    module = request.getfixturevalue(module_fixture)
    _write_response(tmp_path / "raw_responses", "k1", "invalid_ranking", "old_stale_hash")
    assert module.already_done(tmp_path / "raw_responses", "k1", "new_current_hash") is False


@pytest.mark.parametrize("module_fixture", MODULE_FIXTURES)
def test_error_status_is_never_reusable(module_fixture, request, tmp_path):
    module = request.getfixturevalue(module_fixture)
    _write_response(tmp_path / "raw_responses", "k1", "error", "abc123")
    assert module.already_done(tmp_path / "raw_responses", "k1", "abc123") is False


@pytest.mark.parametrize("module_fixture", MODULE_FIXTURES)
def test_missing_ranking_file_is_not_reusable(module_fixture, request, tmp_path):
    """D51: a raw response without its ranking file (crash between writes) is re-sent."""
    module = request.getfixturevalue(module_fixture)
    _write_response(tmp_path / "raw_responses", "k1", "ok", "abc123", ranking=False)
    assert module.already_done(tmp_path / "raw_responses", "k1", "abc123") is False


@pytest.mark.parametrize("module_fixture", MODULE_FIXTURES)
def test_missing_file_is_not_reusable(module_fixture, request, tmp_path):
    module = request.getfixturevalue(module_fixture)
    assert module.already_done(tmp_path / "raw_responses", "does_not_exist", "abc123") is False


@pytest.mark.parametrize("module_fixture", MODULE_FIXTURES)
def test_corrupt_json_is_not_reusable(module_fixture, request, tmp_path):
    module = request.getfixturevalue(module_fixture)
    (tmp_path / "raw_responses").mkdir(parents=True, exist_ok=True)
    (tmp_path / "raw_responses" / "k1.json").write_text("{not valid json")
    assert module.already_done(tmp_path / "raw_responses", "k1", "abc123") is False
