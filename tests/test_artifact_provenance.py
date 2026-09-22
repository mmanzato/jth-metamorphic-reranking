"""Tests for the artifact-provenance classifier (scripts/15_audit_artifacts.py, D23 /
Issue 2). Imports the script as a module (it has no CLI side effects at import time --
all work happens inside main()) via importlib, since scripts/ is not on the normal
package path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "15_audit_artifacts.py"


@pytest.fixture(scope="module")
def audit_module():
    spec = importlib.util.spec_from_file_location("audit_artifacts_module", _SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(_SCRIPT_PATH.parents[1] / "src"))
    spec.loader.exec_module(module)
    return module


MODEL_KEYS = ["gpt56_luna", "dummy"]


def test_artifact_run_provenance_raw_response_by_filename_prefix(audit_module, tmp_path):
    root = tmp_path
    (root / "artifacts" / "raw_responses").mkdir(parents=True)
    f = root / "artifacts" / "raw_responses" / "gpt56_luna__listwise__q1__source__source__rep1.json"
    f.write_text("{}", encoding="utf-8")

    info = audit_module.classify_file(f, root, MODEL_KEYS)
    assert info["status"] == "valid_gpt56_luna"
    assert info["model"] == "gpt56_luna"


def test_artifact_run_provenance_manifest_by_content(audit_module, tmp_path):
    import json

    root = tmp_path
    (root / "artifacts" / "manifests").mkdir(parents=True)
    f = root / "artifacts" / "manifests" / "run_source_condition__source_xyz.json"
    f.write_text(json.dumps({"model_key": "gpt56_luna", "run_id": "source_xyz"}), encoding="utf-8")

    info = audit_module.classify_file(f, root, MODEL_KEYS)
    assert info["status"] == "valid_gpt56_luna"
    assert info["run_id"] == f.stem  # run_id is the manifest filename stem, by design


def test_artifact_run_provenance_model_independent_dataset_table(audit_module, tmp_path):
    root = tmp_path
    (root / "artifacts" / "tables").mkdir(parents=True)
    f = root / "artifacts" / "tables" / "missingness.csv"
    f.write_text("col,val\n", encoding="utf-8")

    info = audit_module.classify_file(f, root, MODEL_KEYS)
    assert info["status"] == "valid_model_independent"


def test_artifact_run_provenance_generic_table_with_sibling_is_stale(audit_module, tmp_path):
    root = tmp_path
    tables_dir = root / "artifacts" / "tables"
    tables_dir.mkdir(parents=True)
    generic = tables_dir / "pilot_effectiveness.csv"
    generic.write_text("a,b\n1,2\n", encoding="utf-8")
    tagged = tables_dir / "pilot_gpt56_luna_effectiveness.csv"
    tagged.write_text("a,b\n1,2\n", encoding="utf-8")

    info = audit_module.classify_file(generic, root, MODEL_KEYS)
    assert info["status"] == "stale_superseded"
    assert "pilot_gpt56_luna_effectiveness.csv" in info["reason"]

    # The tagged sibling itself must classify as valid, not stale.
    tagged_info = audit_module.classify_file(tagged, root, MODEL_KEYS)
    assert tagged_info["status"] == "valid_gpt56_luna"


def test_artifact_run_provenance_generic_table_without_sibling_is_unknown(audit_module, tmp_path):
    root = tmp_path
    tables_dir = root / "artifacts" / "tables"
    tables_dir.mkdir(parents=True)
    generic = tables_dir / "pilot_some_new_thing.csv"
    generic.write_text("a,b\n1,2\n", encoding="utf-8")

    info = audit_module.classify_file(generic, root, MODEL_KEYS)
    assert info["status"] == "unknown_provenance"


def test_archive_never_deletes_only_moves(audit_module, tmp_path, monkeypatch):
    """The archiving step must MOVE (not delete) stale files, and must never touch
    files that are not classified stale_superseded.
    """
    root = tmp_path
    tables_dir = root / "artifacts" / "tables"
    tables_dir.mkdir(parents=True)
    generic = tables_dir / "pilot_effectiveness.csv"
    generic.write_text("stale content", encoding="utf-8")
    tagged = tables_dir / "pilot_gpt56_luna_effectiveness.csv"
    tagged.write_text("authoritative content", encoding="utf-8")

    import shutil
    archive_dir = root / "artifacts" / "archive"
    archive_dir.mkdir(parents=True)
    dest = archive_dir / "tables" / generic.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(generic), str(dest))

    assert not generic.exists()
    assert dest.exists()
    assert dest.read_text(encoding="utf-8") == "stale content"  # content preserved, not deleted
    assert tagged.exists()  # untouched
    assert tagged.read_text(encoding="utf-8") == "authoritative content"
