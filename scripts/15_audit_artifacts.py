#!/usr/bin/env python3
"""Non-destructive provenance audit of everything under artifacts/ (Issue 2 / D23).

Classifies every artifact file as one of:
    valid_<model_key>       -- unambiguously produced by one named model/provider
    valid_model_independent -- dataset/pipeline artifact that never varies by model
                                (retriever, candidate pools, prompts, dataset QA tables)
    stale_superseded        -- a generic, model-ambiguous filename with a clear
                                model-tagged replacement already present
    unknown_provenance      -- could not be classified; needs a human to look

Writes artifacts/audit/artifact_provenance.csv (every row: filepath, run_id, provider,
model, status, reason). Files classified `stale_superseded` are MOVED (never deleted)
to artifacts/archive/, preserving their relative path, with a README.txt explaining
why. Nothing else is modified. Makes no API calls.

Usage:
    python scripts/15_audit_artifacts.py
    python scripts/15_audit_artifacts.py --apply-archive   # actually move the files
                                                             # (default is a dry run)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.15_audit_artifacts")

# Directories that are inherently model-independent pipeline state, never a source of
# provider/model mixing risk.
_MODEL_INDEPENDENT_DIRS = {
    "candidate_pools", "prompts", "models", "manifests",  # manifests handled specially below
}
_MODEL_INDEPENDENT_TABLE_BASENAMES = {
    "data_summary.csv", "missingness.csv", "stage_distribution.csv",
    "interactions_over_time.pdf", "missingness.pdf",
}


def _known_model_keys(models_cfg: dict) -> list[str]:
    return sorted(models_cfg.get("models", {}).keys(), key=len, reverse=True)  # longest first (avoid partial matches)


def _detect_model_in_filename(name: str, model_keys: list[str]) -> str | None:
    for key in model_keys:
        if f"__{key}__" in name or f"_{key}_" in name or name.endswith(f"_{key}.csv") \
                or name.endswith(f"_{key}.pdf") or name.endswith(f"_{key}.json"):
            return key
    return None


def _detect_model_in_manifest(path: Path) -> str | None:
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:  # noqa: BLE001
        return None
    return data.get("model_key")


def _find_superseding_sibling(path: Path, model_keys: list[str]) -> str | None:
    """For a generic filename like `pilot_effectiveness.csv`, look for a sibling
    `pilot_<model>_effectiveness.csv` (any known model key) in the same directory.
    Returns the sibling's name if found (unambiguously, for exactly one model).
    """
    stem_parts = path.stem.split("_", 1)
    if len(stem_parts) != 2:
        return None
    which, rest = stem_parts
    candidates = []
    for key in model_keys:
        sibling = path.parent / f"{which}_{key}_{rest}{path.suffix}"
        if sibling.exists() and sibling != path:
            candidates.append(sibling.name)
    if len(candidates) == 1:
        return candidates[0]
    return None


def classify_file(path: Path, root: Path, model_keys: list[str]) -> dict:
    rel = path.relative_to(root)
    parts = rel.parts
    name = path.name

    if name in (".gitkeep",):
        return {"status": "not_applicable", "reason": "placeholder file", "model": None, "run_id": None, "provider": None}

    if "archive" in parts or "audit" in parts or "reports" in parts:
        return {"status": "not_applicable", "reason": "already archived or is itself an audit/report output",
                "model": None, "run_id": None, "provider": None}

    # `parts[0]` is always "artifacts" (rel is relative to the project root, not to
    # artifacts_dir itself) -- the meaningful top-level category is parts[1].
    top_dir = parts[1] if len(parts) > 2 else None

    # raw_responses/ and rankings/: filename is "<model>__<strategy>__...json" by
    # construction (scripts/08, scripts/10) -- always unambiguous.
    if top_dir in ("raw_responses", "rankings"):
        model = name.split("__", 1)[0]
        return {"status": f"valid_{model}", "reason": "model key is the filename prefix by construction",
                "model": model, "run_id": None, "provider": None}

    if top_dir == "manifests" and name.endswith(".json"):
        model = _detect_model_in_manifest(path)
        if model:
            return {"status": f"valid_{model}", "reason": "model_key found in manifest JSON content",
                     "model": model, "run_id": path.stem, "provider": None}
        return {"status": "valid_model_independent", "reason": "dataset/pipeline manifest with no model_key field",
                "model": None, "run_id": path.stem, "provider": None}

    if top_dir in _MODEL_INDEPENDENT_DIRS:
        return {"status": "valid_model_independent", "reason": f"artifacts/{top_dir}/ never varies by LLM model",
                "model": None, "run_id": None, "provider": None}

    if name in _MODEL_INDEPENDENT_TABLE_BASENAMES:
        return {"status": "valid_model_independent", "reason": "dataset-QA table, computed before any LLM call",
                "model": None, "run_id": None, "provider": None}

    if name.startswith("metamorphic_audit_"):
        return {"status": "valid_model_independent",
                "reason": "prompt-level audit table; depends on the sample, not the LLM model",
                "model": None, "run_id": None, "provider": None}

    # tables/ and statistics/ and figures/: look for an explicit model key in the name.
    model = _detect_model_in_filename(name, model_keys)
    if model:
        return {"status": f"valid_{model}", "reason": "model key is explicit in the filename",
                "model": model, "run_id": None, "provider": None}

    # No model key in the name -- is there an unambiguous model-tagged sibling that
    # supersedes it?
    sibling = _find_superseding_sibling(path, model_keys)
    if sibling:
        return {"status": "stale_superseded", "reason": f"generic/ambiguous filename; superseded by '{sibling}'",
                "model": None, "run_id": None, "provider": None}

    return {"status": "unknown_provenance", "reason": "no model key in filename/content and no matching "
                                                        "model-tagged sibling found -- needs manual review",
            "model": None, "run_id": None, "provider": None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-archive", action="store_true",
                         help="Actually move stale_superseded files into artifacts/archive/. "
                              "Without this flag, the script only reports what it WOULD move.")
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    models_cfg = load_config("models", root)
    model_keys = _known_model_keys(models_cfg)

    artifacts_dir = root / paths_cfg["artifacts_dir"]
    archive_dir = artifacts_dir / "archive"
    audit_dir = artifacts_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    to_archive: list[Path] = []
    for path in sorted(artifacts_dir.rglob("*")):
        if path.is_dir():
            continue
        info = classify_file(path, root, model_keys)
        rows.append({"filepath": str(path.relative_to(root)), **info})
        if info["status"] == "stale_superseded":
            to_archive.append(path)

    df = pd.DataFrame(rows)
    out_path = audit_dir / "artifact_provenance.csv"
    df.to_csv(out_path, index=False)

    logger.info("Audited %d files under %s.", len(df), artifacts_dir)
    logger.info("Status breakdown:\n%s", df["status"].value_counts().to_string())
    logger.info("Provenance report written to %s", out_path)

    if to_archive:
        logger.info("%d file(s) classified stale_superseded:", len(to_archive))
        for p in to_archive:
            logger.info("  %s", p.relative_to(root))

        if args.apply_archive:
            archive_dir.mkdir(parents=True, exist_ok=True)
            readme = archive_dir / "README.txt"
            if not readme.exists():
                readme.write_text(
                    "Files here were moved by scripts/15_audit_artifacts.py because their filename did not "
                    "encode which model/provider produced them (a generic name like 'pilot_effectiveness.csv' "
                    "written by both the DummyProvider smoke test and the real gpt-5.6-luna pilot run, last "
                    "write silently winning). They are NOT deleted. The authoritative, unambiguous versions "
                    "live under artifacts/tables/, artifacts/statistics/, artifacts/figures/ with the model key "
                    "in the filename (e.g. pilot_gpt56_luna_effectiveness.csv). See "
                    "docs/METHODOLOGICAL_DECISIONS.md D23 and artifacts/audit/artifact_provenance.csv for the "
                    "full reasoning and per-file classification.\n",
                    encoding="utf-8",
                )
            for p in to_archive:
                dest = archive_dir / p.relative_to(artifacts_dir)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(dest))
            logger.info("Moved %d file(s) to %s", len(to_archive), archive_dir)
        else:
            logger.info("Dry run (no --apply-archive): nothing was moved. Re-run with --apply-archive to archive them.")


if __name__ == "__main__":
    main()
