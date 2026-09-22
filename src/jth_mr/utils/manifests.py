"""Run manifests: every experimental run writes a manifest capturing everything needed
to reproduce it (Phase 29 of the project design). Manifests are never overwritten —
each run gets a unique run_id and its own manifest file under artifacts/manifests/.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

_TRACKED_PACKAGES = [
    "pandas", "numpy", "pyarrow", "scikit-learn", "scipy", "statsmodels",
    "pydantic", "pyyaml", "python-dotenv", "requests", "openai", "tenacity",
    "tqdm", "matplotlib",
]


def new_run_id(prefix: str) -> str:
    """A unique, sortable run identifier: `<prefix>_<UTC timestamp>_<short uuid>`."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{ts}_{uuid.uuid4().hex[:8]}"


def _git_commit_hash(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return None


def _git_is_dirty(repo_dir: Path) -> bool | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return bool(out.stdout.strip())
    except Exception:
        return None


def _package_versions() -> dict[str, str]:
    versions = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "NOT_INSTALLED"
    return versions


def environment_snapshot(project_root: Path, vendor_jth_dir: Path) -> dict[str, Any]:
    """Everything needed to identify the code/environment state of a run."""
    return {
        "project_git_commit": _git_commit_hash(project_root),
        "project_git_dirty": _git_is_dirty(project_root),
        "jth_vendor_git_commit": _git_commit_hash(vendor_jth_dir),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": _package_versions(),
    }


class ManifestWriter:
    """Accumulates manifest fields for one run and writes a single JSON file at the end.

    Usage:
        mw = ManifestWriter(run_id, stage="retriever_training", manifests_dir=...)
        mw.set("config", cfg_dict)
        mw.set("random_seed", 42)
        mw.mark_start()
        ... do work ...
        mw.mark_end()
        mw.write()
    """

    def __init__(self, run_id: str, stage: str, manifests_dir: Path, project_root: Path,
                 vendor_jth_dir: Path):
        self.run_id = run_id
        self.stage = stage
        self.manifests_dir = manifests_dir
        self._data: dict[str, Any] = {
            "run_id": run_id,
            "stage": stage,
            "environment": environment_snapshot(project_root, vendor_jth_dir),
        }

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value

    def update(self, values: dict[str, Any]) -> None:
        self._data.update(values)

    def mark_start(self) -> None:
        self._data["start_timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    def mark_end(self) -> None:
        self._data["end_timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    def path(self) -> Path:
        return self.manifests_dir / f"{self.stage}__{self.run_id}.json"

    def write(self) -> Path:
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.path()
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(self._data, fh, indent=2, default=str, sort_keys=True)
        return out_path
