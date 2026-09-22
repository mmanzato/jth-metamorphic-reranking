#!/usr/bin/env python3
"""Download the JTH dataset from Zenodo and pin the official GitHub repo commit.

Idempotent: re-running skips files whose checksum already matches, and reuses an
existing vendor/JTH clone instead of re-cloning.

Usage:
    python scripts/00_download_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jth_mr.data.download import clone_or_update_jth_repo, download_zenodo_dataset  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.00_download_data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)

    dest_dir = root / paths_cfg["raw_data_dir"]
    report = download_zenodo_dataset(
        record_id=paths_cfg["zenodo_record_id"],
        api_base=paths_cfg["zenodo_api_base"],
        dest_dir=dest_dir,
        expected_files=paths_cfg["expected_files"],
    )

    vendor_dir = root / paths_cfg["vendor_jth_dir"]
    jth_commit = clone_or_update_jth_repo(paths_cfg["jth_github_repo"], vendor_dir)
    report["jth_github_commit"] = jth_commit

    manifest_path = root / paths_cfg["manifests_dir"] / "dataset_download.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)

    logger.info("Download report written to %s", manifest_path)
    for fname, status in report["files"].items():
        logger.info("  %s: %s", fname, status["status"])

    if any(s["status"] == "checksum_mismatch" for s in report["files"].values()):
        logger.error("One or more files failed checksum verification. See report above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
