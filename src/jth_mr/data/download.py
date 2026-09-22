"""Idempotent download of the JTH dataset from Zenodo, plus a pinned clone of the
official Aunsiels/JTH GitHub repository for sanity-check reproduction and manifest
provenance.

The Zenodo file list is discovered dynamically from the record's API response
(never hardcoded URLs), and every downloaded file is checksum-verified against the
MD5 digest Zenodo publishes for it. Files whose checksum already matches are not
re-downloaded (idempotency).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from jth_mr.utils.hashing import file_md5
from jth_mr.utils.logging import get_logger

logger = get_logger("jth_mr.data.download")


@dataclass
class ZenodoFile:
    key: str
    size: int
    checksum: str  # e.g. "md5:277c43a8..."
    download_url: str

    @property
    def md5(self) -> str:
        algo, _, digest = self.checksum.partition(":")
        if algo != "md5":
            raise ValueError(f"Unsupported checksum algorithm '{algo}' for {self.key}")
        return digest


def fetch_zenodo_record(record_id: str, api_base: str) -> dict[str, Any]:
    url = f"{api_base}/{record_id}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def list_zenodo_files(record: dict[str, Any]) -> list[ZenodoFile]:
    files = []
    for f in record.get("files", []):
        links = f.get("links", {})
        download_url = links.get("self") or links.get("download")
        if download_url is None:
            # Fall back to the conventional /records/<id>/files/<key>?download=1 URL.
            download_url = f"https://zenodo.org/records/{record['id']}/files/{f['key']}?download=1"
        files.append(ZenodoFile(key=f["key"], size=f["size"], checksum=f["checksum"], download_url=download_url))
    return files


def download_zenodo_dataset(
    record_id: str,
    api_base: str,
    dest_dir: Path,
    expected_files: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Download all (or `expected_files`) from the Zenodo record into `dest_dir`.

    Returns a report dict keyed by filename with status ("downloaded", "skipped_ok",
    "checksum_mismatch") and the verified MD5.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    record = fetch_zenodo_record(record_id, api_base)
    files = list_zenodo_files(record)
    if expected_files is not None:
        by_key = {f.key: f for f in files}
        missing = set(expected_files) - set(by_key)
        if missing:
            raise RuntimeError(f"Zenodo record {record_id} is missing expected files: {sorted(missing)}")
        files = [by_key[k] for k in expected_files]

    report: dict[str, dict[str, Any]] = {}
    for zf in files:
        target = dest_dir / zf.key
        if target.exists() and file_md5(target) == zf.md5:
            logger.info("Checksum OK, skipping re-download: %s", zf.key)
            report[zf.key] = {"status": "skipped_ok", "md5": zf.md5}
            continue

        logger.info("Downloading %s (%d bytes)...", zf.key, zf.size)
        resp = requests.get(zf.download_url, timeout=120, stream=True)
        resp.raise_for_status()
        with target.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)

        actual_md5 = file_md5(target)
        if actual_md5 != zf.md5:
            report[zf.key] = {"status": "checksum_mismatch", "expected": zf.md5, "actual": actual_md5}
            logger.error("Checksum MISMATCH for %s: expected %s, got %s", zf.key, zf.md5, actual_md5)
        else:
            report[zf.key] = {"status": "downloaded", "md5": actual_md5}
            logger.info("Downloaded and verified: %s", zf.key)

    return {
        "zenodo_record_id": record_id,
        "zenodo_doi": record.get("doi"),
        "zenodo_concept_doi": record.get("conceptdoi"),
        "zenodo_publication_date": record.get("metadata", {}).get("publication_date"),
        "files": report,
    }


def clone_or_update_jth_repo(repo_url: str, dest_dir: Path) -> str:
    """Clone the official JTH repo into `dest_dir` if absent, else fetch+pull. Returns
    the resulting HEAD commit hash (recorded in every experiment manifest).
    """
    if not (dest_dir / ".git").exists():
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Cloning %s into %s", repo_url, dest_dir)
        subprocess.run(["git", "clone", repo_url, str(dest_dir)], check=True, capture_output=True, text=True)
    else:
        logger.info("JTH repo already present at %s; leaving as-is (idempotent).", dest_dir)

    out = subprocess.run(
        ["git", "-C", str(dest_dir), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    )
    commit = out.stdout.strip()
    logger.info("Pinned JTH repo commit: %s", commit)
    return commit
