"""Hashing utilities used for checksums, prompt versioning, and candidate-pool identity.

All hashes are SHA-256 unless the source system defines otherwise (e.g. Zenodo/JTH
publishes MD5 checksums, so file-integrity verification against Zenodo uses MD5; SHA-256
is used everywhere else this project creates its own hashes).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    """MD5 digest of a file, used only to verify against Zenodo-published checksums."""
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON serialization: sorted keys, no extraneous whitespace.

    Used as the basis for hashing prompts, candidate pools, and canonical semantic
    objects so that two logically-identical structures always hash identically
    regardless of dict insertion order.
    """
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def content_hash(obj: Any) -> str:
    """SHA-256 hash of the canonical JSON serialization of `obj`."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def short_hash(obj: Any, length: int = 12) -> str:
    """A shortened content hash, convenient for filenames/IDs while remaining unique
    enough in practice for this project's scale (thousands, not billions, of objects).
    """
    return content_hash(obj)[:length]
