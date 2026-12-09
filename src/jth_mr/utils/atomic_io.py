"""Crash-safe JSON writes (D51): write to a temp file in the same directory, fsync,
then os.replace() -- a reader (or a resumed run) sees either the old file or the
complete new one, never a truncated file, even after a power loss."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def atomic_write_json(path: Path, obj, **dump_kwargs) -> None:
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, **dump_kwargs)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def is_valid_json_file(path: Path) -> bool:
    try:
        with Path(path).open(encoding="utf-8") as fh:
            json.load(fh)
        return True
    except Exception:  # noqa: BLE001
        return False
