"""Loading of the YAML configuration files under configs/.

Every script loads configuration exclusively through this module so there is a single
place that resolves the project root and parses YAML, and so config-loading errors are
consistent and informative.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

_dotenv_loaded = False


def find_project_root(start: Path | None = None) -> Path:
    """Walk upward from `start` (default: this file) until a directory containing
    `pyproject.toml` is found. Also loads `.env` (if present) from that root the first
    time this is called in a process, so `OPENAI_API_KEY` etc. are available via
    `os.environ` without every script having to remember to call `load_dotenv()`.
    """
    global _dotenv_loaded
    current = (start or Path(__file__)).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists():
            if not _dotenv_loaded:
                load_dotenv(candidate / ".env")
                _dotenv_loaded = True
            return candidate
    raise RuntimeError("Could not locate project root (no pyproject.toml found above).")


@lru_cache(maxsize=None)
def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(name: str, project_root: Path | None = None) -> dict[str, Any]:
    """Load one of the configs/*.yaml files by base name, e.g. load_config("experiment")."""
    root = project_root or find_project_root()
    path = root / "configs" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return _load_yaml(str(path))


def load_all_configs(project_root: Path | None = None) -> dict[str, dict[str, Any]]:
    root = project_root or find_project_root()
    return {
        "experiment": load_config("experiment", root),
        "models": load_config("models", root),
        "prompts": load_config("prompts", root),
        "paths": load_config("paths", root),
    }


def resolve_path(relative: str, project_root: Path | None = None) -> Path:
    root = project_root or find_project_root()
    return root / relative
