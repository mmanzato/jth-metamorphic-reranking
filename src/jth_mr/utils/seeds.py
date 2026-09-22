"""Deterministic seeding helpers.

Every stochastic operation in this project (sampling, negative sampling, MR job-order
permutations, bootstrap resampling) must derive its seed from here, never from an
unseeded global RNG, so runs are exactly reproducible given the same config.
"""

from __future__ import annotations

import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed Python's `random` and NumPy's global RNG. Call once at script start."""
    random.seed(seed)
    np.random.seed(seed)


def derive_seed(base_seed: int, *parts: str | int) -> int:
    """Derive a deterministic child seed from a base seed and arbitrary context parts.

    Used so that, e.g., each (query_id, MR condition, variant) triple gets its own
    reproducible seed without needing a giant hand-maintained seed table, while still
    being a pure deterministic function of (base_seed, parts).
    """
    import hashlib

    payload = f"{base_seed}::" + "::".join(str(p) for p in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    # Take 8 hex chars -> 32-bit non-negative int, well within numpy/random seed range.
    return int(digest[:8], 16)


def make_rng(base_seed: int, *parts: str | int) -> np.random.Generator:
    """Return a fresh, independent NumPy Generator for a derived seed."""
    return np.random.default_rng(derive_seed(base_seed, *parts))
