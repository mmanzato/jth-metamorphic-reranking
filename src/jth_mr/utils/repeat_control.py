"""Canonical primary repeat-control query-ID reconstruction (D47).

Fixes a bug found during the post-hoc five-model cross-model integrity audit
(`artifacts/reports/FINAL_CROSS_MODEL_INTEGRITY_AUDIT.md`): the cross-model
comparison scripts (originally `scripts/20_cross_model_comparison.py`, then
copied into 21/23/24) reconstructed each model's primary n=100 repeat-control
query-ID set by sampling from that model's own effectiveness-table query IDs
(`sorted(set(eff[model]["query_id"]))`) rather than from the fixed,
model-independent frozen query population. This happened to reproduce the
correct set for every model whose effectiveness table has exactly 500 rows,
but silently diverged for Gemini 3.8 Flash, whose effectiveness table has 499
rows because one query's SOURCE ranking is invalid and is therefore correctly
excluded (D46 rule 2). `random.Random(seed).sample(population, k)` is a
deterministic function of the *exact* population list content and order, not
merely "which k of a known universe of IDs" -- removing even one element before
sampling produces an essentially unrelated k-subset.

Primary repeat-control membership must be established from the fixed,
model-independent frozen population BEFORE any validity filtering (missing
SOURCE, invalid ranking, MR inapplicability, ...) is applied -- validity
filtering happens downstream, as an intersection against this canonical set,
never as an input to computing the set itself.

This module is the single source of truth for that reconstruction, used by
every script needing to know "which 100 (or 30, for the pilot) queries are the
pre-specified primary repeat-control set." `scripts/08_run_source_condition.py`
keeps its own `determine_repeat_control_queries()` (identical algorithm,
frozen since D8) because it runs earliest, before any manifest necessarily
exists in every deployment context, and drives the actual API request plan --
this module is for every downstream *analysis* script.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from jth_mr.utils.config import find_project_root, load_config

_EXPECTED_POPULATION_SIZE = {"pilot": 30, "final": 500}


def load_primary_repeat_control_ids(
    root: Path | None = None,
    which: str = "final",
    n: int | None = None,
    seed: int | None = None,
) -> set[str]:
    """Return the canonical primary repeat-control query-ID set.

    Derived ONLY from the frozen, model-independent query population recorded
    in `artifacts/manifests/sample_{which}_query_ids.json` -- never from an
    effectiveness table, a robustness table, available response files, or any
    other model-specific or validity-dependent source. Byte-identical
    algorithm to `determine_repeat_control_queries()` in
    `scripts/08_run_source_condition.py`: `random.Random(seed).sample(sorted(population), n)`.

    Args:
        root: project root (defaults to `find_project_root()`).
        which: "pilot" or "final".
        n: repeat-control size (defaults to the frozen config value for `which`).
        seed: RNG seed (defaults to `exp_cfg["random_seed"]`).

    Returns:
        The canonical set of `n` query IDs, a subset of the frozen `which`
        population.
    """
    root = root or find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    seed = exp_cfg["random_seed"] if seed is None else seed
    rc_cfg = exp_cfg["repeat_control"]
    n = (rc_cfg["pilot_queries"] if which == "pilot" else rc_cfg["final_queries"]) if n is None else n

    manifest_path = root / paths_cfg["manifests_dir"] / f"sample_{which}_query_ids.json"
    with open(manifest_path, encoding="utf-8") as f:
        population = sorted(set(json.load(f)["query_ids"]))

    expected_size = _EXPECTED_POPULATION_SIZE.get(which)
    if expected_size is not None and len(population) != expected_size:
        raise AssertionError(
            f"Frozen {which} query population has {len(population)} IDs, expected "
            f"{expected_size} -- refusing to derive repeat-control membership from an "
            f"unexpected population size."
        )

    n_effective = min(n, len(population))
    rng = random.Random(seed)
    repeat_ids = set(rng.sample(population, n_effective))

    assert len(repeat_ids) == n_effective, "sampled set size must equal the requested n"
    assert repeat_ids <= set(population), "every canonical ID must belong to the frozen population"

    return repeat_ids
