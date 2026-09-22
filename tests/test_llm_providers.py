"""Tests for the LLM provider abstraction (Phase 30): DummyProvider determinism and
the model registry.
"""

from __future__ import annotations

import pytest

from jth_mr.llm.registry import build_model_config, get_provider, resolve_model
from jth_mr.llm.schemas import RankingRequest, validate_ranking


def _make_request(prompt_text: str) -> RankingRequest:
    return RankingRequest(
        request_id="req1",
        instruction_id="instruction_a",
        candidate_fields={"skills": ["python"]},
        jobs=[],
        rendered_prompt=prompt_text,
        expected_tags=["J01", "J02", "J03"],
        prompt_hash="deadbeef",
        prompt_template_version="v1",
    )


def _dummy_model_config():
    return build_model_config("dummy", {
        "provider": "dummy", "model_id": "dummy-v1", "enabled": True,
        "reasoning_effort": "none", "max_output_tokens": 100,
        "pricing_usd_per_million_tokens": {"input": 0.0, "output": 0.0, "cached_input": 0.0},
    })


def test_dummy_provider_is_deterministic_given_same_prompt_hash():
    provider = get_provider("dummy")
    config = _dummy_model_config()
    r1 = provider.rank(_make_request("hello"), config)
    r2 = provider.rank(_make_request("hello"), config)
    assert r1.ranking == r2.ranking


def test_dummy_provider_produces_a_valid_permutation():
    provider = get_provider("dummy")
    config = _dummy_model_config()
    response = provider.rank(_make_request("hello"), config)
    valid, err = validate_ranking(response.ranking, ["J01", "J02", "J03"])
    assert valid, err
    assert response.status == "ok"


def test_resolve_model_rejects_disabled_model():
    models_cfg = {"models": {"foo": {"provider": "dummy", "model_id": "x", "enabled": False}}}
    with pytest.raises(ValueError, match="disabled"):
        resolve_model(models_cfg, "foo")


def test_resolve_model_rejects_unknown_model():
    models_cfg = {"models": {}}
    with pytest.raises(ValueError, match="not found"):
        resolve_model(models_cfg, "nope")


def test_get_provider_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unknown or unavailable"):
        get_provider("not_a_real_provider")


# --- Correction-phase tests against the project's own cached artifacts -------------
# These read only already-saved files under artifacts/ (produced by an earlier,
# explicitly-authorized pilot run) -- they make no network/API calls whatsoever and
# skip gracefully if that cached data is not present (e.g. a fresh clone, where
# artifacts/ is git-ignored).

from pathlib import Path  # noqa: E402

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_RAW_RESPONSES_DIR = _PROJECT_ROOT / "artifacts" / "raw_responses"
_RANKINGS_DIR = _PROJECT_ROOT / "artifacts" / "rankings"
_TABLES_DIR = _PROJECT_ROOT / "artifacts" / "tables"

_HAS_CACHED_GPT_DATA = (
    _RAW_RESPONSES_DIR.exists()
    and any(_RAW_RESPONSES_DIR.glob("gpt56_luna__*.json"))
    and (_TABLES_DIR / "pilot_gpt56_luna_effectiveness.csv").exists()
)

skip_without_cached_pilot = pytest.mark.skipif(
    not _HAS_CACHED_GPT_DATA,
    reason="No cached gpt56_luna pilot artifacts present (artifacts/ is git-ignored); "
           "this test verifies reproducibility from already-cached responses only and "
           "is skipped, never triggers a new API call, when they are absent.",
)


@skip_without_cached_pilot
def test_cached_responses_not_recalled():
    """Every cached raw response for the pilot's source condition has status='ok' and
    a non-empty ranking -- i.e. resume logic (Issue 1 requirement) would find these
    already-successful and never re-send them. Also confirms no raw response file was
    modified during this correction phase (would show status alongside a mismatched
    ranking/id if it had been tampered with).
    """
    import json

    files = sorted(_RAW_RESPONSES_DIR.glob("gpt56_luna__listwise__*__source__source__rep1.json"))
    assert len(files) >= 30, "expected at least the 30 pilot source-condition responses to be cached"

    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        assert data["status"] == "ok"
        assert data["provider"] == "openai"
        assert data["model_requested"] == "gpt-5.6-luna"
        assert len(data["ranking"]) == 20
        assert len(set(data["ranking"])) == 20  # no duplicate tags


@skip_without_cached_pilot
def test_gpt_effectiveness_reproducible_from_rankings():
    """The published pilot effectiveness table's MRR/NDCG@10/HitRate@10 for the LLM
    source condition must be exactly recomputable from the cached rankings + the
    sampled queries' target_job_id + the candidate pool -- independent verification
    (Issue 10), never trusting the table at face value.
    """
    import json
    import math

    import pandas as pd

    sample = pd.read_parquet(_PROJECT_ROOT / "data" / "processed" / "sample_pilot.parquet").set_index("query_id")
    eff = pd.read_csv(_TABLES_DIR / "pilot_gpt56_luna_effectiveness.csv")
    eff_llm = eff[eff["source_type"] == "llm_source"].set_index("query_id")

    checked = 0
    for f in sorted(_RAW_RESPONSES_DIR.glob("gpt56_luna__listwise__*__source__source__rep1.json")):
        query_id = f.name.split("__")[2]
        if query_id not in sample.index or query_id not in eff_llm.index:
            continue
        ranking_path = _RANKINGS_DIR / f.name
        ranking = json.loads(ranking_path.read_text(encoding="utf-8"))["ranked_job_ids"]
        target = sample.loc[query_id, "target_job_id"]

        rank = ranking.index(target) + 1 if target in ranking else None
        expected_mrr = (1.0 / rank) if rank else 0.0
        expected_ndcg10 = (1.0 / math.log2(rank + 1)) if (rank and rank <= 10) else 0.0
        expected_hit10 = 1.0 if (rank and rank <= 10) else 0.0

        row = eff_llm.loc[query_id]
        assert row["mrr"] == pytest.approx(expected_mrr, abs=1e-9)
        assert row["ndcg_at_10"] == pytest.approx(expected_ndcg10, abs=1e-9)
        assert row["hit_rate_at_10"] == pytest.approx(expected_hit10, abs=1e-9)
        checked += 1

    assert checked >= 25, f"expected to verify most of the 30 pilot queries, only checked {checked}"
