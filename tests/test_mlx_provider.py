"""Tests for the MLX provider's seed schedule (D27) and sampling configuration (D26).

Does NOT load the actual 8GB Qwen3 model (too slow/heavy for a unit test and not
available in every environment) -- only the pure, fast logic: seed derivation and the
documented sampling constant. Skips gracefully if `mlx`/`mlx-lm` are not installed.
"""

from __future__ import annotations

import pytest

mlx_lm = pytest.importorskip("mlx_lm", reason="mlx-lm not installed (optional 'mlx' extra)")

from jth_mr.llm.providers.mlx_provider import QWEN3_NON_THINKING_SAMPLING, MLXProvider  # noqa: E402
from jth_mr.utils.seeds import derive_seed  # noqa: E402


@pytest.fixture
def provider() -> MLXProvider:
    return MLXProvider()


def test_qwen3_sampling_matches_documented_non_thinking_recipe():
    """D26: temp=0.7, top_p=0.8, top_k=20, min_p=0 -- the official Qwen3 non-thinking
    recommendation, not copied from gpt-5.6-luna.
    """
    assert QWEN3_NON_THINKING_SAMPLING == {"temp": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}


def test_seed_is_deterministic_for_same_request_id(provider):
    request_id = "qwen3_14b_mlx_4bit__listwise__q_10036__source__source__rep1"
    seed_a = derive_seed(provider._base_seed, "mlx_generation", request_id)
    seed_b = derive_seed(provider._base_seed, "mlx_generation", request_id)
    assert seed_a == seed_b


def test_seed_differs_across_replicates(provider):
    """D27: exact-repeat replicates must NOT share a seed -- otherwise RBO=1.0 would
    be forced by construction rather than measured.
    """
    base = "qwen3_14b_mlx_4bit__listwise__q_10036__source__source__rep{}"
    seeds = {
        derive_seed(provider._base_seed, "mlx_generation", base.format(r))
        for r in (1, 2, 3)
    }
    assert len(seeds) == 3, "all three replicate seeds must be distinct"


def test_seed_differs_across_queries(provider):
    seed_a = derive_seed(provider._base_seed, "mlx_generation",
                          "qwen3_14b_mlx_4bit__listwise__q_10036__source__source__rep1")
    seed_b = derive_seed(provider._base_seed, "mlx_generation",
                          "qwen3_14b_mlx_4bit__listwise__q_99999__source__source__rep1")
    assert seed_a != seed_b


def test_seed_differs_across_conditions(provider):
    seed_source = derive_seed(provider._base_seed, "mlx_generation",
                               "qwen3_14b_mlx_4bit__listwise__q_10036__source__source__rep1")
    seed_mr = derive_seed(provider._base_seed, "mlx_generation",
                           "qwen3_14b_mlx_4bit__listwise__q_10036__MR_JOB_ORDER__seed101__rep1")
    assert seed_source != seed_mr


def test_seed_never_depends_on_model_output(provider):
    """The seed is a pure function of (base_seed, request_id) -- calling the
    derivation twice, with no model involved at all, must be stable (re-asserts
    test_seed_is_deterministic_for_same_request_id from a different angle: no hidden
    global state, e.g. a counter, influences it).
    """
    request_id = "qwen3_14b_mlx_4bit__listwise__q_10036__source__source__rep2"
    seeds = [derive_seed(provider._base_seed, "mlx_generation", request_id) for _ in range(5)]
    assert len(set(seeds)) == 1


def test_provider_requires_enable_thinking_support(provider):
    """If a tokenizer's apply_chat_template rejects enable_thinking, the provider must
    raise rather than silently generate in an unverified (possibly thinking-enabled)
    mode (D26).
    """
    class _FakeTokenizer:
        def apply_chat_template(self, *args, **kwargs):  # no enable_thinking support
            raise TypeError("unexpected keyword argument 'enable_thinking'")

    class _FakeModel:
        pass

    provider._cache["fake-model-id"] = (_FakeModel(), _FakeTokenizer())

    from jth_mr.llm.base import ModelConfig
    from jth_mr.llm.schemas import RankingRequest

    model_config = ModelConfig(
        key="fake", provider="mlx", model_id="fake-model-id", reasoning_effort=None,
        temperature=None, max_output_tokens=64, use_structured_outputs=False,
        disable_server_side_storage=True, pricing_usd_per_million_tokens={}, extra={},
    )
    request = RankingRequest(
        request_id="fake__listwise__q1__source__source__rep1", instruction_id="instruction_a",
        candidate_fields={}, jobs=[], rendered_prompt="rank these jobs",
        expected_tags=["J01"], prompt_hash="deadbeef", prompt_template_version="v1",
    )

    with pytest.raises(RuntimeError, match="enable_thinking"):
        provider.rank(request, model_config)


def test_get_model_is_thread_safe_and_loads_exactly_once(provider):
    """Regression test: concurrent rank() calls (as scripts/08/10's ThreadPoolExecutor
    issues) must not each independently call the loader -- observed in practice as the
    real 8GB model being loaded 4x simultaneously before this fix's double-checked
    locking was added.
    """
    import threading
    import time as _time

    load_calls = []
    load_lock = threading.Lock()

    def fake_slow_load(model_id):
        with load_lock:
            load_calls.append(model_id)
        _time.sleep(0.05)  # simulate a slow load so concurrent callers actually overlap
        return (f"model-object-for-{model_id}", f"tokenizer-object-for-{model_id}")

    provider._load = fake_slow_load

    results = []
    threads = [threading.Thread(target=lambda: results.append(provider._get_model("fake-id")))
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(load_calls) == 1, f"loader was called {len(load_calls)} times, expected exactly 1"
    assert all(r == results[0] for r in results), "all callers must receive the same cached model object"
