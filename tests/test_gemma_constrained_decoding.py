"""Tests for the generalized `RankingConstraint` (D34) against Gemma 3's REAL
tokenizer -- loaded via `mlx-vlm` from the already-downloaded local HF snapshot (no
model WEIGHTS are loaded here, tokenizer/processor only, so this stays fast).

This file exists specifically to prove the D34 generalization (per-tag token
sequences via `_build_tag_sequences`, explicit `eos_token_ids` parameter) works for a
SECOND, independently-verified tokenizer, not just Qwen3's -- mirroring
`tests/test_mlx_constrained_decoding.py`'s structure and pilot-failure-regression
tests (adapted here to be about the general escape shapes those tests guard against --
premature closure, `)`, `<think>`, a second `{`, lowercase tags, prose -- rather than
a specific Qwen3 incident, since no equivalent Gemma incident has (yet) occurred).

Gemma's own EOS resolution differs from Qwen3's (D34): `tokenizer.eos_token_ids`
alone reports only `{106}` (`<end_of_turn>`), but `mlx-vlm`'s actual generation loop
stops on the union with `model.config.eos_token_id`, `{1, 106}`, exposed at
`tokenizer.stopping_criteria.eos_token_ids` after `load()`. These tests use THAT
field, exactly as `GemmaProvider` does, not `tokenizer.eos_token_ids` alone.
"""

from __future__ import annotations

import pytest

mlx_vlm = pytest.importorskip("mlx_vlm", reason="mlx-vlm not installed (optional 'gemma' extra)")

import mlx.core as mx  # noqa: E402

from jth_mr.llm.providers.mlx_constrained_decoding import (  # noqa: E402
    RankingConstraint,
    _build_tag_sequences,
)

MODEL_REPO = "mlx-community/gemma-3-12b-it-4bit"
ALL_20_TAGS = [f"J{n:02d}" for n in range(1, 21)]


@pytest.fixture(scope="module")
def tok():
    from mlx_vlm import load

    _model, processor = load(MODEL_REPO)
    return processor.tokenizer if hasattr(processor, "tokenizer") else processor


def _make_constraint(tok_, tags: list[str]) -> RankingConstraint:
    """Mirrors GemmaProvider.rank() exactly: eos_token_ids comes from mlx-vlm's own
    resolved runtime stop-set (tokenizer.stopping_criteria.eos_token_ids), not
    tok.eos_token_ids alone (which would be missing token 1 -- see D34).
    """
    return RankingConstraint(tok_, tags, eos_token_ids=tok_.stopping_criteria.eos_token_ids)


def _id(tok_, text: str) -> int:
    encoded = tok_.encode(text, add_special_tokens=False)
    assert len(encoded) == 1, f"{text!r} is not a single token for this tokenizer: {encoded}"
    return encoded[0]


def _ids(tok_, text: str) -> list[int]:
    return tok_.encode(text, add_special_tokens=False)


def _zeros_logits(vocab_size: int):
    return mx.zeros((1, vocab_size))


def _vocab_size(tok_) -> int:
    return max(tok_.get_vocab().values()) + 1


def _allowed_ids(masked_logits) -> set[int]:
    arr = masked_logits[0]
    return {i for i in range(arr.shape[0]) if float(arr[i]) > -1e8}


def _feed(c, tokens: list[int], token_id: int, vocab_size: int):
    tokens = tokens + [token_id]
    return tokens, c(mx.array(tokens), _zeros_logits(vocab_size))


def _complete_tag(c, tok_, tag: str, vocab_size: int, tokens: list[int]) -> list[int]:
    j_id, d1_id, d2_id = _id(tok_, "J"), _id(tok_, tag[1]), _id(tok_, tag[2])
    tokens, _ = _feed(c, tokens, j_id, vocab_size)
    tokens, _ = _feed(c, tokens, d1_id, vocab_size)
    tokens, _ = _feed(c, tokens, d2_id, vocab_size)
    return tokens


def _feed_separator(c, tok_, tokens: list[int], vocab_size: int):
    quote_id, comma_id = _id(tok_, '"'), _id(tok_, ",")
    tokens, _ = _feed(c, tokens, quote_id, vocab_size)
    tokens, _ = _feed(c, tokens, comma_id, vocab_size)
    tokens, mask = _feed(c, tokens, quote_id, vocab_size)
    return tokens, mask


def _place_tags(c, tok_, tags: list[str], vocab_size: int, tokens: list[int] | None = None) -> list[int]:
    tokens = list(tokens) if tokens else []
    for i, tag in enumerate(tags):
        if i > 0:
            tokens, _ = _feed_separator(c, tok_, tokens, vocab_size)
        tokens = _complete_tag(c, tok_, tag, vocab_size, tokens)
    return tokens


def _nineteen_placed(c, tok_, vocab_size):
    missing_tag = "J05"
    to_place = [t for t in ALL_20_TAGS if t != missing_tag]
    return _place_tags(c, tok_, to_place, vocab_size)


def _make_preamble_constrained_constraint(tok_, tags: list[str]) -> RankingConstraint:
    """D36: constrain_preamble=True, matching GemmaProvider's actual usage exactly
    (unlike `_make_constraint`, used by every other test in this file, which leaves
    it at the False default to test TAG/BETWEEN/CLOSING in isolation without needing
    a realistic preamble first).
    """
    return RankingConstraint(
        tok_, tags, eos_token_ids=tok_.stopping_criteria.eos_token_ids, constrain_preamble=True
    )


def _feed_preamble(c, tok_, tokens: list[int], vocab_size: int):
    """Feed the exact frozen schema literal `{"ranking":["` (D36's _PREAMBLE_SEGMENTS,
    7 segments -- the last being the first tag's OPENING QUOTE), one real token at a
    time, encoding each segment independently so this works regardless of exactly how
    many tokens Gemma's tokenizer splits "ranking" into. Returns (new_tokens,
    mask_for_the_next_token) -- the mask after the last fed token, i.e. the one
    governing the first tag's first content token (e.g. "J").
    """
    mask = None
    for segment in ("{", '"', "ranking", '"', ":", "[", '"'):
        for tid in tok_.encode(segment, add_special_tokens=False):
            tokens, mask = _feed(c, tokens, tid, vocab_size)
    return tokens, mask


# --- D36: opt-in PREAMBLE constraint (markdown-code-fence regression) --------------

def test_preamble_unconstrained_by_default(tok):
    """The default (constrain_preamble=False, Qwen3's setting) must leave the
    PREAMBLE phase fully open -- a backtick (start of a markdown code fence) must be
    legal at the very first step. This is the key regression-safety test proving the
    D36 addition cannot affect any provider that does not opt in.
    """
    c = _make_constraint(tok, ["J01"])  # default: constrain_preamble=False
    vocab_size = _vocab_size(tok)
    logits = c(mx.array([], dtype=mx.int64), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for tid in tok.encode("`", add_special_tokens=False):
        assert tid in allowed, "PREAMBLE must be fully unconstrained when constrain_preamble=False"


def test_preamble_constrained_blocks_markdown_code_fence(tok):
    """The actual Gemma 3 micro-test finding: with constrain_preamble=True, a
    backtick must be illegal as the very first token (blocking ```json fences).
    """
    c = _make_preamble_constrained_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    logits = c(mx.array([], dtype=mx.int64), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for tid in tok.encode("`", add_special_tokens=False):
        assert tid not in allowed, "'`' (markdown code fence) must be blocked when constrain_preamble=True"
    assert _id(tok, "{") in allowed, "the correct opening brace must remain legal"


def test_preamble_constrained_blocks_wrong_key_name(tok):
    c = _make_preamble_constrained_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens, mask = _feed(c, [], _id(tok, "{"), vocab_size)
    tokens, mask = _feed(c, tokens, _id(tok, '"'), vocab_size)
    allowed = _allowed_ids(mask)
    # only the correct next letter(s) of "ranking" may follow -- a wrong key's first
    # token (e.g. "other") must not be legal here.
    for tid in tok.encode("other", add_special_tokens=False)[:1]:
        assert tid not in allowed


def test_preamble_constrained_no_whitespace_after_opening_quote(tok):
    """String-boundary rule (same class as the BETWEEN/CLOSING fix, D30): once the
    literal preamble completes with the tag's opening quote, NO whitespace may
    follow -- only the first token of a remaining tag's sequence is legal.
    """
    c = _make_preamble_constrained_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens, mask = _feed_preamble(c, tok, [], vocab_size)
    allowed = _allowed_ids(mask)
    for nid in _ids(tok, "\n"):
        assert nid not in allowed, "no whitespace may follow the tag's opening quote"
    assert _id(tok, "J") in allowed


def test_preamble_constrained_allows_legal_preamble_and_completes_ranking(tok):
    c = _make_preamble_constrained_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    assert c._phase == "PREAMBLE"
    tokens, _ = _feed_preamble(c, tok, [], vocab_size)
    tokens, _ = _feed(c, tokens, _id(tok, "J"), vocab_size)
    assert c._phase == "TAG", "the legal preamble must resume normal tag selection"
    # finish placing the first tag (J01)
    d1_id, d2_id = _id(tok, "0"), _id(tok, "1")
    tokens, _ = _feed(c, tokens, d1_id, vocab_size)
    tokens, _ = _feed(c, tokens, d2_id, vocab_size)
    assert c.completed == ["J01"]
    assert c._phase == "BETWEEN"


# --- Verified tokenizer facts (grounding for everything else in this file) ---------

def test_gemma_tag_tokenization_matches_expected_3_token_shape(tok):
    """Empirically verified (D34), not assumed: Gemma's tokenizer also produces a
    3-token J+digit+digit sequence per tag -- the constraint code itself does not
    depend on this, but it is worth asserting as a documented, checked fact.
    """
    seqs = _build_tag_sequences(tok, ALL_20_TAGS)
    assert all(len(s) == 3 for s in seqs.values())
    j_ids = {s[0] for s in seqs.values()}
    assert len(j_ids) == 1, "all tags should share the same first ('J') token for this tokenizer"


def test_gemma_eos_resolution_differs_from_bare_tokenizer_eos(tok):
    """The actual regression this file exists to guard: tok.eos_token_ids alone is
    NOT the correct EOS set for Gemma/mlx-vlm -- using it instead of
    tokenizer.stopping_criteria.eos_token_ids would silently under-constrain
    generation (D34).
    """
    bare = set(tok.eos_token_ids) if not isinstance(tok.eos_token_ids, int) else {tok.eos_token_ids}
    resolved = set(tok.stopping_criteria.eos_token_ids)
    assert bare != resolved or len(resolved) > len(bare) or 1 in resolved
    assert resolved == {1, 106}, f"expected the resolved EOS set to be {{1, 106}}, got {resolved}"


def test_constructor_verifies_structural_tokens(tok):
    _make_constraint(tok, ["J01"])  # must not raise


def test_build_tag_sequences_rejects_ambiguous_prefix_tags(tok):
    seqs_probe = tok.encode("J1", add_special_tokens=False), tok.encode("J10", add_special_tokens=False)
    if seqs_probe[0] != list(seqs_probe[1][: len(seqs_probe[0])]):
        pytest.skip("this tokenizer does not make 'J1' a token-level prefix of 'J10'; test not applicable")
    with pytest.raises(RuntimeError, match="prefix"):
        _build_tag_sequences(tok, ["J1", "J10"])


# --- Content constraints ---------------------------------------------------------

def test_cannot_produce_hallucinated_out_of_pool_id_j21(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    c.remaining = {"J20"}
    vocab_size = _vocab_size(tok)
    j_id, d2_id, d0_id, d1_id = _id(tok, "J"), _id(tok, "2"), _id(tok, "0"), _id(tok, "1")

    logits = c(mx.array([j_id]), _zeros_logits(vocab_size))
    assert _allowed_ids(logits) == {d2_id}

    logits2 = c(mx.array([j_id, d2_id]), _zeros_logits(vocab_size))
    allowed_d2 = _allowed_ids(logits2)
    assert d1_id not in allowed_d2
    assert allowed_d2 == {d0_id}


def test_cannot_produce_duplicated_id(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    j_id, d0_id, d1_id, d2_id = _id(tok, "J"), _id(tok, "0"), _id(tok, "1"), _id(tok, "2")

    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    assert c.remaining == {"J02"}
    assert c.completed == ["J01"]

    tokens, mask_j = _feed_separator(c, tok, tokens, vocab_size)
    assert j_id in _allowed_ids(mask_j)

    tokens, mask_d1 = _feed(c, tokens, j_id, vocab_size)
    assert _allowed_ids(mask_d1) == {d0_id}
    tokens, mask_d2 = _feed(c, tokens, d0_id, vocab_size)
    allowed = _allowed_ids(mask_d2)
    assert d1_id not in allowed
    assert allowed == {d2_id}


# --- Termination constraints while tags remain (BETWEEN phase) ---------------------

def test_cannot_close_array_with_bracket_while_tags_remain(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    assert _id(tok, "]") not in _allowed_ids(logits)


def test_cannot_close_object_with_brace_while_tags_remain(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    assert _id(tok, "}") not in _allowed_ids(logits)


def test_cannot_emit_eos_while_tags_remain(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for eos_id in tok.stopping_criteria.eos_token_ids:
        assert eos_id not in allowed, f"EOS token {eos_id} must be blocked while tags remain"


def test_cannot_escape_with_one_tag_remaining(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    assert c.remaining == {"J05"}
    assert c._phase == "BETWEEN"

    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    assert _id(tok, "}") not in allowed
    assert _id(tok, "]") not in allowed
    for eos_id in tok.stopping_criteria.eos_token_ids:
        assert eos_id not in allowed


# --- Escape-shape regressions (the classes of failure D30/D34 guard against) -------

def test_close_paren_impossible_between_tags(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    for tid in tok.encode(")", add_special_tokens=False):
        assert tid not in _allowed_ids(logits)


def test_think_close_tag_impossible_between_tags(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for tid in tok.encode("</think>", add_special_tokens=False):
        assert tid not in allowed
    for tid in tok.encode("<", add_special_tokens=False):
        assert tid not in allowed


def test_second_json_object_impossible_between_tags(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    assert _id(tok, "{") not in _allowed_ids(logits)


def test_lowercase_tag_impossible_between_tags(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for tid in tok.encode("j", add_special_tokens=False):
        assert tid not in allowed


def test_prose_impossible_between_tags(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for word in ("The", "Here", "Note", "is"):
        for tid in tok.encode(word, add_special_tokens=False):
            assert tid not in allowed


# --- CLOSING phase (after the last tag) --------------------------------------------

def test_closing_phase_entered_only_once_all_20_tags_placed(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    assert c._phase == "PREAMBLE"
    _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    assert c._phase == "CLOSING"
    assert c.completed_all_tags()
    assert c.all_tags_emitted_exactly_once()


def test_no_whitespace_tolerated_before_closing_quote(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for nid in _ids(tok, "\n"):
        assert nid not in allowed
    assert _id(tok, '"') in allowed


def test_eos_legal_only_after_full_closure(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    tokens, _ = _feed(c, tokens, _id(tok, '"'), vocab_size)
    tokens, _ = _feed(c, tokens, _id(tok, "]"), vocab_size)
    tokens, mask = _feed(c, tokens, _id(tok, "}"), vocab_size)
    allowed = _allowed_ids(mask)
    for eos_id in tok.stopping_criteria.eos_token_ids:
        assert eos_id in allowed
    assert c.response_closed_legally() is True


def test_unbounded_whitespace_stall_is_impossible(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    tokens, _ = _feed(c, tokens, _id(tok, '"'), vocab_size)
    space_id = _id(tok, " ")

    mask = None
    for _ in range(c._MAX_TRAILING_WHITESPACE + 5):
        tokens, mask = _feed(c, tokens, space_id, vocab_size)
    allowed = _allowed_ids(mask)
    assert space_id not in allowed
    assert _id(tok, "]") in allowed


# --- Semantic-preference preservation -----------------------------------------------

def test_legal_tag_logits_are_unmodified_relative_to_each_other(tok):
    expected = ["J01", "J02", "J03"]
    c = _make_constraint(tok, expected)
    vocab_size = _vocab_size(tok)
    j_id, d0_id = _id(tok, "J"), _id(tok, "0")

    import random
    random.seed(0)
    raw = mx.array([[random.uniform(-5, 5) for _ in range(vocab_size)]])

    c(mx.array([j_id]), _zeros_logits(vocab_size))
    masked = c(mx.array([j_id, d0_id]), raw)
    allowed = _allowed_ids(masked)
    assert len(allowed) > 1
    for idx in allowed:
        assert float(masked[0, idx]) == pytest.approx(float(raw[0, idx]))


def test_legal_closing_tokens_logits_are_unmodified_relative_to_each_other(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)

    import random
    random.seed(1)
    raw = mx.array([[random.uniform(-5, 5) for _ in range(vocab_size)]])

    masked = c(mx.array(tokens), raw)
    allowed = _allowed_ids(masked)
    assert len(allowed) > 1
    for idx in allowed:
        assert float(masked[0, idx]) == pytest.approx(float(raw[0, idx]))
