"""Tests for the generalized `RankingConstraint` (D34) against GPT-OSS 20B's REAL
tokenizer -- loaded via `mlx_lm` from the already-downloaded local HF snapshot (no
model WEIGHTS are loaded here, tokenizer only, so this stays fast).

This file exists specifically to prove the D34 generalization works for a THIRD,
independently-verified tokenizer with a DIFFERENT tag-token shape than Qwen3/Gemma 3
(D40): GPT-OSS tokenizes each job tag as exactly 2 tokens (`J` + one unique combined
2-digit token, e.g. `J01` -> [`J`, `01`]), not the 3-token `J`+digit+digit shape
Qwen3 and Gemma 3 both happen to share. The constraint code itself never assumed a
fixed tag length (`_build_tag_sequences` encodes each tag independently), so this
file is a check on that claim, not a special case.

GPT-OSS's EOS resolution (D40): unlike Gemma 3/mlx-vlm, `tokenizer.eos_token_ids`
ALREADY resolves to the full 3-token harmony stop-set
(`{200002 <|return|>, 200012 <|call|>, 199999 <|endoftext|>}`) automatically, via
mlx-lm's own TokenizerWrapper -- the same simple pattern already used for Qwen3, no
union workaround needed. These tests use `tok.eos_token_ids` directly, exactly as
`GptOssProvider` does.

`constrain_preamble=True` is GPT-OSS's ONLY configuration (D40) -- unlike Gemma
(where the False default is also exercised, since GemmaProvider itself only ever
uses True but Qwen3 needs the False default preserved), GptOssProvider always
passes `constrain_preamble=True`. The False-default regression test is still
included here for completeness (proving the shared module's default remains
correct for a third tokenizer too), but every other test in this file exercises the
constrained-preamble configuration, matching actual GptOssProvider usage.
"""

from __future__ import annotations

import pytest

mlx_lm = pytest.importorskip("mlx_lm", reason="mlx-lm not installed (optional 'mlx' extra)")

import mlx.core as mx  # noqa: E402

from jth_mr.llm.providers.mlx_constrained_decoding import (  # noqa: E402
    RankingConstraint,
    _build_tag_sequences,
)

MODEL_REPO = "mlx-community/gpt-oss-20b-MXFP4-Q8"
ALL_20_TAGS = [f"J{n:02d}" for n in range(1, 21)]


@pytest.fixture(scope="module")
def tok():
    from mlx_lm import load

    _model, tokenizer = load(MODEL_REPO)
    return tokenizer


def _make_constraint(tok_, tags: list[str], constrain_preamble: bool = True) -> RankingConstraint:
    """Mirrors GptOssProvider.rank() exactly: eos_token_ids=tok_.eos_token_ids
    (already-complete, no union needed -- see D40), constrain_preamble=True always
    (GptOssProvider's only configuration).
    """
    return RankingConstraint(
        tok_, tags, eos_token_ids=tok_.eos_token_ids, constrain_preamble=constrain_preamble
    )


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
    """GPT-OSS-specific: each tag is exactly 2 tokens (J + combined 2-digit token),
    not 3 (J + digit + digit) like Qwen3/Gemma 3 -- verified in
    test_gpt_oss_tag_tokenization_is_2_tokens below, encoded here directly via
    tok_.encode() rather than hardcoding token IDs.
    """
    tag_ids = tok_.encode(tag, add_special_tokens=False)
    for tid in tag_ids:
        tokens, _ = _feed(c, tokens, tid, vocab_size)
    return tokens


def _feed_separator(c, tok_, tokens: list[int], vocab_size: int):
    quote_id, comma_id = _id(tok_, '"'), _id(tok_, ",")
    tokens, _ = _feed(c, tokens, quote_id, vocab_size)
    tokens, _ = _feed(c, tokens, comma_id, vocab_size)
    tokens, mask = _feed(c, tokens, quote_id, vocab_size)
    return tokens, mask


def _feed_preamble(c, tok_, tokens: list[int], vocab_size: int):
    """Feed the exact frozen schema literal `{"ranking":["` (D36's _PREAMBLE_SEGMENTS,
    7 segments -- the last being the first tag's OPENING QUOTE), one real token at a
    time. Returns (new_tokens, mask_for_the_next_token).
    """
    mask = None
    for segment in ("{", '"', "ranking", '"', ":", "[", '"'):
        for tid in tok_.encode(segment, add_special_tokens=False):
            tokens, mask = _feed(c, tokens, tid, vocab_size)
    return tokens, mask


def _place_tags(c, tok_, tags: list[str], vocab_size: int, tokens: list[int] | None = None) -> list[int]:
    """Places tags starting from a fully-fed legal preamble (matching real
    GptOssProvider usage, where constrain_preamble=True is always active -- unlike
    the Gemma test file's _place_tags, which starts from an empty PREAMBLE since
    Gemma's other tests exercise constrain_preamble=False).
    """
    tokens = list(tokens) if tokens else []
    if not tokens:
        tokens, _ = _feed_preamble(c, tok_, tokens, vocab_size)
    for i, tag in enumerate(tags):
        if i > 0:
            tokens, _ = _feed_separator(c, tok_, tokens, vocab_size)
        tokens = _complete_tag(c, tok_, tag, vocab_size, tokens)
    return tokens


def _nineteen_placed(c, tok_, vocab_size):
    missing_tag = "J05"
    to_place = [t for t in ALL_20_TAGS if t != missing_tag]
    return _place_tags(c, tok_, to_place, vocab_size)


# --- Verified tokenizer facts (grounding for everything else in this file) ---------

def test_gpt_oss_tag_tokenization_is_2_tokens(tok):
    """Empirically verified (D40), NOT assumed: GPT-OSS's tokenizer produces a
    2-token J+combined-2-digit sequence per tag -- DIFFERENT from Qwen3/Gemma 3's
    3-token J+digit+digit shape. The constraint code does not depend on this exact
    length (_build_tag_sequences encodes each tag independently), but it is worth
    asserting as a documented, checked fact -- exactly the "do not assume tokenizer
    shape" discipline this task required.
    """
    seqs = _build_tag_sequences(tok, ALL_20_TAGS)
    assert all(len(s) == 2 for s in seqs.values()), (
        f"expected every tag to tokenize as exactly 2 tokens for GPT-OSS, got: "
        f"{ {t: len(s) for t, s in seqs.items() if len(s) != 2} }"
    )
    j_ids = {s[0] for s in seqs.values()}
    assert len(j_ids) == 1, "all tags should share the same first ('J') token for this tokenizer"
    second_ids = [s[1] for s in seqs.values()]
    assert len(set(second_ids)) == 20, "the second token must be unique per tag (verified prefix-free)"


def test_gpt_oss_eos_already_complete_no_union_needed(tok):
    """The key difference from Gemma 3 (D34): GPT-OSS's tok.eos_token_ids ALREADY
    resolves to the full harmony stop-set via mlx-lm's own TokenizerWrapper -- no
    Gemma-style union with a separate resolved-stopping-criteria attribute is
    needed or exists here.
    """
    resolved = set(tok.eos_token_ids) if not isinstance(tok.eos_token_ids, int) else {tok.eos_token_ids}
    assert resolved == {200002, 200012, 199999}, (
        f"expected GPT-OSS's harmony stop-set {{200002, 200012, 199999}}, got {resolved}"
    )


def test_constructor_verifies_structural_tokens(tok):
    _make_constraint(tok, ["J01"])  # must not raise


def test_build_tag_sequences_rejects_ambiguous_prefix_tags(tok):
    seqs_probe = tok.encode("J1", add_special_tokens=False), tok.encode("J10", add_special_tokens=False)
    if seqs_probe[0] != list(seqs_probe[1][: len(seqs_probe[0])]):
        pytest.skip("this tokenizer does not make 'J1' a token-level prefix of 'J10'; test not applicable")
    with pytest.raises(RuntimeError, match="prefix"):
        _build_tag_sequences(tok, ["J1", "J10"])


# --- D40: PREAMBLE constraint (empty-ranking / analysis-channel-leak regression) ---

def test_preamble_no_control_char_leak_before_ranking_key_pilot_regression(tok):
    """The actual GPT-OSS pilot finding (D40 addendum): with the pre-fix PREAMBLE
    grammar, whitespace tolerance was applied before EVERY segment uniformly,
    wrongly permitting a raw newline/tab between the "ranking" key's OPENING quote
    and the letters "ranking" -- and again between "ranking" and its CLOSING quote
    -- both positions are INSIDE an already-open JSON string, so a literal control
    character there produces invalid JSON (`json.loads` correctly rejected it as
    "Invalid control character"). Reproduced live in 2/90 real pilot responses
    (`q_8550`, `q_8860`) before this test existed; GPT-OSS's fully-open
    temp=1.0/top_p=1.0 sampling made this far more likely to surface than it ever
    did for Qwen3/Gemma 3's narrower sampling, but the underlying bug was in the
    SHARED module, not GPT-OSS-specific. Fixed via `no_leading_ws_at` on
    `_is_legal_literal_sequence_prefix`/`_complete`.
    """
    from jth_mr.llm.providers.mlx_constrained_decoding import (
        _is_legal_literal_sequence_prefix,
        _PREAMBLE_SEGMENTS,
        _PREAMBLE_NO_LEADING_WS_AT,
    )

    # whitespace right after the opening quote, before "ranking" begins -- illegal
    assert not _is_legal_literal_sequence_prefix(
        '{"\n\n', _PREAMBLE_SEGMENTS, trailing_whitespace_ok=False,
        no_leading_ws_at=_PREAMBLE_NO_LEADING_WS_AT,
    )
    # whitespace right after "ranking" ends, before its closing quote -- illegal
    assert not _is_legal_literal_sequence_prefix(
        '{"ranking\n\n', _PREAMBLE_SEGMENTS, trailing_whitespace_ok=False,
        no_leading_ws_at=_PREAMBLE_NO_LEADING_WS_AT,
    )
    # whitespace at genuinely-outside-string positions remains legal
    assert _is_legal_literal_sequence_prefix(
        '{  "ranking"  :  [', _PREAMBLE_SEGMENTS, trailing_whitespace_ok=False,
        no_leading_ws_at=_PREAMBLE_NO_LEADING_WS_AT,
    )


def test_preamble_constrained_rejects_control_char_after_ranking_quote_live(tok):
    """Same finding as above, exercised through the REAL RankingConstraint (not just
    the pure-Python helper) with a REAL newline token id from this tokenizer -- the
    logits mask itself, not just the string-matching helper, must reject it.
    """
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens, mask = _feed(c, [], _id(tok, "{"), vocab_size)
    tokens, mask = _feed(c, tokens, _id(tok, '"'), vocab_size)
    allowed = _allowed_ids(mask)
    for nid in _ids(tok, "\n"):
        assert nid not in allowed, (
            "a raw newline must not be legal immediately after the ranking key's "
            "opening quote (D40 pilot finding -- produces invalid JSON)"
        )
    # the correct next token ("ranking" tokenizes as a single whole-word token for
    # this tokenizer, verified directly rather than assumed) must remain legal
    ranking_ids = tok.encode("ranking", add_special_tokens=False)
    assert ranking_ids[0] in allowed

def test_preamble_unconstrained_by_default(tok):
    """Sanity check that the shared module's False default still behaves correctly
    for a third tokenizer (GptOssProvider itself never uses this configuration, but
    the default must remain correct/unaffected regardless of which provider added
    this test file).
    """
    c = _make_constraint(tok, ["J01"], constrain_preamble=False)
    vocab_size = _vocab_size(tok)
    logits = c(mx.array([], dtype=mx.int64), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for tid in tok.encode("<|channel|>", add_special_tokens=False):
        assert tid in allowed, "PREAMBLE must be fully unconstrained when constrain_preamble=False"


def test_preamble_constrained_blocks_analysis_channel_token(tok):
    """The actual GPT-OSS pre-integration finding (D40): with constrain_preamble=True,
    the harmony '<|channel|>' control token (which would open an analysis/CoT block)
    must be illegal as the very first token.
    """
    c = _make_constraint(tok, ALL_20_TAGS)  # constrain_preamble=True (GptOssProvider's only mode)
    vocab_size = _vocab_size(tok)
    logits = c(mx.array([], dtype=mx.int64), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for tid in tok.encode("<|channel|>", add_special_tokens=False):
        assert tid not in allowed, "'<|channel|>' (would open analysis/CoT) must be blocked"
    assert _id(tok, "{") in allowed, "the correct opening brace must remain legal"


def test_preamble_constrained_blocks_wrong_key_name(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens, mask = _feed(c, [], _id(tok, "{"), vocab_size)
    tokens, mask = _feed(c, tokens, _id(tok, '"'), vocab_size)
    allowed = _allowed_ids(mask)
    for tid in tok.encode("other", add_special_tokens=False)[:1]:
        assert tid not in allowed


def test_preamble_constrained_cannot_close_array_with_zero_tags(tok):
    """The actual GPT-OSS pre-integration finding (D40): unconstrained, the model
    sometimes emitted a completely empty {"ranking": []}. With constrain_preamble=True,
    ']' must be illegal immediately after the array's opening '[' -- only a quote
    (starting the first tag) is legal.
    """
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = []
    for segment in ("{", '"', "ranking", '"', ":", "["):
        for tid in tok.encode(segment, add_special_tokens=False):
            tokens, mask = _feed(c, tokens, tid, vocab_size)
    allowed = _allowed_ids(mask)
    assert _id(tok, "]") not in allowed, "the array must not be closeable with zero tags placed"
    assert _id(tok, '"') in allowed, "only the first tag's opening quote may be legal here"


def test_preamble_constrained_allows_legal_preamble_and_completes_ranking(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    assert c._phase == "PREAMBLE"
    tokens, _ = _feed_preamble(c, tok, [], vocab_size)
    tokens, _ = _feed(c, tokens, _id(tok, "J"), vocab_size)
    assert c._phase == "TAG", "the legal preamble must resume normal tag selection"
    d_id = tok.encode("01", add_special_tokens=False)
    assert len(d_id) == 1
    tokens, _ = _feed(c, tokens, d_id[0], vocab_size)
    assert c.completed == ["J01"]
    assert c._phase == "BETWEEN"


# --- Content constraints ---------------------------------------------------------

def test_cannot_produce_hallucinated_out_of_pool_id_j21(tok):
    # constrain_preamble=False here: this test isolates TAG-phase content
    # constraints and does not need to feed a full legal preamble first.
    c = _make_constraint(tok, ALL_20_TAGS, constrain_preamble=False)
    c.remaining = {"J20"}
    vocab_size = _vocab_size(tok)
    j_id = _id(tok, "J")
    d20_id = tok.encode("20", add_special_tokens=False)[0]
    d21_id = tok.encode("21", add_special_tokens=False)[0]

    logits = c(mx.array([j_id]), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    assert d21_id not in allowed
    assert allowed == {d20_id}


def test_cannot_produce_duplicated_id(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    j_id = _id(tok, "J")
    d01_id = tok.encode("01", add_special_tokens=False)[0]
    d02_id = tok.encode("02", add_special_tokens=False)[0]

    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    assert c.remaining == {"J02"}
    assert c.completed == ["J01"]

    tokens, mask_j = _feed_separator(c, tok, tokens, vocab_size)
    assert j_id in _allowed_ids(mask_j)

    tokens, mask_d = _feed(c, tokens, j_id, vocab_size)
    allowed = _allowed_ids(mask_d)
    assert d01_id not in allowed
    assert allowed == {d02_id}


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
    for eos_id in tok.eos_token_ids:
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
    for eos_id in tok.eos_token_ids:
        assert eos_id not in allowed


# --- Escape-shape regressions (the classes of failure D30/D34 guard against) -------

def test_close_paren_impossible_between_tags(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    for tid in tok.encode(")", add_special_tokens=False):
        assert tid not in _allowed_ids(logits)


def test_channel_token_impossible_between_tags(tok):
    """GPT-OSS-specific escape-shape regression: the harmony '<|channel|>' control
    token (which could otherwise let the model open a spurious new message/channel
    mid-array) must be impossible between tags, exactly as '<think>' is for Qwen3.
    """
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for tid in tok.encode("<|channel|>", add_special_tokens=False):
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
    for eos_id in tok.eos_token_ids:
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
    j_id = _id(tok, "J")

    import random
    random.seed(0)
    raw = mx.array([[random.uniform(-5, 5) for _ in range(vocab_size)]])

    tokens, _ = _feed_preamble(c, tok, [], vocab_size)
    # Append j_id and call c() exactly once with `raw` logits on THIS call (the one
    # that newly presents j_id as the last token) -- calling c() an extra time on an
    # unchanged token list would incorrectly re-process the same "last token" as if
    # freshly generated, corrupting _tag_progress. Mirrors the Gemma/Qwen test
    # pattern of calling c() exactly once per newly-appended token.
    tokens = tokens + [j_id]
    masked = c(mx.array(tokens), raw)
    allowed = _allowed_ids(masked)
    assert len(allowed) >= 1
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
