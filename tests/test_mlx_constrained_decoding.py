"""Tests for the RankingConstraint logits-masking decoder (D30 v3-corrected, Qwen3
output-validity investigation).

Uses the REAL installed Qwen3-14B-4bit tokenizer (loaded from the already-downloaded
local HF snapshot -- no model WEIGHTS are loaded, so this stays fast). Exercises
`RankingConstraint.__call__` directly against synthetic token sequences fed ONE REAL
GENERATION STEP AT A TIME (never re-processing the same token position twice, which
would double-accumulate the stateful `tail_text` the BETWEEN/CLOSING phases track --
exactly mirroring how `mlx_lm.generate_step` actually calls a `logits_processors`
callable) and zero (or random, for the logit-preservation tests) logits.

History: v1 masked only `]`-containing tokens while tags remained; a `}`-escape
falsified it. v2 masked `]`/`}`/EOS uniformly while tags remained, but the pilot then
showed a real response (query q_5294) place 19 of 20 tags, then -- BETWEEN tag
placements, with one tag (J05) still pending -- freely emit `)`, `</think>`, and a
second `{...}` block, since v2 only forbade closing characters there, nothing else. A
first v3 draft targeted the wrong location (AFTER all 20 tags, not between them); a
second v3 draft targeted the right location but used the wrong grammar (`,` then `"`,
omitting the CLOSING quote of the tag just completed, which must come before the
comma). Both passed their own unit tests and were still wrong, caught only by
replaying the real generated token stream through live `generate_step` (not by
re-encoding the final text, which can silently diverge from the true per-step
tokenization). The corrected v3 (tested here) adds a BETWEEN phase enforcing the
mandatory `"` + `,` + `"` array separator (closing quote, comma, opening quote --
and only then `"J"`) between every pair of tags, in addition to the CLOSING phase
after the last one. `test_pilot_failure_regression_*` below reproduce the exact
escape at the correct location (between tag 19 and 20, not after tag 20) and must
never silently disappear from the suite.
"""

from __future__ import annotations

from pathlib import Path

import pytest

mlx_lm = pytest.importorskip("mlx_lm", reason="mlx-lm not installed (optional 'mlx' extra)")

import mlx.core as mx  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from mlx_lm.tokenizer_utils import load as load_tokenizer  # noqa: E402

from jth_mr.llm.providers.mlx_constrained_decoding import (  # noqa: E402
    RankingConstraint,
    _build_tag_sequences,
)

MODEL_REPO = "mlx-community/Qwen3-14B-4bit"
ALL_20_TAGS = [f"J{n:02d}" for n in range(1, 21)]


@pytest.fixture(scope="module")
def tok():
    snapshot_dir = snapshot_download(MODEL_REPO)
    return load_tokenizer(Path(snapshot_dir))


def _make_constraint(tok_, tags: list[str]) -> RankingConstraint:
    """D34: eos_token_ids is now a required, explicit constructor argument (the
    constraint no longer reads tok.eos_token_ids itself -- see
    mlx_constrained_decoding.py "Generalization"). Qwen3's tokenizer.eos_token_ids
    remains the correct source for these Qwen3-tokenizer tests.
    """
    return RankingConstraint(tok_, tags, eos_token_ids=tok_.eos_token_ids)


def _id(tok_, text: str) -> int:
    encoded = tok_.encode(text, add_special_tokens=False)
    assert len(encoded) == 1, f"{text!r} is not a single token for this tokenizer: {encoded}"
    return encoded[0]


def _ids(tok_, text: str) -> list[int]:
    """Like _id but does not require a single token -- for multi-token strings."""
    return tok_.encode(text, add_special_tokens=False)


def _zeros_logits(vocab_size: int):
    return mx.zeros((1, vocab_size))


def _vocab_size(tok_) -> int:
    return max(tok_.get_vocab().values()) + 1


def _allowed_ids(masked_logits) -> set[int]:
    """Indices where the mask did not apply -1e9 (i.e. still ~= the original value)."""
    arr = masked_logits[0]
    return {i for i in range(arr.shape[0]) if float(arr[i]) > -1e8}


def _feed(c, tokens: list[int], token_id: int, vocab_size: int):
    """Append `token_id` (one real generation step) and return (new_tokens, mask_for_
    the_NEXT_token). Never call `c()` twice for the same trailing token -- that would
    double-accumulate the BETWEEN/CLOSING phases' `tail_text`, which real generation
    (one `logits_processors` call per emitted token) never does.
    """
    tokens = tokens + [token_id]
    return tokens, c(mx.array(tokens), _zeros_logits(vocab_size))


def _complete_tag(c, tok_, tag: str, vocab_size: int, tokens: list[int]) -> list[int]:
    """Feed the 3 tokens of `tag` (J, digit, digit), one real step at a time. The
    TAG -> BETWEEN/CLOSING transition (removes the tag from `remaining`, appends
    to `completed`, and -- for the last tag -- enters CLOSING) happens as a side
    effect of the final digit step, once `_tag_progress` exactly matches the tag's
    full token sequence.
    """
    j_id, d1_id, d2_id = _id(tok_, "J"), _id(tok_, tag[1]), _id(tok_, tag[2])
    tokens, _ = _feed(c, tokens, j_id, vocab_size)
    tokens, _ = _feed(c, tokens, d1_id, vocab_size)
    tokens, _ = _feed(c, tokens, d2_id, vocab_size)
    return tokens


def _feed_separator(c, tok_, tokens: list[int], vocab_size: int):
    """Feed the mandatory '"' + ',' + '"' separator (closing quote of the tag just
    completed, comma, opening quote of the next tag) as three bare single-char
    tokens, one real generation step at a time. Returns (new_tokens, mask_for_the_
    NEXT_token) -- callers must use that returned mask directly rather than calling
    `c()` again with the same trailing token, which would double-accumulate
    `tail_text`.
    """
    quote_id, comma_id = _id(tok_, '"'), _id(tok_, ",")
    tokens, _ = _feed(c, tokens, quote_id, vocab_size)
    tokens, _ = _feed(c, tokens, comma_id, vocab_size)
    tokens, mask = _feed(c, tokens, quote_id, vocab_size)
    return tokens, mask


def _place_tags(c, tok_, tags: list[str], vocab_size: int, tokens: list[int] | None = None) -> list[int]:
    """Realistically place `tags` in order, feeding the mandatory separator between
    tags -- required because the v3 BETWEEN phase only makes 'J' legal once that
    separator is complete.
    """
    tokens = list(tokens) if tokens else []
    for i, tag in enumerate(tags):
        if i > 0:
            tokens, _ = _feed_separator(c, tok_, tokens, vocab_size)
        tokens = _complete_tag(c, tok_, tag, vocab_size, tokens)
    return tokens


# --- Basic construction / tokenization-assumption checks -----------------------------

def test_build_tag_sequences_accepts_valid_tags(tok):
    seqs = _build_tag_sequences(tok, ["J01", "J20", "J09"])
    assert seqs["J01"] == (41, 15, 16)  # 'J', '0', '1' -- verified stable token ids
    assert all(len(s) == 3 for s in seqs.values())


def test_build_tag_sequences_rejects_ambiguous_prefix_tags(tok):
    """D34 generalization: the failure mode is no longer 'not exactly J+digit+digit'
    (that assumption itself is gone) but 'not prefix-free for this tokenizer' -- here
    'J1' -> [41, 16] is a genuine token-level prefix of 'J10' -> [41, 16, 15], which
    would make tag-boundary detection ambiguous.
    """
    with pytest.raises(RuntimeError, match="prefix"):
        _build_tag_sequences(tok, ["J1", "J10"])


def test_constructor_verifies_structural_tokens(tok):
    _make_constraint(tok, ["J01"])  # must not raise: '"', ']', '}', ',' are single tokens


# --- Content constraints: cannot hallucinate / duplicate / exceed 20 -----------------

def test_cannot_produce_hallucinated_out_of_pool_id_j21(tok):
    """Reproduces the smoke-test hallucination case (q_10245/MR_JOB_ORDER/seed303:
    J06 omitted, 'J21' hallucinated in its place). With only J20 remaining, the model
    must not be able to spell J21. (Direct `remaining` injection is safe here: the
    digit-selection masks read `self.remaining` directly, independent of phase.)
    """
    c = _make_constraint(tok, ALL_20_TAGS)
    c.remaining = {"J20"}  # simulate: 19 of 20 already placed, only J20 left
    vocab_size = _vocab_size(tok)
    j_id, d2_id, d0_id, d1_id = _id(tok, "J"), _id(tok, "2"), _id(tok, "0"), _id(tok, "1")

    logits = c(mx.array([j_id]), _zeros_logits(vocab_size))
    assert _allowed_ids(logits) == {d2_id}, "only first digit '2' (J20) may be sampled, not '1' (J21)"

    logits2 = c(mx.array([j_id, d2_id]), _zeros_logits(vocab_size))
    allowed_d2 = _allowed_ids(logits2)
    assert d1_id not in allowed_d2, "must forbid the second digit that would spell J21"
    assert allowed_d2 == {d0_id}


def test_cannot_produce_duplicated_id(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    j_id, d0_id, d1_id, d2_id = _id(tok, "J"), _id(tok, "0"), _id(tok, "1"), _id(tok, "2")

    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    assert c.remaining == {"J02"}
    assert c.completed == ["J01"]

    tokens, mask_j = _feed_separator(c, tok, tokens, vocab_size)
    assert j_id in _allowed_ids(mask_j), "'J' must be legal once the separator is complete"

    tokens, mask_d1 = _feed(c, tokens, j_id, vocab_size)
    assert _allowed_ids(mask_d1) == {d0_id}
    tokens, mask_d2 = _feed(c, tokens, d0_id, vocab_size)
    allowed = _allowed_ids(mask_d2)
    assert d1_id not in allowed, "must not be able to re-select J01's second digit"
    assert allowed == {d2_id}


# --- BETWEEN phase: the mandatory array separator, and ONLY that, between tags ------

def test_v3_between_phase_entered_after_first_tag_when_more_remain(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    assert c._phase == "PREAMBLE"
    _place_tags(c, tok, ["J01"], vocab_size)
    assert c._phase == "BETWEEN"
    assert c.remaining == {"J02"}


def test_v3_only_quote_or_whitespace_legal_immediately_after_a_tag(tok):
    """Right when BETWEEN begins (tail_text=""), only tokens consistent with
    eventually producing the closing quote (then ',' then '\"') are legal -- not 'J'
    (no separator yet), not ']'/'}'/EOS (tags remain), and nothing else.
    """
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)

    assert _id(tok, '"') in allowed, "the mandatory closing quote must be reachable immediately"
    assert _id(tok, ",") not in allowed, "',' must not be legal before the closing quote"
    assert _id(tok, "J") not in allowed, "'J' must not be legal before the separator is complete"
    assert _id(tok, "]") not in allowed, "']' must not be legal while a tag remains"
    assert _id(tok, "}") not in allowed, "'}' must not be legal while a tag remains"
    for eos_id in tok.eos_token_ids:
        assert eos_id not in allowed, "EOS must not be legal while a tag remains"


def test_v3_comma_becomes_legal_only_after_closing_quote(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    tokens, mask = _feed(c, tokens, _id(tok, '"'), vocab_size)
    allowed = _allowed_ids(mask)
    assert _id(tok, ",") in allowed, "the comma must become legal after the tag's closing quote"
    assert _id(tok, "J") not in allowed, "'J' still illegal -- the separator is not complete yet"


def test_v3_j_legal_only_once_separator_complete_and_resumes_tag_selection(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    tokens, mask = _feed_separator(c, tok, tokens, vocab_size)
    allowed = _allowed_ids(mask)
    assert _id(tok, "J") in allowed, "'J' must become legal once '\"' ',' '\"' have all been emitted"

    tokens, _ = _feed(c, tokens, _id(tok, "J"), vocab_size)
    assert c._phase == "TAG", "sampling 'J' once the separator is complete must resume tag selection"


# --- Termination constraints while tags remain: ], }, EOS (now via BETWEEN phase) ---

def test_cannot_close_array_with_bracket_while_tags_remain(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    assert _id(tok, "]") not in _allowed_ids(logits), "']' must be blocked while tags remain"


def test_cannot_close_object_with_brace_while_tags_remain(tok):
    """v2 regression test for the exact gap v1 had: v1 only masked ']', not '}'."""
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    assert _id(tok, "}") not in _allowed_ids(logits), "'}' must be blocked while tags remain"


def test_cannot_emit_eos_while_tags_remain(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    eos_ids = tok.eos_token_ids
    assert eos_ids, "test assumes this tokenizer defines at least one EOS token id"
    tokens = _place_tags(c, tok, ["J01"], vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for eos_id in eos_ids:
        assert eos_id not in allowed, f"EOS token {eos_id} must be blocked while tags remain"


def test_cannot_escape_via_closing_brace_with_one_tag_remaining(tok):
    """Exact regression test for the observed constrained-v1 technical-rerun failure
    (q_10128/MR_JOB_FIELD_ORDER/v1/rep1): 19 of 20 tags placed, one tag (J05)
    remaining. Still applies under v3 (BETWEEN phase).
    """
    missing_tag = "J05"
    to_place = [t for t in ALL_20_TAGS if t != missing_tag]
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, to_place, vocab_size)

    assert c.remaining == {missing_tag}
    assert len(c.completed) == 19
    assert not c.completed_all_tags()
    assert not c.all_tags_emitted_exactly_once()
    assert c._phase == "BETWEEN"

    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    assert _id(tok, "}") not in allowed, "must not be able to close the object with one tag still missing"
    assert _id(tok, "]") not in allowed, "must not be able to close the array with one tag still missing"
    for eos_id in tok.eos_token_ids:
        assert eos_id not in allowed, "must not be able to emit EOS with one tag still missing"


# --- Pilot-failure regression: exact q_5294 escape paths, now impossible ------------
#
# The REAL failure (confirmed by live-generation replay, not just unit tests -- see
# module docstring) happened BETWEEN tag 19 and tag 20, not after tag 20. These tests
# reproduce that exact location: 19 tags placed, one (J05) still pending.

def _nineteen_placed(c, tok_, vocab_size):
    missing_tag = "J05"
    to_place = [t for t in ALL_20_TAGS if t != missing_tag]
    return _place_tags(c, tok_, to_place, vocab_size)


def test_pilot_failure_regression_close_paren_impossible_between_tags(tok):
    """q_5294/source/rep2 and 3 other conditions: after 19 tags, with J05 still
    pending, the model emitted ')' -- a character v2 never masked in this phase.
    """
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    assert _id(tok, ")") not in _allowed_ids(logits), "')' must be impossible between tags"


def test_pilot_failure_regression_think_close_tag_impossible_between_tags(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)

    think_close_ids = _ids(tok, "</think>")
    assert think_close_ids, "sanity: '</think>' must tokenize to something"
    assert think_close_ids[0] not in allowed, "the first token of '</think>' must be unreachable between tags"
    for tid in tok.encode("<", add_special_tokens=False):
        assert tid not in allowed, "'<' must be unreachable between tags"


def test_pilot_failure_regression_second_json_object_impossible_between_tags(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    assert _id(tok, "{") not in _allowed_ids(logits), "a second '{' must be unreachable between tags"


def test_pilot_failure_regression_lowercase_tag_impossible_between_tags(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for tid in tok.encode("j", add_special_tokens=False):
        assert tid not in allowed, "lowercase 'j' must be unreachable between tags"


def test_pilot_failure_regression_prose_impossible_between_tags(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for word in ("The", "Here", "Note", "is"):
        for tid in tok.encode(word, add_special_tokens=False):
            assert tid not in allowed, f"prose token for {word!r} must be unreachable between tags"


# --- v3 CLOSING phase (after the 20th tag) -- still correct, kept for completeness --

def test_v3_closing_phase_entered_only_once_all_20_tags_placed(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    assert c._phase == "PREAMBLE"
    _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    assert c._phase == "CLOSING"
    assert c.completed_all_tags()
    assert c.all_tags_emitted_exactly_once()


def test_v3_immediately_after_20th_tag_only_quote_or_whitespace_legal(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)

    assert _id(tok, '"') in allowed, "the mandatory closing quote must be reachable immediately"
    assert _id(tok, "]") not in allowed, "']' must not be legal before the closing quote"
    assert _id(tok, "}") not in allowed, "'}' must not be legal before the closing quote"
    assert _id(tok, "J") not in allowed, "a 21st tag must remain impossible"
    assert _id(tok, ")") not in allowed, "')' must remain impossible after the ranking completes too"
    for eos_id in tok.eos_token_ids:
        assert eos_id not in allowed, "EOS must not be legal before the response is actually closed"


def test_v3_bracket_becomes_legal_only_after_quote(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    tokens, mask = _feed(c, tokens, _id(tok, '"'), vocab_size)
    allowed = _allowed_ids(mask)
    assert _id(tok, "]") in allowed
    assert _id(tok, "}") not in allowed
    for eos_id in tok.eos_token_ids:
        assert eos_id not in allowed


def test_v3_brace_becomes_legal_only_after_bracket(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    tokens, _ = _feed(c, tokens, _id(tok, '"'), vocab_size)
    tokens, mask = _feed(c, tokens, _id(tok, "]"), vocab_size)
    allowed = _allowed_ids(mask)
    assert _id(tok, "}") in allowed
    for eos_id in tok.eos_token_ids:
        assert eos_id not in allowed


def test_v3_eos_legal_only_after_full_closure(tok):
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


def test_v3_no_whitespace_tolerated_before_closing_quote(tok):
    """Regression test for the control-character bug a earlier v3 draft had: the
    position immediately after a tag's last digit is still INSIDE that tag's JSON
    string (not yet closed), so a raw whitespace character there would become
    unescaped string content and break `json.loads`. Live-generation testing of
    q_5294 caught exactly this. Pure whitespace must therefore be illegal as the
    very first token of the CLOSING phase -- only the closing quote itself (or a
    token combining it with whitespace AFTER it, e.g. the real '"\\n' token) may
    start this phase.
    """
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    logits = c(mx.array(tokens), _zeros_logits(vocab_size))
    allowed = _allowed_ids(logits)
    for nid in _ids(tok, "\n"):
        assert nid not in allowed, "a bare whitespace token must not be legal before the closing quote"
    assert _id(tok, '"') in allowed


def test_v3_whitespace_tolerated_between_closing_structural_tokens(tok):
    """Whitespace IS legal between the closing quote and ']', and between ']' and
    '}' -- those positions are genuinely outside any JSON string.
    """
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    tokens, mask = _feed(c, tokens, _id(tok, '"'), vocab_size)
    allowed = _allowed_ids(mask)
    for nid in _ids(tok, "\n"):
        assert nid in allowed, "whitespace must be legal between the closing quote and ']'"
    assert _id(tok, "]") in allowed
    assert not c.response_closed_legally()


def test_v3_unbounded_whitespace_stall_is_impossible(tok):
    """Regression test for the exact live-generation failure the whitespace-bound
    fix (D30 v3) addresses: feeding whitespace tokens well past
    `_MAX_TRAILING_WHITESPACE`, at a position where whitespace IS legitimately
    tolerated (between the closing quote and ']', outside any string -- not the
    leading position, which is now illegal by grammar, not just by this bound), must
    eventually make further pure-whitespace tokens illegal, forcing the mandatory
    next structural character to remain the only progress-making option -- never a
    token that could exhaust the entire generation budget on padding alone.
    """
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)
    tokens, _ = _feed(c, tokens, _id(tok, '"'), vocab_size)  # legally closes the last tag's string
    space_id = _id(tok, " ")
    assert _is_pure_whitespace_for_test(tok, space_id)

    mask = None
    for _ in range(c._MAX_TRAILING_WHITESPACE + 5):
        tokens, mask = _feed(c, tokens, space_id, vocab_size)
    allowed = _allowed_ids(mask)
    assert space_id not in allowed, "pure-whitespace token must become illegal once the budget is exceeded"
    assert _id(tok, "]") in allowed, "the actual next required character must remain legal throughout"


def _is_pure_whitespace_for_test(tok_, token_id: int) -> bool:
    text = tok_.convert_tokens_to_string([tok_.convert_ids_to_tokens(token_id)])
    return len(text) > 0 and set(text) <= {" ", "\t", "\n", "\r"}


def test_pilot_failure_no_longer_reproduces_live(tok):
    """Sanity re-check within the unit-test suite: feeding the exact 19-then-junk
    token pattern must be impossible at the mask level (already covered above); this
    test only asserts the phase bookkeeping stays internally consistent throughout.
    """
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _nineteen_placed(c, tok, vocab_size)
    assert c._phase == "BETWEEN"
    tokens, _ = _feed_separator(c, tok, tokens, vocab_size)
    tokens = _complete_tag(c, tok, "J05", vocab_size, tokens)
    assert c._phase == "CLOSING"
    assert c.all_tags_emitted_exactly_once()


# --- Semantic-preference preservation: masking must not bias among legal choices ----

def test_legal_tag_logits_are_unmodified_relative_to_each_other(tok):
    """Among ids that remain legal, their relative logits (and hence the model's own
    preference ordering) must be untouched -- masking is purely additive with 0 for
    allowed ids, never a rewrite.
    """
    expected = ["J01", "J02", "J03"]
    c = _make_constraint(tok, expected)
    vocab_size = _vocab_size(tok)
    j_id, d0_id = _id(tok, "J"), _id(tok, "0")

    import random
    random.seed(0)
    raw = mx.array([[random.uniform(-5, 5) for _ in range(vocab_size)]])

    c(mx.array([j_id]), _zeros_logits(vocab_size))  # advance PREAMBLE -> TAG, progress=(J,)
    masked = c(mx.array([j_id, d0_id]), raw)  # progress=(J,0); mask applies to raw
    allowed = _allowed_ids(masked)
    assert len(allowed) > 1, "need at least 2 legal ids to test relative ordering"
    for idx in allowed:
        assert float(masked[0, idx]) == pytest.approx(float(raw[0, idx])), (
            f"legal id {idx}'s logit was modified: {float(raw[0, idx])} -> {float(masked[0, idx])}"
        )
    allowed_sorted = sorted(allowed)
    raw_order = sorted(allowed_sorted, key=lambda i: float(raw[0, i]))
    masked_order = sorted(allowed_sorted, key=lambda i: float(masked[0, i]))
    assert raw_order == masked_order


def test_legal_between_tokens_logits_are_unmodified_relative_to_each_other(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ["J01"], vocab_size)

    import random
    random.seed(2)
    raw = mx.array([[random.uniform(-5, 5) for _ in range(vocab_size)]])

    masked = c(mx.array(tokens), raw)
    allowed = _allowed_ids(masked)
    assert len(allowed) > 1, "need at least 2 legal between-phase ids to test relative ordering"
    for idx in allowed:
        assert float(masked[0, idx]) == pytest.approx(float(raw[0, idx]))
    allowed_sorted = sorted(allowed)
    assert sorted(allowed_sorted, key=lambda i: float(raw[0, i])) == sorted(
        allowed_sorted, key=lambda i: float(masked[0, i])
    )


def test_legal_closing_tokens_logits_are_unmodified_relative_to_each_other(tok):
    c = _make_constraint(tok, ALL_20_TAGS)
    vocab_size = _vocab_size(tok)
    tokens = _place_tags(c, tok, ALL_20_TAGS, vocab_size)

    import random
    random.seed(1)
    raw = mx.array([[random.uniform(-5, 5) for _ in range(vocab_size)]])

    masked = c(mx.array(tokens), raw)
    allowed = _allowed_ids(masked)
    assert len(allowed) > 1, "need at least 2 legal closing-phase ids to test relative ordering"
    for idx in allowed:
        assert float(masked[0, idx]) == pytest.approx(float(raw[0, idx]))
    allowed_sorted = sorted(allowed)
    assert sorted(allowed_sorted, key=lambda i: float(raw[0, i])) == sorted(
        allowed_sorted, key=lambda i: float(masked[0, i])
    )


def test_completed_all_tags_reflects_remaining_state(tok):
    c = _make_constraint(tok, ["J01", "J02"])
    assert not c.completed_all_tags()
    assert not c.all_tags_emitted_exactly_once()
    assert not c.response_closed_legally()
