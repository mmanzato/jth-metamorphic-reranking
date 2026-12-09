"""Constrained decoding for the `{"ranking": [...]}` output shape, implemented as an
MLX (`mlx.core`) `logits_processors`-compatible token-masking callable -- shared by
every local MLX-framework provider (Qwen3 via `mlx-lm`, Gemma 3 via `mlx-vlm`; both
frameworks expose the identical `logits_processors: list[Callable[[tokens, logits],
logits]]` hook and use `mlx.core` arrays). Phase: Qwen3 output-validity investigation,
2026-09-23; revised 2026-09-24 D28 v2; revised 2026-09-25 D30 v3 (four same-day
corrections, each caught by live-generation testing, not unit tests alone -- see
"History"); generalized 2026-09-26 D34 for Gemma 3 to work from each tokenizer's
ACTUAL per-tag token sequence and model-specific EOS set instead of assuming Qwen's
`"J" + digit + digit` shape and single `tok.eos_token_ids` set -- see "Generalization".

## Why this exists

Every failure observed across the unconstrained smoke test and the constrained v1/v2
technical runs was a *content* error (wrong set of 20 tokens) or an immediate
premature-closure error, never a mid-response structural collapse -- until the
30-query pilot (`artifacts/reports/QWEN3_14B_PILOT_REPORT.md`) surfaced a fourth shape
requiring the whole-response redesign in this file. See "History" for the full account
of design iterations, including several that looked correct under unit tests but were
falsified by live generation before being trusted.

## History (Qwen3, D28/D30)

**v1** masked only `]`-containing tokens while tags remained unused; escaped via `}`.
**v2** masked `]`/`}`/EOS uniformly while tags remained unused, but once all 20 tags
were placed only blocked `"J"` (to stop a 21st tag) and otherwise allowed anything.
The 30-query pilot then observed `q_5294` produce 4 invalid responses: after 19 tags,
with `J05` still pending, the model emitted `)`, then `</think>` (despite
`enable_thinking=False`), then re-entered the ranking via a second `{...}` block
placing `J05` there instead.

**v3, first draft (same-day, superseded within hours)**: reasoning from the pilot
report's own (as it turned out, imprecise) framing -- `constraint_all_tags_emitted_
exactly_once=True` was recorded for all 4 failures, read at the time as "the escape
happens strictly AFTER the 20th tag" -- this draft replaced only the POST-completion
step with a closing-phase grammar (`]`/`}`/EOS still forbidden until a legal `"`,
then `]`, then `}` sequence). Its own unit tests (23, all passing) exercised exactly
that scenario and passed. **Before trusting it, it was re-run against the real
q_5294 request** (same seed, live `generate_step`, not just unit tests) as a check --
and the identical failure reproduced. Direct token-by-token replay (feeding the ACTUAL
sampled token stream through a shadow constraint instance, not a re-encoding of the
final text, which can silently diverge from the true per-step token sequence) showed
why: with `J05` still in `remaining`, the model completed only 19 tags, then -- still
in the "tags remain" phase, which v2/v3-draft-1 only forbade `]`/`}`/EOS in, nothing
else -- freely emitted `)`, `</think>`, and a second `{` *before* ever placing the
20th tag, which only then got placed inside that second block. The failure was never
in the post-completion phase at all; the pilot report's framing, and this draft's fix,
both targeted the wrong location.

**v3, second draft (same-day, superseded within the hour)**: replaced the permissive
"tags remain: forbid only `]`/`}`/EOS" blacklist with an allowlist-based BETWEEN-tags
phase at the correct location (between tag placements, not only after the last one).
Its grammar, however, required only `^\\s*,\\s*"$` (comma, then the next tag's
opening quote) -- **omitting the CLOSING quote of the tag that was just completed**,
which must come before the comma in valid JSON (`"J04"` needs its own closing `"`
before the `,`). Its 29 unit tests all passed (they exercised the mask's *reachable
set*, which was internally consistent with this grammar, just the wrong grammar).
Live-generation replay of the same q_5294 request caught it immediately: with no
legal way to close each tag's string before the comma, the model's actual output
consisted of unterminated fragments (`"J04,`, `"J12,`, ...) followed by a long run of
otherwise-legal whitespace tokens once it ran out of any other option the mask
allowed, and JSON parsing failed on the very first tag already.

**v3, third draft (same-day, superseded within the hour)**: fixed the grammar to
`^\\s*"\\s*,\\s*"$` -- closing quote, comma, whitespace, opening quote. Re-verified
against live generation of the same q_5294 request a third time: this time all 20
tags were correctly quoted and comma-separated -- but the SAME request (same seed,
still 19 tags placed with `J05` pending on the first attempt this seed produces)
then generated roughly 1900 consecutive tab-character tokens and exhausted the full
2048-token budget without ever reaching the closing quote. The grammar was legal
throughout -- unlimited whitespace between structural tokens IS technically legal in
JSON -- but nothing bounded how long the model could keep "legally" choosing more
whitespace over the actual next required character, and because masking must never
bias among legal choices, the mask could not itself nudge the model away from a
whitespace token it happened to weight highly in that exact context.

**v3, corrected**: adds one additional, deliberately-scoped structural bound
(`_legal_candidates`): once `tail_text` already ends in `_MAX_TRAILING_WHITESPACE`
(24) or more whitespace characters, further PURE-whitespace candidate tokens are
excluded from the legal set, forcing the next token to make actual structural
progress (the mandatory quote/comma/bracket/brace). This is a structural safety
limit, not a semantic one -- it never touches which job tag is chosen, only how much
whitespace padding is tolerated at a BETWEEN/CLOSING junction. Re-verified a fourth
time against live generation of q_5294: a fully legal, correctly-closed 20-tag array.
This was the version scientifically frozen and used for the full 500-query Qwen3
experiment (D30/D31) -- 5414/5414 valid.

## Generalization for Gemma 3 (D34)

Adding Gemma 3 required verifying, not assuming, that its tokenizer behaves like
Qwen3's. Direct inspection of `mlx-community/gemma-3-12b-it-4bit`'s tokenizer found:
tags DO tokenize as `"J"` + digit + digit here too (empirically checked in and out of
context, not assumed) -- but the EOS token set does NOT match Qwen3's pattern. Qwen3
exposes one authoritative `tokenizer.eos_token_ids` set; Gemma's tokenizer alone only
reports `{106}` (`<end_of_turn>`), while `mlx-vlm`'s actual generation loop stops on
the UNION of that with the model config's `eos_token_id` (`{1, 106}` -- resolved via
`mlx_vlm.utils.resolve_eos_token_ids`, confirmed by reading
`tokenizer.stopping_criteria.eos_token_ids` after `load()`, the library's own
ground-truth runtime stop-set). Hardcoding `tok.eos_token_ids` here, as v3 did, would
have silently under-constrained Gemma generation (permitting the model to stop on
token `1` while still inside the CLOSING grammar's legal-prefix window, without that
being treated as "EOS legal"). Two changes result:

1. `RankingConstraint.__init__` now takes an explicit `eos_token_ids` parameter
   instead of reading `tok.eos_token_ids` itself -- EOS-set resolution is a
   genuinely model/runtime-specific concern the constraint should not guess at;
   each provider passes in whatever its own runtime actually treats as a stop token
   (`MLXProvider` (Qwen): `tokenizer.eos_token_ids`; `GemmaProvider`:
   `tokenizer.stopping_criteria.eos_token_ids`, i.e. `mlx-vlm`'s own resolved set).
2. The `"J" + digit + digit`-specific `AWAIT_D1`/`AWAIT_D2` states and the
   hardcoded single `"J"` token id are replaced by a generic per-tag TOKEN-SEQUENCE
   mechanism (`_build_tag_sequences`): each expected tag's actual token sequence is
   obtained via `tok.encode(tag, add_special_tokens=False)` (verified prefix-free
   across all tags -- fails loudly, not silently, if any tag's sequence is an
   ambiguous prefix of another's), and the single `TAG` phase tracks a partial
   token-sequence match (`_tag_progress`) against the sequences of tags still in
   `remaining`, generalizing to any tag length or shape a future tokenizer might
   produce, not only 3-token `J`+digit+digit. The BETWEEN phase's "the literal `"J"`
   token becomes legal once the separator is complete" is now "the FIRST token of
   every remaining tag's sequence becomes legal" (for both models' current tags this
   reduces to exactly one id, `"J"`, since all tags share that first token -- but the
   mechanism itself no longer assumes it). The BETWEEN/CLOSING character-level
   grammars (`_is_legal_separator_prefix` etc.) are UNCHANGED -- they were already
   model-agnostic (built from decoded token text, never a hardcoded token id) and
   verified working, via the same live-generation-replay discipline, for Gemma 3 too.

Qwen3's own regression suite (`tests/test_mlx_constrained_decoding.py`, 31 tests) was
re-run unchanged against this generalized implementation and passes byte-for-byte --
the generalization is behavior-preserving for the already-frozen Qwen3 scientific
results (D31), not a rewrite of them. `MLXProvider`'s own construction of
`RankingConstraint` was updated to pass `eos_token_ids=tokenizer.eos_token_ids`
explicitly (D34) -- the identical value it used implicitly before -- so the frozen
Qwen3 500-query results are provably unaffected: same tag set, same EOS set, same
grammars, same seed schedule, same generation parameters.

## How it works

Phases (per response, fresh instance each call to `rank()`):

    PREAMBLE ----[last token starts some remaining tag's sequence]--> TAG
    TAG --[token continues a remaining tag's sequence]--> TAG  (masks to only
                                                                 next-tokens of
                                                                 tag sequences
                                                                 consistent with
                                                                 progress so far)
       --[progress exactly completes a remaining tag]--> BETWEEN or CLOSING
       (removes the tag from `remaining`, appends to `completed`; CLOSING if
        `remaining` is now empty, BETWEEN otherwise)

While in BETWEEN (remaining non-empty): a running `tail_text` (reset on phase entry)
accumulates decoded text of allowed tokens; a token is legal iff
`tail_text + decode(token)` remains a prefix of `^\\s*"\\s*,\\s*"$` (closing quote,
comma, opening quote -- `_is_legal_separator_prefix`). Once `tail_text` is a COMPLETE
match (`_is_legal_separator_complete`), the first token of every remaining tag's
sequence additionally becomes legal (and, once one is sampled, moves the phase back
to TAG). No other token -- letter, digit, or other punctuation -- is reachable at any
point in this phase.

While in CLOSING (remaining just became empty): same mechanism, targeting
`^\\s*"\\s*\\]\\s*\\}\\s*$` instead, with EOS (the caller-supplied `eos_token_ids`)
legal only once that is a complete match.

Both phases pre-filter candidate tokens, once per tokenizer (cached), to those whose
ENTIRE decoded text lies within that phase's small allowed character set (`,`/`"` +
whitespace for BETWEEN; `"`/`]`/`}` + whitespace for CLOSING) -- any token containing
a letter, digit, or other punctuation is categorically excluded regardless of
`tail_text`, so the per-step grammar check only ever runs over a small pre-filtered
set, not the full vocabulary. Within that set, `_legal_candidates` (used by both
phases) additionally excludes pure-whitespace tokens once `_MAX_TRAILING_WHITESPACE`
(24) consecutive whitespace characters have already accumulated in `tail_text`.

## Verification

Every earlier v3 draft passed its own unit tests and was still wrong in some way the
tests did not cover -- wrong location, wrong grammar, then an unbounded-whitespace
stall -- each caught only by live-generation replay of the exact failing request, not
by unit tests alone. The Qwen3 v3-corrected version and this Gemma 3 generalization
were both additionally checked this way before being trusted (see D30/D34 in
`docs/METHODOLOGICAL_DECISIONS.md` for the exact procedure and results).

## Guarantees (and what is and is not claimed)

By construction: no out-of-pool or duplicated tag is reachable; no premature closure
(`]`/`}`/EOS) is reachable while any tag remains, AND no other content (`)`,
`<think>`, a second `{`, lowercase tags, prose) is reachable there either; once
complete, only the legal closing suffix and then EOS are reachable, and nothing else.
`response_closed_legally()` reports whether the CLOSING phase's tail_text reached a
complete legal closer. What this does not claim: it cannot force the model to ever
finish (bounded only by `max_tokens` if it doesn't), and it cannot see or influence
the PREAMBLE before the first tag, left unconstrained as a matter of scope (never an
observed failure point across every request run in this investigation to date, for
either model).
"""

from __future__ import annotations

from functools import lru_cache

_WHITESPACE_CHARS = frozenset(" \t\n\r")
_CLOSING_ALLOWED_CHARS = frozenset('"]}') | _WHITESPACE_CHARS
_SEPARATOR_ALLOWED_CHARS = frozenset(',"') | _WHITESPACE_CHARS

# D36 (Gemma 3 micro-test finding): the literal segments of the frozen response
# schema's preamble, `{"ranking": [`, up to (not including) the first tag's opening
# quote -- reused by the optional PREAMBLE grammar (see `constrain_preamble` on
# `RankingConstraint`). "ranking" is the exact, frozen JSON key every prompt in this
# project's schema instruction names (`src/jth_mr/prompts/templates.py`) -- not a
# per-model guess.
_PREAMBLE_SEGMENTS = ["{", '"', "ranking", '"', ":", "[", '"']
_PREAMBLE_ALLOWED_CHARS = (
    frozenset("".join(_PREAMBLE_SEGMENTS)) | _WHITESPACE_CHARS
)
# D40 fix: segment 2 ("ranking") begins immediately after segment 1's opening quote,
# and segment 3 (the closing quote) begins immediately after "ranking" ends -- both
# positions are INSIDE the string segment 1 opens, so no whitespace may be tolerated
# immediately before either. See _is_legal_literal_sequence_prefix's docstring.
_PREAMBLE_NO_LEADING_WS_AT = frozenset({2, 3})


def _is_pure_whitespace(text: str) -> bool:
    return len(text) > 0 and set(text) <= _WHITESPACE_CHARS


def _trailing_whitespace_run(text: str) -> int:
    """Count of whitespace characters at the very end of `text` (0 if `text` is
    empty or ends in a non-whitespace character).
    """
    n = len(text)
    i = n
    while i > 0 and text[i - 1] in _WHITESPACE_CHARS:
        i -= 1
    return n - i


def _single_token_id(tok, text: str) -> int:
    encoded = tok.encode(text, add_special_tokens=False)
    if len(encoded) != 1:
        raise RuntimeError(
            f"Constrained decoding requires {text!r} to be a single token for this "
            f"tokenizer; got {encoded}."
        )
    return encoded[0]


def _candidate_tokens_for_charset(tok, allowed_chars: frozenset[str]) -> dict[int, str]:
    vocab = tok.get_vocab()
    convert = getattr(tok, "convert_tokens_to_string", None)
    out: dict[int, str] = {}
    for token_str, tid in vocab.items():
        decoded = convert([token_str]) if convert else token_str
        if decoded and set(decoded) <= allowed_chars:
            out[tid] = decoded
    return out


@lru_cache(maxsize=8)
def _closing_candidate_tokens(tok_id: int, tok) -> dict[int, str]:
    """Every vocabulary token id whose ENTIRE decoded text consists only of `"`, `]`,
    `}`, and whitespace -- legal during the CLOSING phase. Cached per tokenizer
    instance (keyed by id() since tokenizers are not hashable).
    """
    return _candidate_tokens_for_charset(tok, _CLOSING_ALLOWED_CHARS)


@lru_cache(maxsize=8)
def _separator_candidate_tokens(tok_id: int, tok) -> dict[int, str]:
    """Every vocabulary token id whose ENTIRE decoded text consists only of `,`, `"`,
    and whitespace -- legal during the BETWEEN phase (the mandatory array separator
    between two tags). Cached per tokenizer instance.
    """
    return _candidate_tokens_for_charset(tok, _SEPARATOR_ALLOWED_CHARS)


@lru_cache(maxsize=8)
def _preamble_candidate_tokens(tok_id: int, tok) -> dict[int, str]:
    """Every vocabulary token id whose ENTIRE decoded text consists only of the
    characters appearing in `_PREAMBLE_SEGMENTS` (`{"ranking":[`) plus whitespace --
    legal during an OPT-IN constrained PREAMBLE (D36; see `RankingConstraint.
    constrain_preamble`). Necessarily a superset of tokens that merely share letters
    with "ranking" in some other order (e.g. a hypothetical "gin" token) -- harmless,
    since `_is_legal_literal_sequence_prefix` still rejects any candidate that does
    not actually extend `tail_text` correctly at its exact position.
    """
    return _candidate_tokens_for_charset(tok, _PREAMBLE_ALLOWED_CHARS)


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in _WHITESPACE_CHARS:
        pos += 1
    return pos


def _is_legal_literal_sequence_prefix(
    text: str, segments: list[str], trailing_whitespace_ok: bool = True,
    no_leading_ws_at: frozenset[int] = frozenset(),
) -> bool:
    """Generic prefix-checker: `segments` is an ordered list of literal strings that
    must each appear in `text` CONTIGUOUSLY (no whitespace tolerated WITHIN a
    segment -- e.g. "ranking" must not become "r anking"), with optional whitespace
    tolerated BEFORE each segment (including before the first) UNLESS that segment's
    index appears in `no_leading_ws_at`. Used for the OPT-IN PREAMBLE grammar (D36),
    generalizing the single-character segments `_is_legal_closing_prefix`/
    `_is_legal_separator_prefix` already use.

    `trailing_whitespace_ok`: whether whitespace is tolerated AFTER the last segment
    completes. Must be False when the last segment is itself a STRING BOUNDARY (e.g.
    PREAMBLE's final segment is the opening quote of the first tag -- exactly the
    "no whitespace immediately inside an open string" rule D30 established for
    BETWEEN/CLOSING applies here too; getting this wrong once already produced an
    unescaped-control-character bug in an earlier iteration, see module docstring
    "History"). True is appropriate when the last segment is genuinely outside any
    string.

    `no_leading_ws_at`: segment INDICES (0-based, into `segments`) where the
    position immediately BEFORE that segment is itself inside an already-open JSON
    string -- e.g. for `_PREAMBLE_SEGMENTS = ["{", '"', "ranking", '"', ":", "[", '"']`,
    segment 2 ("ranking") begins immediately after segment 1's opening quote, and
    segment 3 (the closing quote) begins immediately after "ranking" ends -- both
    positions are INSIDE the string opened by segment 1, so a raw whitespace/control
    character there is illegal JSON, exactly the same class of bug this function's
    single `trailing_whitespace_ok` flag already guards against at the sequence's
    own boundary (D40 finding: this was missing for intermediate string-interior
    segments, letting GPT-OSS -- whose fully-open temp=1.0/top_p=1.0 sampling makes
    it far more likely to emit a low-probability whitespace token here than Qwen3's
    or Gemma 3's narrower sampling -- produce literal newlines inside the "ranking"
    key string). Empty by default (matches all prior call sites' behavior exactly,
    zero risk to any caller that does not pass this).
    """
    i, n = 0, len(text)
    for idx, seg in enumerate(segments):
        if idx not in no_leading_ws_at:
            i = _skip_ws(text, i)
        for ch in seg:
            if i >= n:
                return True  # ran out of text mid-segment -- still a valid prefix
            if text[i] != ch:
                return False
            i += 1
    if trailing_whitespace_ok:
        i = _skip_ws(text, i)
    return i >= n


def _is_legal_literal_sequence_complete(
    text: str, segments: list[str], trailing_whitespace_ok: bool = True,
    no_leading_ws_at: frozenset[int] = frozenset(),
) -> bool:
    """Stricter than `_is_legal_literal_sequence_prefix`: every segment must have
    been fully, exactly matched (not merely not-yet-contradicted). See
    `_is_legal_literal_sequence_prefix` for `trailing_whitespace_ok` and
    `no_leading_ws_at`.
    """
    i, n = 0, len(text)
    for idx, seg in enumerate(segments):
        if idx not in no_leading_ws_at:
            i = _skip_ws(text, i)
        for ch in seg:
            if i >= n or text[i] != ch:
                return False
            i += 1
    if trailing_whitespace_ok:
        i = _skip_ws(text, i)
    return i >= n


# Both grammars below begin and end at a JSON STRING BOUNDARY: the character
# immediately before the first required char is the LAST character of a string that
# is still open (the tag just completed, for BETWEEN; the last tag placed, for
# CLOSING), and the character immediately after the LAST required char (for BETWEEN
# only -- CLOSING's last required char, '}', is genuinely outside any string) starts
# a NEW string's content. Live-generation testing caught this the hard way: an
# earlier version tolerated whitespace at both of those positions (reusing one
# generic "optional whitespace around every required character" helper for both
# grammars), and the model sometimes took it up -- inserting a raw, unescaped
# newline/tab between the opening quote and 'J', or between the previous digit and
# the closing quote. Both are illegal INSIDE a JSON string (must be escaped), so
# `json.loads` correctly rejected the result ("Invalid control character"). Neither
# grammar function below tolerates ANY whitespace at those two positions; both still
# tolerate whitespace at positions that are genuinely between structural tokens,
# outside any string (e.g. around the comma, and after the final `}` before EOS).


def _is_legal_closing_prefix(text: str) -> bool:
    """Prefix-checker for the CLOSING phase: the last tag's closing quote (no
    leading whitespace -- that position is still inside its string), then optional
    whitespace, `]`, optional whitespace, `}`, then optional trailing whitespace
    (genuinely outside any string, before EOS).
    """
    n = len(text)
    if n == 0:
        return True
    if text[0] != '"':
        return False
    i = _skip_ws(text, 1)
    if i >= n:
        return True
    if text[i] != "]":
        return False
    i = _skip_ws(text, i + 1)
    if i >= n:
        return True
    if text[i] != "}":
        return False
    i = _skip_ws(text, i + 1)
    return i >= n


def _is_legal_closing_complete(text: str) -> bool:
    """True iff `text` is a COMPLETE legal closer (quote, `]`, `}`, only whitespace
    around/after) -- EOS is legal immediately after.
    """
    n = len(text)
    if n == 0 or text[0] != '"':
        return False
    i = _skip_ws(text, 1)
    if i >= n or text[i] != "]":
        return False
    i = _skip_ws(text, i + 1)
    if i >= n or text[i] != "}":
        return False
    i = _skip_ws(text, i + 1)
    return i >= n


def _is_legal_separator_prefix(text: str) -> bool:
    """Prefix-checker for the BETWEEN phase: the just-completed tag's closing quote
    (no leading whitespace -- still inside its string), optional whitespace, `,`,
    optional whitespace, the next tag's opening quote, then NOTHING may follow (that
    position starts the new string's content -- the next tag's first token comes
    next, not more whitespace).
    """
    n = len(text)
    if n == 0:
        return True
    if text[0] != '"':
        return False
    i = _skip_ws(text, 1)
    if i >= n:
        return True
    if text[i] != ",":
        return False
    i = _skip_ws(text, i + 1)
    if i >= n:
        return True
    if text[i] != '"':
        return False
    i += 1
    return i >= n  # nothing may follow the opening quote -- no trailing whitespace tolerance


def _is_legal_separator_complete(text: str) -> bool:
    """True iff `text` is a complete separator: closing quote (no leading
    whitespace), optional whitespace, comma, optional whitespace, opening quote, and
    NOTHING after it (no trailing whitespace tolerance -- that position starts the
    next tag's string, where its first token must come immediately).
    """
    n = len(text)
    if n == 0 or text[0] != '"':
        return False
    i = _skip_ws(text, 1)
    if i >= n or text[i] != ",":
        return False
    i = _skip_ws(text, i + 1)
    if i >= n or text[i] != '"':
        return False
    i += 1
    return i >= n


def _build_tag_sequences(tok, expected_tags: list[str]) -> dict[str, tuple[int, ...]]:
    """Encode every expected tag to its ACTUAL token-id sequence for this tokenizer
    (D34 generalization -- no assumption that a tag is 3 tokens, or that it starts
    with a specific 'J' token id; verified empirically per-model instead). Fails
    loudly if any tag encodes to zero tokens, or if any tag's sequence is a prefix of
    another tag's sequence (which would make the constraint's tag-boundary detection
    ambiguous -- e.g. if some hypothetical tokenizer encoded "J1" as a prefix of
    "J10", the constraint could not tell when "J1" was actually complete).
    """
    sequences: dict[str, tuple[int, ...]] = {}
    for tag in expected_tags:
        seq = tuple(tok.encode(tag, add_special_tokens=False))
        if not seq:
            raise RuntimeError(f"Tag {tag!r} encoded to an empty token sequence for this tokenizer.")
        sequences[tag] = seq
    tags_by_length = sorted(sequences, key=lambda t: len(sequences[t]))
    for i, short_tag in enumerate(tags_by_length):
        short_seq = sequences[short_tag]
        for long_tag in tags_by_length[i + 1:]:
            long_seq = sequences[long_tag]
            if long_seq[: len(short_seq)] == short_seq:
                raise RuntimeError(
                    f"Constrained decoding requires tag token sequences to be prefix-free "
                    f"for this tokenizer; {short_tag!r} ({short_seq}) is a prefix of "
                    f"{long_tag!r} ({long_seq}). Refusing to run an ambiguous constraint."
                )
    return sequences


def verify_structural_tokens(tok) -> None:
    """Raise RuntimeError unless '"', ']', '}', and ',' each tokenize as a single
    stable token for this tokenizer -- the phase grammars assume these characters
    are individually meaningful token boundaries; fail loudly rather than silently
    running an unverified constraint if a future tokenizer swap breaks this.
    """
    for ch in ('"', "]", "}", ","):
        _single_token_id(tok, ch)


class RankingConstraint:
    """A `logits_processors`-compatible callable (`(tokens, logits) -> logits`)
    enforcing that the generated response is EXACTLY
    `{"ranking": [<expected tags, each once, in some order>]}` with no content
    before, between, or after the tags -- see module docstring for the full algorithm
    and guarantees. Model-agnostic: tag token sequences and the EOS token set are
    both derived from/passed in for the ACTUAL tokenizer/runtime in use, never
    assumed to match any specific model (D34).
    """

    NEG_INF = -1e9
    # Structural safety bound (not a semantic one -- see _legal_candidates): the
    # largest run of trailing whitespace characters tolerated at a BETWEEN/CLOSING
    # structural junction before further pure-whitespace tokens are excluded, forcing
    # progress toward the next required structural character. Real generations use a
    # handful of characters (a newline plus a few spaces of indentation); this is a
    # generous multiple of that, not a tight fit.
    _MAX_TRAILING_WHITESPACE = 24

    def __init__(self, tok, expected_tags: list[str], eos_token_ids, constrain_preamble: bool = False):
        """`eos_token_ids`: the token id(s) the CALLER's actual generation runtime
        treats as end-of-sequence (an int or iterable of ints) -- required, not
        defaulted, because this is a genuinely model/runtime-specific fact the
        constraint must not guess (D34: Qwen3's `tokenizer.eos_token_ids` and
        Gemma 3's `tokenizer.stopping_criteria.eos_token_ids`, resolved by
        `mlx-vlm` itself, are NOT the same kind of value -- one authoritative
        tokenizer-level set vs. a runtime-resolved union with the model config).

        `constrain_preamble`: OPT-IN, defaults to False (D36). When False (Qwen3's
        setting, unchanged), the PREAMBLE phase (before the first tag) is completely
        unconstrained -- Qwen3 never produced anything but the expected
        `{"ranking": [` prefix across every request in this investigation, so there
        was never a reason to constrain it, and this default guarantees zero
        behavior change to the already-frozen Qwen3 500-query results (D31). When
        True (Gemma 3's setting), the PREAMBLE must match `{"ranking": [` (the exact
        frozen JSON-schema literal every prompt's own instruction names) before the
        first tag's opening quote becomes legal -- added after the Gemma 3
        micro-test observed the model wrapping its response in a markdown code
        fence (` ```json\\n{...`), entirely within this previously-unconstrained
        phase (D36).
        """
        verify_structural_tokens(tok)
        self._sequences = _build_tag_sequences(tok, expected_tags)
        self._eos_ids = frozenset([eos_token_ids]) if isinstance(eos_token_ids, int) else frozenset(eos_token_ids)
        if not self._eos_ids:
            raise RuntimeError("Constrained decoding requires at least one EOS token id.")
        self._closing_candidates = _closing_candidate_tokens(id(tok), tok)
        self._separator_candidates = _separator_candidate_tokens(id(tok), tok)
        self.constrain_preamble = constrain_preamble
        self._preamble_candidates = _preamble_candidate_tokens(id(tok), tok) if constrain_preamble else {}

        self.expected = list(expected_tags)
        self.remaining: set[str] = set(expected_tags)
        self.completed: list[str] = []
        self._phase = "PREAMBLE"  # PREAMBLE | TAG | BETWEEN | CLOSING
        self._tag_progress: tuple[int, ...] = ()
        self._tail_text = ""

    def completed_all_tags(self) -> bool:
        return len(self.remaining) == 0

    def all_tags_emitted_exactly_once(self) -> bool:
        """Every expected tag appears in `completed` exactly once, and nothing else does."""
        return (
            len(self.completed) == len(self.expected)
            and len(set(self.completed)) == len(self.completed)
            and set(self.completed) == set(self.expected)
        )

    def response_closed_legally(self) -> bool:
        """True iff the CLOSING phase was entered (all tags placed) AND the
        accumulated closing-phase text is a complete, legal closer -- the structural
        half of the provider-level `response_complete` invariant (D30). Does not by
        itself confirm EOS was actually reached; the provider combines this with
        `finish_reason`.
        """
        return self._phase == "CLOSING" and _is_legal_closing_complete(self._tail_text)

    def _remaining_first_tokens(self) -> set[int]:
        return {self._sequences[tag][0] for tag in self.remaining}

    def _tag_progress_allowed_next(self) -> set[int]:
        """Given `self._tag_progress` (tokens matched so far toward the tag
        currently being spelled), the set of token ids that keep it a valid prefix
        of some still-remaining tag's sequence.
        """
        n = len(self._tag_progress)
        out = set()
        for tag in self.remaining:
            seq = self._sequences[tag]
            if len(seq) > n and seq[:n] == self._tag_progress:
                out.add(seq[n])
        return out

    def __call__(self, tokens, logits):
        import mlx.core as mx

        last_id = int(tokens[-1]) if len(tokens) else None
        n_vocab = logits.shape[-1]
        entry_phase = self._phase

        # --- Advance the phase machine based on what was actually just sampled ---
        if entry_phase == "PREAMBLE":
            if not self.constrain_preamble:
                if last_id in self._remaining_first_tokens():
                    self._phase = "TAG"
                    self._tag_progress = (last_id,)
            elif last_id in self._remaining_first_tokens() and _is_legal_literal_sequence_complete(
                self._tail_text, _PREAMBLE_SEGMENTS, trailing_whitespace_ok=False,
                no_leading_ws_at=_PREAMBLE_NO_LEADING_WS_AT,
            ):
                self._phase = "TAG"
                self._tag_progress = (last_id,)
            else:
                self._tail_text += self._preamble_candidates.get(last_id, "")
        elif entry_phase == "TAG":
            progress = self._tag_progress + (last_id,)
            matched_tag = next(
                (tag for tag, seq in self._sequences.items() if tag in self.remaining and seq == progress),
                None,
            )
            if matched_tag is not None:
                self.remaining.discard(matched_tag)
                self.completed.append(matched_tag)
                self._tag_progress = ()
                self._phase = "CLOSING" if len(self.remaining) == 0 else "BETWEEN"
                self._tail_text = ""
            else:
                self._tag_progress = progress
        elif entry_phase == "BETWEEN":
            if last_id in self._remaining_first_tokens() and _is_legal_separator_complete(self._tail_text):
                self._phase = "TAG"
                self._tag_progress = (last_id,)
            else:
                self._tail_text += self._separator_candidates.get(last_id, "")
        elif entry_phase == "CLOSING":
            self._tail_text += self._closing_candidates.get(last_id, "")
        # else: unreachable phase value -- no transition.

        if self._phase == "PREAMBLE":
            if not self.constrain_preamble:
                return logits  # unconstrained (Qwen3's setting, D34/D36 -- unchanged)
            return self._preamble_mask(n_vocab, logits, mx)

        if self._phase == "TAG":
            allowed_ids = self._tag_progress_allowed_next()
            return logits + self._only_allow(n_vocab, allowed_ids, logits.dtype, mx)

        if self._phase == "BETWEEN":
            return self._between_mask(n_vocab, logits, mx)

        # CLOSING
        return self._closing_mask(n_vocab, logits, mx)

    def _preamble_mask(self, n_vocab: int, logits, mx):
        """D36, opt-in (`constrain_preamble=True`): before the first tag, only the
        frozen schema literal `{"ranking": [` is legal, and only once that is
        COMPLETE does the first token of any remaining tag's sequence become legal
        too. This is what makes a markdown code fence (` ```json`), or any other
        prose, unreachable before the response even starts -- the gap the original
        (Qwen3-only-verified) unconstrained PREAMBLE design did not need to close
        until Gemma 3's micro-test showed it actually happening.
        """
        allowed_ids = self._legal_candidates(
            self._preamble_candidates,
            lambda text: _is_legal_literal_sequence_prefix(
                text, _PREAMBLE_SEGMENTS, trailing_whitespace_ok=False,
                no_leading_ws_at=_PREAMBLE_NO_LEADING_WS_AT,
            ),
        )
        mask = self._only_allow(n_vocab, allowed_ids, logits.dtype, mx)
        if _is_legal_literal_sequence_complete(
            self._tail_text, _PREAMBLE_SEGMENTS, trailing_whitespace_ok=False,
            no_leading_ws_at=_PREAMBLE_NO_LEADING_WS_AT,
        ):
            first_tokens = list(self._remaining_first_tokens())
            if first_tokens:
                mask[:, mx.array(first_tokens)] = 0.0
        return logits + mask

    def _between_mask(self, n_vocab: int, logits, mx):
        """While tags remain and we are between two tag placements: only the
        mandatory separator (closing quote, comma, then the next tag's opening
        quote) is legal, and only once that separator is COMPLETE does the first
        token of any remaining tag's sequence become legal too. Every other token --
        `)`, `<`, a second `{`, letters -- is unreachable here, which is the actual
        location of the pilot's observed Qwen3 escape (see module docstring
        "History").
        """
        allowed_ids = self._legal_candidates(
            self._separator_candidates, _is_legal_separator_prefix
        )
        mask = self._only_allow(n_vocab, allowed_ids, logits.dtype, mx)
        if _is_legal_separator_complete(self._tail_text):
            first_tokens = list(self._remaining_first_tokens())
            if first_tokens:
                mask[:, mx.array(first_tokens)] = 0.0
        return logits + mask

    def _closing_mask(self, n_vocab: int, logits, mx):
        """While all tags are placed: only the mandatory closer (quote, `]`, `}`) is
        legal, and EOS is legal only once that closer is COMPLETE.
        """
        allowed_ids = self._legal_candidates(
            self._closing_candidates, _is_legal_closing_prefix
        )
        mask = self._only_allow(n_vocab, allowed_ids, logits.dtype, mx)
        if _is_legal_closing_complete(self._tail_text) and self._eos_ids:
            mask[:, mx.array(list(self._eos_ids))] = 0.0
        return logits + mask

    def _legal_candidates(self, candidates: dict[int, str], is_legal_prefix) -> list[int]:
        """Candidate ids whose text keeps `tail_text` a legal prefix -- EXCEPT, once
        `tail_text` already ends in `_MAX_TRAILING_WHITESPACE` or more whitespace
        characters, pure-whitespace candidates are excluded too. Without this bound,
        because whitespace is legal in unlimited amounts by the grammar (real
        indentation varies) and masking never biases among legal choices, a model
        that happens to weight a whitespace token highly at this exact context can
        get stuck repeating it for the rest of the token budget, as observed in a
        live-generation check of this exact fix before it was accepted (the model
        emitted ~1900 consecutive tab tokens and never reached the closing quote).
        This bound is a structural safety limit, not a semantic one: it never touches
        which job tag is chosen (the TAG phase is untouched), only how much
        whitespace padding is tolerated at a structural junction before the model is
        forced toward the actual next required character.
        """
        trailing_ws = _trailing_whitespace_run(self._tail_text)
        allow_more_whitespace = trailing_ws < self._MAX_TRAILING_WHITESPACE
        out = []
        for tid, text in candidates.items():
            if not allow_more_whitespace and _is_pure_whitespace(text):
                continue
            if is_legal_prefix(self._tail_text + text):
                out.append(tid)
        return out

    @staticmethod
    def _only_allow(n_vocab: int, allowed_ids, dtype, mx):
        mask = mx.full((1, n_vocab), RankingConstraint.NEG_INF, dtype=dtype)
        if allowed_ids:
            mask[:, mx.array(list(allowed_ids))] = 0.0
        return mask
