# Methodological Decisions Log

This is a running log of every non-trivial methodological choice made in this project,
why it was made, and what it is based on. Entries are append-only (never silently
deleted); if a decision is later revised, the old entry is kept and marked
**[SUPERSEDED]** with a pointer to the new entry. All decisions are grounded in the
public JTH sources (`docs/DATASET_NOTES.md`), public literature and general principles
of recommender systems / metamorphic testing / LLM evaluation — never in unpublished or
peer-review-only manuscripts.

---

## D1 — Study scope excludes demographic variables

**Decision**: the primary experiment never sends, trains on, or conditions any subgroup
analysis on the `llm_sex`, `llm_nationality`, `llm_age_bucket`, or any other `llm_*`
demographic/inferred field. Candidate and job profiles shown to the LLM re-ranker use
only four core human-entered professional fields: `skills`, `expertise_area`,
`job_category`, `contract_type`.

**Why**: per the research brief, this study is about *metamorphic robustness of ranking
under semantics-preserving transformations*, not demographic fairness. Including
demographic-adjacent fields would (a) conflate two distinct research questions, and (b)
risk re-identification given the dataset's k=5 anonymity guarantee is defined over
`{zipcode, experience bucket, contract type}`, not over LLM-inferred demographic fields.

**How to apply**: enforced structurally — `src/jth_mr/prompts/builder.py` only ever
reads from an allow-list of fields (`configs/experiment.yaml: candidate_profile_fields`,
`job_profile_fields`), and `src/jth_mr/llm/providers/*` never receive `candidate_id`,
`source`, `salary`, `zipcode`, or any `llm_*` column. See `human_features.py` for the
single place core-field extraction happens.

---

## D2 — Rare-value sentinel handling (REVISED 2026-09-22: covers 3 fields, not just skills)

**Decision**: rare-value sentinel tokens (`_rare_skill_`, `_rare_expertise_area_`,
`_rare_job_category_`) are stripped from parsed field sets *before* any
overlap/matching computation (retriever features, LLM prompt display, monotonicity MR
skill selection) and are **not** treated as a shared value between two entities. A
boolean flag `has_suppressed_rare_<field>` is retained separately per field (not sent
to the LLM in the primary condition) so the information is not silently discarded, only
excluded from matching semantics.

**Why**: verified empirically (`DATASET_NOTES.md` §6) that these are suppression
sentinels for infrequent values redacted for anonymity, not actual value labels. Two
profiles both containing e.g. `_rare_job_category_` share *no* actual semantic
information — counting it as an overlap would be a matching-quality bug, and if it were
ever displayed to the LLM it could suggest an uninterpretable literal string is a real
skill/area/category.

**Revision note**: this decision originally covered only `skills` (the field named in
the task brief). While spot-checking rendered prompts during Phase 14/23, the literal
string `_rare_job_category_` was observed inside a rendered job's `Job category` field,
which prompted a full scan of all four core fields for any `_..._`-shaped token. That
scan found the same pattern on `expertise_area` and `job_category` too (not
`contract_type`, which has too small a vocabulary to need suppression). The
implementation was generalized accordingly; no prompts had been sent to a paid API
before this was caught (only local prompt-generation and audit had run).

**How to apply**: implemented in
`src/jth_mr/features/human_features.py::parse_field_set()` /
`parse_display_tokens()`, driven by `src/jth_mr/data/schemas.py::RARE_VALUE_SENTINELS`,
used consistently in `src/jth_mr/retrieval/*` and `src/jth_mr/prompts/builder.py`. This
is a deliberate deviation from the official JTH baseline's `parse_list()`, which does
not special-case any of these tokens (`DATASET_NOTES.md` §10).

---

## D3 — `process_start_time` and `stage_depth` definitions

**Decision**: `process_start_time` = min over the 11 genuine funnel date columns (see
`DATASET_NOTES.md` §7–8), replicating `binary_splitter.py`'s `min_date` semantics.
`stage_depth` = 0–9 integer derived from the empirically verified funnel order (§7), a
direct lookup on `last_stage_reached`, never a string-sort.

**Why**: task brief explicitly forbids inventing an ordering from alphabetic sorting of
`last_stage_reached` strings, and requires deriving `process_start_time` from the actual
schema rather than assuming field names. Both were verified with two independent
empirical checks (pairwise date ordering, non-null pattern per label) before being
encoded, per `DATASET_NOTES.md` §7.

**How to apply**: `src/jth_mr/data/schemas.py::FUNNEL_STAGE_ORDER` is the single source
of truth for this mapping; all downstream code (splitting, cold-start counts, stage
subgroup analysis) imports from there.

---

## D4 — Splitting unit is the `application_id` row, not the deduplicated (candidate, job) pair

**Decision**: the splitting unit throughout (official-split sanity check, experimental
70/10/20 split, query construction) is one row of `history.csv` (keyed by
`application_id`), i.e. a candidate–job **process**. The 980 duplicated
(candidate_id, job_id) pairs (`DATASET_NOTES.md` §3) are *not* deduplicated or merged.

**Why**: `binary_splitter.py` operates at exactly this granularity (it reads all of
`history.csv`, computes `min_date` per row, and splits by row — it has no dedup step),
and duplicate pairs were confirmed to be genuine repeat events (re-application), not data
corruption. Silently deduplicating would both diverge from the reproducible official
split and discard real signal (a candidate who reapplied is a distinct, informative
event).

**How to apply**: `src/jth_mr/data/split.py` never groups by `(candidate_id, job_id)`;
`src/jth_mr/data/query_builder.py`'s "earliest eligible TEST process" rule (Phase 7)
picks a single `application_id` row per candidate, but this is a per-candidate query
selection, not global deduplication of history.

---

## D5 — Temporally-safe negative sampling for the first-stage retriever

**Decision**: when training the logistic-regression retriever, negative
candidate–job pairs sampled for a positive at time `t` must satisfy
`job.create_date <= t`, and must not duplicate an already-observed positive
interaction for that candidate strictly before `t`. Default `negative_ratio = 5`
(configurable, tuned on the validation split only).

**Why**: verified that the official JTH baseline (`feature_classifier_baseline.py::sample_negs`)
samples negatives uniformly over the *entire* job universe with no temporal filter,
which leaks future jobs into training features (a job created after `t` should never be
a plausible "not relevant" contrast for a query issued at `t`, because it could not have
been shown to the candidate). The task brief explicitly requires avoiding this pattern.
This is an intentional divergence from the official baseline, documented so results are
not misread as a reproduction of the paper's own retriever.

**How to apply**: `src/jth_mr/retrieval/logistic.py::sample_negatives()`. Unit-tested in
`tests/test_no_future_leakage.py`.

---

## D6 — No vacancy-closing date ⇒ eligibility is a necessary, not sufficient, condition

**Decision**: "temporally eligible" jobs for a query at time `t` are defined only as
`job.create_date <= t`. This is documented as an *approximation* — we cannot confirm the
job was still open at `t` — never claimed as certainty. Optional sensitivity filters
(`max_job_age_days` ∈ {365, 730}) are implemented but **disabled by default** and kept
out of the main experiment until validation shows they change conclusions materially
(Phase 25).

**Why**: verified (`DATASET_NOTES.md` §8, §11) that JTH publishes `create_date` for jobs
but no closing/expiry timestamp. Any claim of "the candidate could have seen exactly
these N open jobs" would be unsupported by the data. Age-capping is offered only as a
documented robustness check, not a default assumption.

**How to apply**: `src/jth_mr/data/query_builder.py`; `configs/experiment.yaml:
max_job_age_days: null` by default.

---

## D7 — Primary retriever features use only human-entered fields

**Decision**: the primary first-stage retriever (`src/jth_mr/retrieval/logistic.py`)
uses only pair features derivable from `skills`, `expertise_area`, `job_category`,
`contract_type`, plus an optional purely-temporal recency feature. No `llm_*` column is
used as a retriever feature in the primary experiment.

**Why**: consistent with D1 (no demographic/LLM-inferred conditioning) and with keeping
the "ground truth" candidate pool generation independent of any LLM-derived signal, so
that later comparisons between multiple re-ranking LLMs are not confounded by the fact
that the *pool itself* was partly produced by a (different) LLM (Llama 3.3 70B, per the
official dataset documentation of `llm_*` fields).

**How to apply**: `src/jth_mr/features/human_features.py` is the only feature source for
the primary retriever; `configs/experiment.yaml: retriever.feature_set: human_only`.

---

## D8 — Re-ranking-conditioned population (Population B) is the default for metamorphic experiments

**Decision**: two evaluation populations are defined — (A) end-to-end: all sampled test
queries regardless of retriever performance, and (B) re-ranking-conditioned: only
queries where the held-out target job naturally appears in the retriever's Top-20 (no
forced insertion). All LLM metamorphic-robustness experiments (RQ2, RQ3, RQ5) use
Population B by default; Population A is retained for the effectiveness comparison
(RQ1) so retrieval failure and re-ranking failure are never conflated.

**Why**: explicit task requirement — metamorphic robustness is a property of the
LLM re-ranking step, and mixing in queries where the target was never retrievable in the
first place would attribute retriever failures to the LLM.

**How to apply**: `src/jth_mr/data/query_builder.py` tags every query with
`in_retriever_top20: bool`; all scripts under `10_run_metamorphic_experiment.py` /
`11_evaluate.py` filter on this flag by default, configurable via
`configs/experiment.yaml: evaluation_population`.

---

## D9 — LLM identifiers are opaque, temporary, per-request tokens (`J01`…`J20`)

**Decision**: candidate and job database identifiers are never sent to any LLM
provider. Jobs in a pool are relabeled `J01`–`J20` per request; the mapping is kept only
in local storage alongside the raw response.

**Why**: task brief's explicit privacy requirement, additionally consistent with JTH's
CC BY-NC 4.0 non-reidentification condition — sending deterministic-hash IDs to a
third-party API would be an unnecessary re-identification/data-sharing risk with no
experimental benefit (the ranking task requires no memory of specific IDs across
requests).

**How to apply**: `src/jth_mr/llm/schemas.py::RankingRequest` only carries the four core
professional fields per job/candidate plus the local `J01..J20` tag;
`src/jth_mr/reranking/listwise.py` performs the id↔tag mapping and reverse-maps the
response before any metric is computed.

---

## D10 — `reasoning_effort: none` and no temperature assumption

**Decision**: the OpenAI provider requests `reasoning_effort=none` for `gpt-5.6-luna`
and does **not** hardcode `temperature=0`; instead it probes/reads model capability
metadata at call time and omits unsupported parameters, logging which parameters were
actually accepted.

**Why**: task brief explicitly forbids guessing unsupported API parameters. Reasoning
models on the Responses API have historically had inconsistent support for
`temperature`; rather than assume, the provider must fail closed (omit + log) rather than
send a rejected parameter or silently pretend determinism was achieved.

**How to apply**: `src/jth_mr/llm/providers/openai_provider.py`; every request/response
manifest records the exact parameter set actually sent and any provider-reported
substitutions (e.g., "requested model X, served model Y").

---

## D11 — Metamorphic relations vs. monotonicity are kept in separate families

**Decision**: `src/jth_mr/metamorphic/invariance.py` (semantics-preserving,
presentation-only transformations — MR_JOB_ORDER, MR_CANDIDATE_SKILL_ORDER,
MR_CANDIDATE_FIELD_ORDER, MR_JOB_FIELD_ORDER, MR_SERIALIZATION,
MR_INSTRUCTION_PARAPHRASE, MR_MISSING_REPRESENTATION) is architecturally and
statistically separate from `src/jth_mr/metamorphic/monotonicity.py` (which *does*
change candidate semantics by adding one missing required skill).

**Why**: conflating "the ranking changed even though nothing meaningful changed"
(invariance failure) with "the ranking didn't improve even though the candidate became
strictly more qualified" (monotonicity failure) would answer a different, confounded
question. Task brief explicitly requires this separation.

**How to apply**: separate metric families (`metrics/robustness.py` for invariance vs. a
dedicated `monotonicity_violation_rate` computed only from `monotonicity.py` outputs);
never averaged together in any table.

---

## D12 — RBO with p=0.9 as the primary robustness metric

**Decision**: Rank-Biased Overlap (Webber, Moffat & Zobel, 2010, *"A Similarity Measure
for Indefinite Rankings"*, ACM TOIS) with `p=0.9` is the primary invariance metric.
Kendall's tau, Jaccard@5, Jaccard@10, and Mean Absolute Rank Displacement are secondary.

**Why**: RBO is designed exactly for comparing top-weighted rankings over the same
finite item set with indefinite/partial-list robustness properties, matches the
paper-independent, general recommender-systems/IR literature on rank-list comparison,
and top-weighting is appropriate here because a hiring re-ranker's practical impact is
concentrated in the first few positions. `p=0.9` is a documented, commonly-used
configuration in the RBO literature and is kept fully configurable
(`configs/experiment.yaml: robustness.rbo_p`).

**[CORRECTED 2026-09-23 — see D19]** The sentence originally here claimed p=0.9 "puts
~86% of the weight on the top 10 ranks for a list of 20." That specific number was
wrong (it conflated the top-10 and top-20 cumulative masses). The corrected figures are
in D19: ~65% of cumulative weight is realized by depth 10, ~88% by depth 20, for
p=0.9. This does not change the decision to use p=0.9 — see D19 for why the correction
does not, by itself, motivate revisiting that choice.

**How to apply**: `src/jth_mr/metrics/robustness.py::rank_biased_overlap()`. Uses
Webber et al.'s equal-depth extrapolation term (`+ p^l`) so that two identical rankings
score exactly 1.0 rather than `1 - p^l` — an implementation bug caught during pilot
sanity-checking (repeat-control replicates with a byte-identical ranking were scoring
RBO≈0.878 instead of 1.0 for p=0.9, l=20) and fixed with a regression test
(`tests/test_metrics_robustness.py::test_rbo_identical_rankings_equals_one`).

---

## D13 — Paired bootstrap + Benjamini-Hochberg FDR for statistical inference

**Decision**: the query/candidate is the primary statistical unit (never an individual
ranked job). All source-vs-transformed and MR-vs-repeat-control comparisons use paired
resampling (10,000 bootstrap resamples, 95% CI) and paired permutation tests for
significance; all resulting p-values within a family of comparisons (e.g., "all MRs
tested against the repeat-control baseline") are corrected with Benjamini-Hochberg at
FDR = 0.05.

**Why**: standard, paper-independent practice for offline IR/RecSys evaluation
(bootstrap CIs for ranking metrics: Sakai, *"Evaluating information retrieval and access
tasks"*, 2021; multiple-comparison correction: Benjamini & Hochberg, 1995, JRSS-B) and
directly required by the task brief. Using the query as the unit (rather than pooling
job-level ranks) avoids pseudo-replication, since ranks within one query's list are not
independent observations.

**How to apply**: `src/jth_mr/statistics/bootstrap.py`,
`src/jth_mr/statistics/hypothesis_tests.py`,
`src/jth_mr/statistics/multiple_testing.py`.

---

## D14 — Exact-repeat control is mandatory before interpreting any MR result

**Decision**: before any metamorphic-instability number is reported, an exact-repeat
condition (same prompt, same input, same config, re-sent to the API) is measured on a
stratified subset, and MR-induced instability is always reported *relative to* this
intrinsic-noise baseline (`excess_RBO_loss`, `excess_rank_displacement`), not in
isolation.

**Why**: without this control, any non-determinism intrinsic to LLM sampling (even at
low/no reasoning effort) would be misattributed to the semantics-preserving
transformation itself. This directly operationalizes the task brief's Phase 17/21
requirement and is standard practice in metamorphic testing of stochastic systems
(distinguishing test-induced violations from inherent system noise).

**How to apply**: `scripts/07_generate_prompts.py` includes exact-repeat replicate
generation; `src/jth_mr/metrics/robustness.py` computes both raw and excess-over-repeat
quantities.

---

## D15 — Claim discipline

**Decision**: no output (code comments, logs, table captions, generated text) may use
language implying real-world employment outcomes, causality about internal LLM
mechanisms, demographic unfairness, or psychological mechanisms. Approved vocabulary:
"ranking instability," "metamorphic violation," "robustness failure," "opportunity-
ranking instability," "offline recommendation effectiveness," "sensitivity to
semantics-preserving representation changes."

**Why**: this is offline ranking evaluation on historical, pseudonymized interaction
data with no exposure/impression log — any stronger claim would be unsupported by the
data available. Explicit task-brief requirement (Phase 33).

**How to apply**: enforced by convention across all table/figure generation scripts
(`scripts/13_make_tables_figures.py`) and documentation; reviewed at every milestone.

---

## D17 — Prompt generation is consolidated into one script (07), not split 07/09

**Decision**: `scripts/07_generate_prompts.py` renders and audits the SOURCE prompt and
every metamorphic condition's prompt (all invariance MRs + monotonicity) for a sample in
one pass. `scripts/09_generate_metamorphic_conditions.py` does not re-render anything;
it verifies the MR prompts already on disk are complete and fully audited, and previews
token/cost volume for `scripts/10_run_metamorphic_experiment.py`.

**Why**: every condition for a given query derives from exactly one `CanonicalRequest`
built once from that query's candidate pool. Splitting rendering into two passes (one
for source, one for MRs) would mean re-deriving that same `CanonicalRequest` twice from
disk, risking the two passes silently drifting apart (e.g. if the candidate pool file
changed between runs) and doubling the audit bookkeeping for no benefit -- the audit
engine (metamorphic/audit.py) already requires the source and transformed
`PresentationSpec` to originate from the identical `CanonicalRequest` object in memory.

**How to apply**: `scripts/09_generate_metamorphic_conditions.py` is a read-only
checkpoint/summary step, not a generator; it fails loudly if
`scripts/07_generate_prompts.py` has not been run or if any audit in its output table
did not pass.

## D16 — Package/environment management

**Decision**: Python 3.11+, `pyproject.toml` with `uv` as the preferred resolver/lock
tool. `uv` is not currently installed in the working environment; the project is set up
so `uv sync` works once available, with a documented `pip install -e .` fallback for
environments without `uv`.

**Why**: task brief's explicit preference for a modern reproducible environment; `uv`
was checked and found absent from the current shell (`which uv` → not found), so a
graceful fallback path is documented in the README rather than silently blocking setup.

**How to apply**: `pyproject.toml`, `Makefile: check` target verifies which tool is
available and reports which path was used.

---

# Correction and validation phase (2026-09-23)

After the 30-query pilot completed against `gpt-5.6-luna`, a review of the raw outputs
found several methodological and implementation issues. This section documents each
correction. No new API calls were made to find or fix any of them — all analysis below
uses the cached `gpt-5.6-luna` responses collected during the pilot
(`artifacts/raw_responses/gpt56_luna__*`).

## D18 — No-op metamorphic transformations must not count as valid test cases

**Decision**: every permutation-based invariance MR (`MR_JOB_ORDER`,
`MR_CANDIDATE_SKILL_ORDER`, `MR_CANDIDATE_FIELD_ORDER`, `MR_JOB_FIELD_ORDER`) must
produce a presentation that is byte-different from the source in its intended
dimension, or the case must be explicitly excluded from analysis. Three outcomes are
now distinguished for every audited condition (`AuditResult.status`):

- **PASSED** — a non-identity transformation was possible and was actually applied,
  with no unexpected field changes.
- **NOT_APPLICABLE** — no non-identity transformation was mathematically possible for
  this query (e.g. a candidate with 0 or 1 skill tokens has no non-identity skill-order
  permutation). Not a bug; excluded from analysis; never counted as passed.
- **FAILED** — either an applicable transformation did not actually change anything
  (the random permutation happened to equal the identity — the bug this decision
  fixes), or an unexpected field changed outside the intended dimension. The pipeline
  must not send this prompt to any provider (`run_audit_or_raise` raises).

**Why**: auditing a `PresentationSpec` for "nothing unexpected changed" is necessary
but not sufficient — it says nothing about whether the *intended* thing changed at all.
`random.Random(seed).shuffle()` on a short list (e.g. 4 field names, or a candidate's
2-token skill list) has a non-negligible chance of landing on the identity permutation
purely by chance (1/24 for 4 items, 1/2 for 2 items). A review of the pilot's 293
already-sent MR prompts, re-audited from the saved prompt JSON files (see D23's
`scripts/14_reaudit_prompts.py`, which made zero API calls), found:

| MR | requested | applicable | transformed | not_applicable | **failed (no-op)** |
|---|---|---|---|---|---|
| MR_JOB_ORDER | 90 | 90 | 90 | 0 | 0 |
| MR_CANDIDATE_FIELD_ORDER | 30 | 30 | 27 | 0 | **3** |
| MR_JOB_FIELD_ORDER | 30 | 30 | 28 | 0 | **2** |
| MR_CANDIDATE_SKILL_ORDER | 30 | 22 | 18 | 8 | **4** |
| MR_SERIALIZATION | 30 | 30 | 30 | 0 | 0 |
| MR_INSTRUCTION_PARAPHRASE | 30 | 30 | 30 | 0 | 0 |
| MR_MISSING_REPRESENTATION | 23 | 23 | 23 | 0 | 0 |

9 genuine no-op cases (FAILED) and 8 NOT_APPLICABLE cases (all `MR_CANDIDATE_SKILL_ORDER`,
all candidates with <= 1 skill token) — 17 of 263 audited MR conditions (6.5%) were
invalid for analysis and had been silently included in the original pilot statistics.

**How to apply**:
- `src/jth_mr/metamorphic/invariance.py::permute_non_identity()` replaces the bare
  `random.shuffle`-based `_permute()` for all four permutation MRs going forward: it
  retries with deterministically-derived seeds (`derive_seed(seed, "retry", attempt)`)
  up to 50 times, then falls back to a forced swap of the first differing pair, and
  returns `None` (mapped to `applicable=False`) when `len(items) <= 1`. This makes
  future no-op FAILED cases vanishingly rare (they can now only occur if
  `permute_non_identity`'s own guarantee has a bug, which is unit-tested) and properly
  routes true NOT_APPLICABLE cases.
- `src/jth_mr/metamorphic/audit.py::audit_invariance()` computes `applicable`,
  `transformation_applied`, `source_hash`, and `transformed_hash` directly from
  content hashes of the relevant presentation dimension (not from
  `PresentationSpec.metadata`, which a caller could omit) — see `_dimension_value()` /
  `_dimension_applicable()`.
- The **existing pilot's already-cached responses are NOT discarded or re-requested**.
  Instead, the 9 FAILED cases are marked `INVALID_FOR_ANALYSIS` and excluded from every
  statistical summary (`artifacts/audit/invalid_existing_mr_cases.csv`); the 8
  NOT_APPLICABLE cases were never valid test cases in the first place and are excluded
  the same way. `requires_future_reexecution=True` is recorded for the 9 genuine FAILED
  cases so a future run can specifically target them if the study is ever re-run for
  those (query, MR) pairs; this correction phase does **not** re-execute them (per its
  explicit no-new-API-calls constraint).

---

## D19 — RBO p=0.9 cumulative-weight correction

**Decision**: correct the stated cumulative-weight figures for `p=0.9` (D12 originally
claimed "~86% of the weight on the top 10 ranks for a list of 20", which was wrong).

For the geometric weighting underlying RBO, the cumulative weight realized through
depth `d` is `1 - p^d`. For `p = 0.9`:

- depth 10: `1 - 0.9^10 = 1 - 0.3487 ≈ 0.6513` → **~65%**, not ~86%.
- depth 20: `1 - 0.9^20 = 1 - 0.1216 ≈ 0.8784` → **~88%** (this is the number that was
  mistakenly attributed to depth 10 in the original D12 text).

**Why**: this is a plain arithmetic correction, verified independently
(`1 - 0.9**10 = 0.6513215599`, `1 - 0.9**20 = 0.8784233454`) and now covered by a
regression test (`tests/test_metrics_robustness.py::test_rbo_p09_cumulative_weight_math`).
It does **not** change the decision to use `p=0.9`: the qualitative justification for
`p=0.9` (D12) was that RBO should be meaningfully top-weighted but still let ranks
beyond the top 10 contribute non-negligibly for a 20-item list, which the *corrected*
numbers still support (65% of weight in the top half of the list, the remaining 35%
spread over ranks 11-20, is a defensible middle ground for this task -- not so
top-heavy that ranks 6-20 are irrelevant, not so flat that RBO degenerates toward an
unweighted overlap measure). No change to `configs/experiment.yaml: robustness.rbo_p`
was made or is warranted by this correction alone.

**How to apply**: `docs/METHODOLOGICAL_DECISIONS.md` D12 (annotated in place, not
deleted, per this log's append-only convention); no code changes (the RBO
*implementation* was already mathematically correct -- only the prose description of
its weighting was wrong).

---

## D20 — Permutation-test p-values must never display as exactly zero

**Decision**: `paired_permutation_test()` now reports `p = (b + 1) / (B + 1)` (the
finite-sample-corrected estimator), not the naive `b / B`, where `b` is the count of
permuted statistics at least as extreme as observed and `B` is the number of
permutations. A separate `format_p_value()` helper renders `"p < <min_achievable>"`
for display when `b == 0`, rather than a misleadingly precise `"p = 0.0000"`.

**Why**: with `B = 10,000` permutations, `b / B` can be exactly `0.0` whenever the
observed statistic is more extreme than all 10,000 resampled ones -- which is exactly
what happened for `MR_JOB_ORDER` in the original pilot statistics
(`artifacts/statistics/pilot_gpt56_luna_mr_statistics.csv` showed
`paired_test_p_value = 0.0000`). A permutation test with `B` permutations cannot
resolve a p-value finer than `1/(B+1)` by construction (Davison & Hinkley 1997; North,
Curtis & Sham 2002) -- reporting an exact `0` overstates precision and is not a valid
probability (a true p-value is always strictly positive). The `+1` in numerator and
denominator treats the observed statistic as a member of its own null-reference
distribution, which is the standard, unbiased correction.

**How to apply**: `src/jth_mr/statistics/hypothesis_tests.py`. Benjamini-Hochberg
correction (`multiple_testing.py`) is applied only to these corrected, strictly-positive
raw p-values -- unit-tested (`tests/test_statistics.py`,
`test_permutation_pvalue_never_zero`, `test_bh_adjusted_pvalues_valid`) to confirm
`raw_p > 0`, `adjusted_p > 0`, and `adjusted_p <= 1` always hold.

---

## D21 — Query-level clustering is the statistical unit for MRs with multiple variants per query

**Decision**: `MR_JOB_ORDER` has 3 permuted variants per query (90 raw rankings for 30
queries), and the exact-repeat control has 3 replicates per query (3 pairwise
comparisons per query). These raw per-variant/per-pair observations are **not**
independent statistical units. The primary statistical unit remains the query
(D13) — for any MR with multiple variants, `metric_q,m = mean(metric over all valid
variants of m for query q)` is computed first, and every bootstrap CI, paired
permutation test, and summary statistic operates on the resulting one-row-per-query
table (`n = 30` for the pilot), never on the raw `n = 90` (or however many) rows.

**Why**: the three `MR_JOB_ORDER` permutations of the same query share the same
candidate, the same job pool, and the same underlying model behavior for that
candidate — they are repeated measurements of "how much does this one query's ranking
move under a job-order permutation," not three independent draws of "how much does
job-order permutation destabilize rankings in general." Treating them as 90
independent observations would understate the true sampling variance (pseudo-
replication) and inflate apparent statistical significance -- exactly the mechanism
that produced the spuriously small `MR_JOB_ORDER` p-value in the original pilot
statistics. The same argument applies identically to the repeat-control replicate
pairs (D14/D17's "exact-repeat control" already existed, but its own internal
clustering by query was not accounted for in the original pilot statistics -- this
was an oversight in the initial implementation of D13/D14, not a new methodological
position).

**Method chosen**: mean-over-variants-per-query aggregation (the "preferred main
approach" from the task brief), not cluster bootstrap. Both are valid; mean
aggregation was chosen for simplicity, transparency, and because it makes the
"n_queries vs. n_raw_variants" distinction trivial to report and audit (a cluster
bootstrap's effective sample size is less immediately legible in a results table).

**How to apply**: `src/jth_mr/statistics/clustering.py::aggregate_to_query_level()`,
used by `scripts/11_evaluate.py` (produces both a raw per-variant robustness table AND
a `*_query_level.csv` aggregated table) and `scripts/12_run_statistics.py` (bootstrap
CIs and paired permutation tests run ONLY on the query-level table). Every MR's
statistics row reports `n_queries`, `variants_per_query`, and `n_raw_variant_rows`
separately -- unit-tested
(`tests/test_statistics_clustering.py::test_job_order_variants_clustered_by_query`,
`test_repeat_control_clustered_by_query`).

---

## D22 — Explicit, separate authorization is required before any paid external API call

**Decision**: `scripts/08_run_source_condition.py` and
`scripts/10_run_metamorphic_experiment.py` now require an explicit `--allow-paid-api`
flag before instantiating or calling any provider other than `dummy` (or a
local/free provider such as `ollama`/`mlx`). Without the flag, the scripts still print
the full cost-estimate block (provider, model, pending requests, estimated input/
output tokens, estimated cost, configured budget caps) and then refuse to proceed,
exiting with a clear error naming the missing flag. `--dry-run` continues to work
without the flag (it never calls a provider regardless) and is unaffected.

**Why**: during the initial pilot, real `gpt-5.6-luna` API calls were made in the same
session that built the pipeline, without a separate, explicit, hard-to-miss
authorization step distinct from "the code happens to be capable of calling the API."
The user's own workflow expectation was that the pipeline would stop and wait before
any paid execution. A cost estimate followed by proceeding on the same command is not
a sufficient safeguard against accidental spend (e.g. a script run with the wrong
`--model`, or a forgotten `--dry-run`). A separate, named, opt-in flag that gates
*construction* of a paid provider (not just its invocation) is a stronger and more
legible guarantee: the absence of `--allow-paid-api` is enough to verify, by reading
the command, that no money could have been spent.

**How to apply**: `src/jth_mr/llm/safety.py::require_paid_api_authorization()` is the
single gate function both runner scripts call; `PAID_PROVIDERS = {"openai",
"anthropic"}` names which providers require it. Unit-tested without making any real
API call (`tests/test_llm_safety.py`): blocked-by-default, dummy/local unaffected,
dry-run never reaches the gate, resume logic still skips already-completed requests
regardless of the flag.

---

## D23 — Run-specific artifact provenance; no silently-overwritable generic filenames

**Decision**: every analysis table must be traceable to the exact provider/model/
strategy/sample that produced it. `scripts/11_evaluate.py`, `12_run_statistics.py`,
and `13_make_tables_figures.py` already required `--model` and wrote to
`{which}_{model}_*.csv` as of the prior session's D-series work (see the git history);
this correction phase (a) audited every file under `artifacts/` that predates that
naming convention, (b) archived (never deleted) the ones that are stale or ambiguous,
and (c) added an explicit, non-destructive re-audit tool
(`scripts/14_reaudit_prompts.py`) plus a provenance report generator.

**Why**: the pilot's `artifacts/tables/` directory ended up containing generically-
named files (`pilot_effectiveness.csv`, `pilot_table3_retriever_effectiveness.csv`,
etc.) written at different times by different providers (`DummyProvider` then later
`gpt-5.6-luna`), because those scripts originally wrote to a filename with no model
key. By the time this was investigated, `pilot_table3_retriever_effectiveness.csv`
(last written by the DummyProvider run, mtime 18:59) sat next to
`pilot_gpt56_luna_table3_retriever_effectiveness.csv` (the real, later result, mtime
19:19) with materially different numbers (NDCG@10 0.2496 vs 0.5964) and no filename
signal to tell them apart -- exactly the risk this decision closes off. Root-cause
trace: `artifacts/audit/artifact_provenance.csv` (see `scripts/15_audit_artifacts.py`).

**How to apply**: (1) generic, model-ambiguous filenames produced before this fix are
moved to `artifacts/archive/` with a `README.txt` explaining why, never silently
deleted; (2) `artifacts/audit/artifact_provenance.csv` classifies every artifact file
as `valid_gpt56_luna`, `valid_dummy`, `stale_superseded`, or `unknown_provenance` with
a `reason` column; (3) `src/jth_mr/utils/consistency.py` adds assertions used by the
evaluate/statistics scripts: a single-model table may not contain more than one
`model_id`/`provider`, a ranking must contain exactly the candidate pool's job count
with no duplicates, and a transformed ranking's job set must match its query's source
ranking's job set (never comparing rankings from different models/queries/pools).
Unit-tested in `tests/test_consistency.py` and `tests/test_artifact_provenance.py`.

---

# Final-experiment preparation phase (2026-09-23)

## D24 — RQ5 primary subgroup definitions frozen BEFORE any final-sample GPT result is observed

**Decision**: for RQ5 (whether cold-start candidates, sparse profiles, or deep-funnel
matches are differently affected by metamorphic instability), the PRIMARY subgroup
comparisons for the final 500-query experiment's inferential statistics are frozen, in
advance of running `scripts/08_run_source_condition.py` or
`scripts/10_run_metamorphic_experiment.py` against the final sample, as exactly two
levels per dimension:

| Dimension | Primary levels |
|---|---|
| History | `cold` = 0 prior interactions; `non_cold` = >= 1 prior interaction |
| Profile completeness | `complete` = completeness == 1.0; `incomplete` = completeness < 1.0 |
| Recruitment stage depth | `shallow` = stage_depth in {0, 1, 2}; `advanced` = stage_depth >= 3 |

The original finer-grained groupings already used elsewhere in this project --
`cold_start_group` ∈ {cold, low_history, warm} (D-series query-builder default,
`configs/experiment.yaml: cold_start_thresholds`) and the individual 0-9
`stage_depth` values / the pilot's three-bin `stage_bin` ∈ {shallow, mid, deep}
(`scripts/06_build_experiment_sample.py: STAGE_DEPTH_BINS`) -- are **kept and computed
as before**, but are downgraded to descriptive/exploratory use only for the final run's
primary RQ5 analysis. They remain the basis for the *sampling* stratification (D-series,
unchanged) and for any figure that wants finer resolution, just not for the primary
confirmatory RQ5 comparison.

**Why**: the task brief's claim-discipline principle (D15) and general good practice
for subgroup analysis require pre-registering the comparison groups before looking at
the outcome data that will be split by them -- deciding the grouping *after* seeing
which cut makes a result look stronger (or weaker) is a well-known source of
inflated/spurious findings (researcher degrees of freedom). The original three-level
`cold_start_group` and nine-level `stage_depth` are useful for *description* but would
give a 500-query sample only a few dozen observations in some cells (e.g. `warm` was 29
queries, `stage_depth=7` was 1 query in the final sample -- see
`artifacts/reports/FINAL_EXPERIMENT_PRECHECK.md` §1) -- underpowered and multiple-
comparison-prone for a confirmatory test. Collapsing to two, pre-specified, roughly
interpretable levels per dimension (cold vs. any prior history; fully complete vs. any
missing core field; funnel entry vs. meaningfully progressed) gives each primary
comparison a much larger, more balanced n while still answering RQ5's actual question.

**How to apply**: this decision is recorded before `scripts/11_evaluate.py` or
`scripts/12_run_statistics.py` is ever run against `--which final` results, and before
any `--allow-paid-api` request against the final sample. When those scripts are
extended for the final run's RQ5 analysis, the primary subgroup columns must be:

```python
history_group = "cold" if n_prior_interactions == 0 else "non_cold"
completeness_group = "complete" if profile_completeness == 1.0 else "incomplete"
stage_group = "shallow" if stage_depth <= 2 else "advanced"
```

computed alongside (never replacing) the existing `cold_start_group` / `stage_depth` /
`stage_bin` columns already present in `sample_{which}.parquet`. Any table or figure
reporting a primary RQ5 finding must use `history_group` / `completeness_group` /
`stage_group`; a finer-grained breakdown may still be shown, but only labeled as
descriptive/exploratory, never as the confirmatory comparison.

---

## D25 — Exact-repeat-control primary analysis is the pre-specified 100-query subset, not the larger incidentally-available set

**Decision**: for the final (n=500) experiment, the PRIMARY exact-repeat-control
analysis (and every MR-vs-repeat-control paired comparison built on it) uses exactly
the `repeat_control.final_queries = 100` queries pre-specified by
`configs/experiment.yaml` and selected deterministically by
`determine_repeat_control_queries()` (seed 42). The 23 additional queries that also
happen to have complete 3-replicate repeat data available -- because they overlap
between the pilot and final samples and the pilot's own repeat-control design covered
all 30 pilot queries -- are kept as a clearly labeled SENSITIVITY analysis (n=123),
never as the primary inferential input.

**Why**: `FINAL_GPT56_LUNA_REPORT.md`'s first draft used whatever query-level
repeat-control rows happened to be available in the cache (123) as if that were the
design's own n. That is not wrong data -- the 23 extra queries are genuine, validly
collected repeat measurements -- but it is not what the experiment's own pre-specified
design promised (n=100), and using an incidentally-larger, non-pre-registered set as
the "primary" analysis blurs the line between a planned confirmatory comparison and an
opportunistic one, even though in this case the two happen to agree closely. Restricting
the primary analysis to exactly the pre-specified set is the more defensible default;
the larger set remains useful and is kept, but demoted to sensitivity status.

**Result of recomputing**: primary (n=100) mean RBO = 0.9340 (vs. sensitivity n=123:
0.9311 -- a 0.003 difference). Re-running every MR-vs-repeat-control paired comparison
against the n=100 primary set: **no MR changed its FDR-rejected/not-rejected decision**
relative to the n=123 sensitivity analysis (`MR_CANDIDATE_SKILL_ORDER` remains the sole
non-significant relation in both; the other 6 remain significant in both). See
`artifacts/tables/final_gpt56_luna_repeat100_vs_repeat123_decision_comparison.csv`.

**How to apply**: `scripts/19_repeat_control_100_primary.py` (new; does not modify any
metric, MR, or statistics function -- reuses `bootstrap_mean_ci`,
`paired_permutation_test`, `benjamini_hochberg` unchanged, only restricts which
query-level rows feed the repeat-control side of the comparison).
`FINAL_GPT56_LUNA_REPORT.md` §4/§10's repeat-control numbers should be read as the
n=100 primary values going forward; the n=123 figures remain valid as the sensitivity
check referenced above.

---

# First local model: Qwen3-14B-4bit (MLX) (2026-09-23)

The GPT-5.6 Luna experiment (pilot + final, D1-D25) is frozen and closed as of this
section. Nothing in D1-D25 is changed by what follows. This section documents the
Qwen3-14B integration BEFORE any Qwen experimental result (smoke test, pilot, or
final) has been observed, per this project's standing principle of pre-registering
configuration ahead of results.

## D26 — Qwen3-14B-4bit (MLX) decoding configuration

**Decision**: `gpt-5.6-luna`'s generation parameters are NOT reused for Qwen3. Qwen3
runs with its own officially-documented non-thinking-mode sampling configuration:

| Parameter | Value | Source |
|---|---|---|
| `enable_thinking` | `False` (via chat-template kwarg, not `/no_think` prompt text) | Official Qwen3 usage guidance |
| `temperature` | 0.7 | Official Qwen3 non-thinking-mode recommendation (Hugging Face model card, `Qwen/Qwen3-14B`) |
| `top_p` | 0.8 | same |
| `top_k` | 20 | same |
| `min_p` | 0.0 | same |
| `presence_penalty` | not set (0) | Official guidance frames this as an optional repetition-control knob (0-2), not part of the core non-thinking recipe; left at the library default to avoid introducing an unrequested, undocumented-for-this-task degree of freedom. Not raised even though it is available conceptually, because `mlx_lm.sample_utils.make_sampler` (installed v0.31.3) does not accept it -- only `temp`, `top_p`, `min_p`, `top_k`, and XTC controls are parameters of the sampler itself (presence/frequency/repetition penalties are separate `logits_processors` in this library, not part of `make_sampler`). |
| `max_tokens` | 2048 (matches `configs/models.yaml`'s existing per-model `max_output_tokens` convention, ample for a 20-tag JSON ranking) | project convention |

**Verification against the installed runtime**: `mlx-lm==0.31.3`'s
`mlx_lm.sample_utils.make_sampler(temp, top_p, min_p, min_tokens_to_keep, top_k, ...)`
supports all four officially-recommended parameters natively -- **no discrepancy to
document**; every official value is used exactly as recommended, none substituted or
approximated.

**Why**: this follows the same principle already applied to `gpt-5.6-luna` (D10: use
the model/provider's own documented configuration, do not guess): use Qwen3's own
documented non-thinking-mode recipe, then let the exact-repeat control (D14/D17)
measure whatever intrinsic stochasticity that configuration actually produces for this
task -- rather than either copying GPT-5.6 Luna's settings (a different model, on a
different provider, with `reasoning_effort=none` -- not a comparable concept to
`enable_thinking=False`) or hand-picking new values not grounded in the model's own
documentation.

**`enable_thinking=False` is applied via the chat template, not `/no_think` prompt
text**: `mlx_lm.tokenizer_utils.TokenizerWrapper.apply_chat_template(...,
enable_thinking=False)` forwards this flag directly into the model's own Jinja chat
template (confirmed by reading the installed library's source: the wrapper defaults
`enable_thinking` from `tokenizer.has_thinking` when the caller does not pass it, and
forwards whatever value the caller does pass straight to the template). This means the
experimental prompt text itself (`RankingRequest.rendered_prompt`, i.e.
`CanonicalRequest` + `PresentationSpec` rendered by `prompts/builder.py`) is **byte-
identical to what GPT-5.6 Luna received** -- no `/no_think` marker or any other
Qwen-specific text is injected into it. Verified empirically: feeding a real frozen
final-sample SOURCE prompt (`q_10036`) through this path produced no `<think>...</think>`
content and a directly-parseable `{"ranking": [...]}` JSON object with no schema-
reminder suffix appended to the prompt.

**How to apply**: `src/jth_mr/llm/providers/mlx_provider.py`. The four sampler values
and `enable_thinking=False` are hardcoded as this model's documented defaults (not
read from `configs/models.yaml`, since they are a documented property of the model's
own recommended usage, not a free experimental parameter -- same status as
`gpt56_luna`'s `reasoning_effort: none` being a fixed row in `configs/models.yaml`
rather than a CLI flag).

## D27 — Deterministic per-request seed schedule for local generation

**Decision**: every MLX generation call is preceded by `mx.random.seed(seed)` with a
seed deterministically derived from `(model_key, query_id, condition, variant,
replicate)` via the project's existing `derive_seed()` utility
(`src/jth_mr/utils/seeds.py`, already used for MR_JOB_ORDER's seed schedule and other
per-condition seeding, D-series) -- e.g.
`derive_seed(base_seed, model_key, query_id, condition, variant, str(replicate))`.
**Different exact-repeat replicates of the same query receive different seeds** (never
the same seed reused across replicate=1,2,3), and the exact seed used for a given
response is recorded in that response's raw JSON
(`RankingResponse` gains no new field for this -- the seed is recorded via
`accepted_api_params["mlx_seed"]`, the same field the OpenAI provider already uses to
record which parameters were actually applied to a request).

**Why**: using one identical seed for every exact-repeat replicate would make
"replicate 2" and "replicate 3" perfectly reproduce "replicate 1" by construction
(MLX's sampler is otherwise deterministic given a fixed seed and fixed logits),
artificially forcing RBO=1.0 for every repeat pair and making the exact-repeat control
measure nothing -- exactly the failure mode this decision exists to prevent. Seeding
by `(model_key, query_id, condition, variant, replicate)` and never by model output
keeps the schedule reproducible (any run can recompute the exact seed used for any
past response) while still letting each replicate sample independently, which is what
"exact-repeat control measures intrinsic generation stochasticity" requires.

**How to apply**: `src/jth_mr/llm/providers/mlx_provider.py::MLXProvider.rank()`.
Unit-tested for determinism (same inputs -> same derived seed) and for replicate
independence (different `replicate` -> different seed) in
`tests/test_mlx_provider.py`.

**Implementation addendum (thread safety)**: `scripts/08`/`scripts/10` submit requests
to a `ThreadPoolExecutor` sized for network-bound remote providers
(`api_safety.max_concurrency`). Concurrent Python threads calling generation on the
same shared MLX model instance is not a verified-safe usage pattern for `mlx-lm`, and
local single-GPU inference gets no real throughput benefit from it anyway.
`MLXProvider` therefore serializes its seed-set + generate section under an internal
lock (`self._generation_lock`) so concurrent requests queue safely rather than racing
on `mx.random.seed()` -- without this, two threads could interleave their seed-set
calls and silently break the per-request determinism this decision exists to
guarantee.

## D28 — Targeted constrained decoding for Qwen3 tag-content, as an opt-in technical variant

**Trigger**: the 5-query Qwen3 smoke test (D26/D27) showed 7/60 (11.7%) invalid
rankings, all either a single omitted job tag (6/7) or one omitted tag replaced by a
nonexistent tag, `J21` (1/7) -- never malformed JSON syntax, explanatory text,
duplicates, or truncation (all 7 finished via natural `stop` at ~5% of the 2048-token
budget). Full classification: `artifacts/reports/QWEN3_14B_INVALID_OUTPUT_DIAGNOSIS.md`,
`artifacts/tables/qwen3_14b_smoke_invalid_outputs.csv`.

**Decision**: implement a narrow, hand-built logits-masking constraint
(`src/jth_mr/llm/providers/mlx_constrained_decoding.py::RankingConstraint`) targeting
only the tag-content decision points (which two digits follow the stable `"J"` token,
and whether closing the array is currently allowed), using `mlx-lm`'s generic
`logits_processors` hook -- the only constrained-decoding mechanism the installed
`mlx-lm==0.31.3` provides (no JSON-schema, grammar, or regex constrained decoding is
built in; confirmed by inspecting the installed package and its bundled server). This
is **opt-in** via a new `configs/models.yaml` entry, `qwen3_14b_mlx_4bit_technical`
(`constrained_decoding: true` in `ModelConfig.extra`), not a change to the existing,
frozen `qwen3_14b_mlx_4bit` entry -- identical model weights, prompt, candidate pool,
generation parameters (D26), and seed schedule (D27); only the token-level sampling
distribution at tag-content positions is masked.

**Why a separate model key, not a flag on the same run**: request/cache keys are
`{model_key}__...` (existing convention). A new key gives the technical rerun its own
cache namespace, guaranteeing it can never collide with or overwrite the original
unconstrained smoke-test responses already on disk -- required because this is
explicitly a technical validation, not a new experimental condition on the frozen
model.

**Result** (5-query rerun, same queries, `scripts/08`+`scripts/10 --model
qwen3_14b_mlx_4bit_technical --which final --limit-queries 5`, 60 requests, verified
individually and in aggregate): all 7 originally-invalid responses became valid,
including the specific `J21` hallucination (now impossible by construction, unit-
tested in `tests/test_mlx_constrained_decoding.py`: cannot produce a nonexistent tag,
a duplicated tag, fewer than 20 tags, or a 21st tag). **One new failure appeared that
was not among the original 7**: `q_10128/MR_JOB_FIELD_ORDER` was valid unconstrained
but became invalid constrained -- the constraint masks tokens containing `]` while
tags remain but does not mask `}`, and the model used `}` as an unblocked escape route
to end the response with one tag (`J05`) still unplaced, producing syntactically
invalid JSON (array never closed). Net: 53/60 (88.3%) -> 59/60 (98.3%) valid. The
task's ≥99% target was not fully met; the gap (extend the closing mask to `}`, or
track actual nesting depth rather than character-level bracket detection) is
identified but **not implemented** in this decision -- doing so and re-validating is
left as explicit follow-up work, not silently folded into this run.

**Discipline maintained**: no repair logic was added anywhere by this decision --
`validate_ranking()` and the strict `json.loads()` parse are unchanged; the one new
constrained-run failure is left marked `invalid_ranking`, not patched. No performance
overhead was observed (latency and output-token-count distributions are statistically
indistinguishable between the constrained and unconstrained runs; logits masking adds
no extra forward pass).

**How to apply**: `qwen3_14b_mlx_4bit_technical` is a technical-validation-only model
key. No 30-query pilot, 500-query final run, or any other experimental use may use
this key without a new, separately-documented decision -- and per the diagnosis
report's recommendation, proceeding to the pilot with `qwen3_14b_mlx_4bit`
(unconstrained) or `qwen3_14b_mlx_4bit_technical` (constrained, but short of the
validity target and with an identified unfixed gap) was **not** authorized by this
decision.

## D28 v2 — Closing the `}`/EOS gap: unified premature-termination masking

**Correction of an overclaim**: D28's original text (above) and `RankingConstraint`
v1's own tests stated the constraint proved the decoder "cannot produce fewer than 20
IDs." That claim was **false as stated** -- v1 masked only vocabulary tokens whose
decoded text contained `]`, and the very technical rerun D28 reports on on
(`q_10128/MR_JOB_FIELD_ORDER`) produced a 19-tag response that closed the surrounding
JSON *object* via a `}`-containing token v1 never masked. This section documents the
fix and replaces the overclaim with a corrected, re-verified one -- per this project's
standing practice of amending the log with a new dated entry rather than silently
editing a past claim out of existence.

**Root cause** (found by tokenizing the actual failing response byte-for-byte, not by
inspection alone): after the second digit of the last placed tag, the model chose a
token decoding to `'"\n'` (closes the string, no comma -- contains neither `]` nor
`}`, so it is harmless on its own and v2 does not need to forbid it), then tokens
decoding to `' }\n'` and `'}'` -- both containing `}`, closing the object while the
array was never closed and one tag was still unplaced.

**Decision**: `RankingConstraint` (`src/jth_mr/llm/providers/mlx_constrained_decoding.py`)
now treats `]`, `}`, and EOS as one unified "premature termination" class, masked
identically on every generation step (not only immediately after `"J"`) whenever any
tag remains unused:
- every vocabulary token whose decoded text contains `]` **or** `}` (v1: `]` only);
- every id in `tokenizer.eos_token_ids` -- the exact set `mlx_lm.generate.generate_step`
  itself checks (`token in tokenizer.eos_token_ids`) to decide `finish_reason="stop"`,
  confirmed by reading the installed `mlx-lm==0.31.3` source directly
  (`mlx_lm/generate.py:721,752`) rather than assumed.

Closing becomes legal only once `remaining` is empty. Because digit-level masking can
only ever complete a tag that is still in `remaining` (and removes it immediately on
completion), `remaining == set()` is structurally equivalent to "exactly the 20
expected tags have each been placed exactly once" -- this is no longer left as an
implication to trust: `RankingConstraint.all_tags_emitted_exactly_once()` asserts it
directly, and was checked against every one of the 60 real v2 rerun responses (all 60
satisfied it).

**Semantic-preference preservation (explicitly required and now explicitly tested)**:
masking stays purely additive (`0` for legal ids, `-1e9` for illegal ones) at every
step, in every state -- so among ids that are simultaneously legal (e.g. several
still-unused, in-pool tags), their relative logits, and therefore the model's own
preference ordering among them, are never touched by this constraint.
`tests/test_mlx_constrained_decoding.py::test_legal_tag_logits_are_unmodified_relative_to_each_other`
feeds synthetic random logits through the constraint and asserts every legal id's
logit is numerically identical before and after masking.

**Regression coverage**: 12 tests in `tests/test_mlx_constrained_decoding.py` (up from
7), including a direct reproduction of the exact observed failure
(`test_cannot_escape_via_closing_brace_with_one_tag_remaining`: 19 tags placed via real
token feeding, one tag deliberately left unplaced, `}`/`]`/EOS each independently
asserted impossible) and a direct test of the v1 gap itself
(`test_cannot_close_object_with_brace_while_tags_remain`). Full project suite:
154/154 passing.

**Result**: a third, newly-isolated technical rerun (`qwen3_14b_mlx_4bit_technical_v2`
-- new model key, so neither the original 60 unconstrained responses nor the v1
constrained 60 were touched), same 5 queries, same 60 conditions, same prompts/pool/
generation parameters (D26)/seed schedule (D27): **60/60 (100%) valid**, meeting the
task's pre-registered acceptance bar for proceeding to the 30-query pilot. Latency and
output-token distributions remain statistically indistinguishable from the original
and v1 runs -- the added masking is not a material source of overhead.

**Discipline maintained**: no repair logic was added at any point in this fix;
`validate_ranking()` and the strict `json.loads()` parse remain byte-for-byte
unchanged from before this investigation began.

**How to apply**: `qwen3_14b_mlx_4bit_technical_v2` remains a technical-validation-
only model key, same restriction as `qwen3_14b_mlx_4bit_technical` above. Meeting the
60/60 acceptance bar makes the local MLX/Qwen3 provider technically ready for the
30-query pilot; it does **not** itself authorize running that pilot, which remains a
separate, explicit decision outside this investigation's scope.

# Qwen3 30-query pilot (2026-09-24)

## D29 — Model key and pipeline reuse for the Qwen3 pilot

**Trigger**: the constrained-v2 technical smoke test (D28 v2) was explicitly approved
and the 30-query Qwen3-14B pilot authorized, reusing the same 30 pilot query IDs,
candidate pools, SOURCE inputs, MRs/applicability decisions, exact-repeat design,
metrics, and query-level aggregation already frozen for the GPT-5.6 Luna pilot -- no
methodology change of any kind.

**Decision**: the pilot runs under a fifth, newly-registered model key,
`qwen3_14b_mlx_4bit_constrained_v2` (`configs/models.yaml`) -- identical model
weights/model_id/prompt handling/generation parameters (D26)/seed schedule (D27) to
every other `qwen3_14b_mlx_4bit*` entry, with constrained decoding v2 (D28 v2) always
on. This is deliberately a DIFFERENT key from `qwen3_14b_mlx_4bit_technical_v2` (the
technical-smoke-test key) even though both use the identical provider configuration:
the technical key's cache remains explicitly marked "not for experimental use," and
using a fresh key for the pilot's first real (non-technical) generations keeps that
distinction enforceable rather than relying on discipline alone -- the pilot's 383
responses (90 SOURCE+repeat + ~293 metamorphic, see below) can never collide with, or
be silently mixed into statistics alongside, any of the four prior Qwen3 response sets
(`qwen3_14b_mlx_4bit`, `_technical`, `_technical_v2`).

**Pipeline reuse, not reimplementation**: the existing model-agnostic scripts already
exercised for the GPT-5.6 Luna pilot are reused verbatim, with only `--model
qwen3_14b_mlx_4bit_constrained_v2` changed:
- `scripts/08_run_source_condition.py --which pilot --model qwen3_14b_mlx_4bit_constrained_v2`
  (SOURCE + 3x exact-repeat replicates)
- `scripts/10_run_metamorphic_experiment.py --which pilot --model qwen3_14b_mlx_4bit_constrained_v2`
  (every PASSED/applicable MR condition, including MR_MONOTONICITY, from the already-
  frozen `artifacts/prompts/pilot/*.json` files -- no new prompts generated)
- `scripts/11_evaluate.py --which pilot --model qwen3_14b_mlx_4bit_constrained_v2`
  (effectiveness, per-MR robustness at query level, monotonicity -- reads
  `artifacts/tables/metamorphic_audit_pilot.csv`, which is model-agnostic and was
  never regenerated for Qwen3)
- `scripts/12_run_statistics.py --which pilot --model qwen3_14b_mlx_4bit_constrained_v2`
  (bootstrap CIs, MR-vs-repeat paired comparisons, FDR correction)

No script required a code change to support a new model -- confirms the "add a model
= one models.yaml entry + provider class, no downstream code changes" design goal
(Phase 28) held for a second local model configuration in a row.

**Why Qwen3's own exact-repeat baseline, never GPT's**: GPT-5.6 Luna and Qwen3 use
different provider-native inference regimes (`reasoning_effort=none` vs.
`enable_thinking=False` + temp/top_p/top_k/min_p, D10 vs. D26) with no shared notion of
"equivalent settings" -- each model's intrinsic generation noise is only measurable by
its own exact-repeat replicates. Per-MR robustness for Qwen3 is therefore compared only
against the Qwen3 exact-repeat baseline computed in this same pilot run; the GPT-5.6
Luna pilot's numbers appear in this pilot's report only as a descriptive,
side-by-side table (§8 of the pilot report), never as a statistical comparator.

**How to apply**: `artifacts/reports/QWEN3_14B_PILOT_REPORT.md`. This pilot does not
itself authorize the 500-query final Qwen3 experiment (a separate, explicit decision),
and per its own instructions, an invalid-response rate above 1% requires stopping
before even considering that question.

# Qwen3 constrained-decoding v3 (2026-09-25)

## D30 — Whole-response FSM (v3); `qwen3_14b_mlx_4bit_constrained_v2` reclassified as development/diagnostic

**Trigger**: the 30-query pilot's 4 invalid responses (1.044%, exceeding the 1%
acceptance bar) were all one query (`q_5294`) and all one root cause: the v2 decoder
correctly placed all 20 expected tags every time
(`constraint_all_tags_emitted_exactly_once=True` in all 4 cases) but, once
`remaining` emptied, only masked the `"J"` token (to block a 21st tag) and otherwise
allowed anything -- v2 never specified what the legal continuation actually *is*, only
what a 21st tag looks like. The model used that gap to emit `)`, then `</think>`
(despite `enable_thinking=False`), then a second, unconstrained ranking in lowercase
tags (`"j01"` etc.).

**Decision**: `RankingConstraint`
(`src/jth_mr/llm/providers/mlx_constrained_decoding.py`) is revised in place to v3, a
whole-response finite-state machine. Once `remaining` empties, the decoder tracks a
running `tail_text` of everything generated since, and only allows the next token if
`tail_text + decode(token)` remains a valid prefix of the grammar
`^\s*"\s*\]\s*\}\s*$` (optional whitespace, the tag's closing quote, optional
whitespace, `]`, optional whitespace, `}`, optional trailing whitespace) --
implemented as a character-level scan (`_is_legal_closing_prefix`), not one hardcoded
token sequence, so any BPE segmentation the model's own vocabulary could produce for
that grammar is accepted. EOS is legal only once `tail_text` is a COMPLETE match
(`_is_legal_closing_complete`). Candidate tokens are pre-filtered, once per tokenizer
(cached), to those whose entire decoded text lies in `{'"', ']', '}'} ∪ whitespace` --
every token containing a letter, digit, or other punctuation is categorically
excluded during the closing phase, with no per-case blacklist. This single mechanism
therefore also makes `<think>`, a second `{`, lowercase `j01`-style tags, and
arbitrary punctuation like `)` unreachable, as a direct consequence of the grammar/
charset check rather than enumerated special cases.

**Verified, not assumed**: `"`, `]`, `}` are each confirmed (at `RankingConstraint`
construction, `verify_structural_tokens`, fails loudly otherwise) to be single stable
tokens for the installed Qwen3 tokenizer, matching the same verification discipline
already applied to `"J"` and the digit tokens (`verify_tag_tokenization`, D28).

**Semantic-preference preservation (unchanged discipline, re-tested for v3)**: masking
remains purely additive at every phase, including the new closing-phase mask -- among
legal ids, relative logits are untouched.
`test_legal_closing_tokens_logits_are_unmodified_relative_to_each_other` extends the
v2 test (`test_legal_tag_logits_are_unmodified_relative_to_each_other`, still present
and still passing) to the closing phase.

**Provider-level completion invariant (explicitly requested)**: `MLXProvider.rank()`
(`src/jth_mr/llm/providers/mlx_provider.py`) now computes, for every response
regardless of whether constrained decoding is active,
`response_complete = all_tags_emitted_exactly_once AND valid_json_closed AND
eos_reached_without_trailing_content`, recorded in `accepted_api_params`.
`all_tags_emitted_exactly_once` is derived from the parsed ranking against
`request.expected_tags` (set equality + exact count), not only from the constraint
object, so the field is meaningful even for a hypothetical future unconstrained MLX
run. `valid_json_closed` requires `json.loads` on the FULL stripped response text
(not just its first value) to succeed with a dict containing a `"ranking"` key --
`json.loads` already rejects any trailing content after the JSON object as an "Extra
data" parse error, which is what makes this check also cover "no trailing content"
without a separate string scan. `eos_reached_without_trailing_content` additionally
requires `finish_reason == "stop"` (never `"length"`, i.e. never a truncation-masked
false pass). **`status="ok"` now requires `response_complete` to be true, in addition
to the pre-existing `validate_ranking()` + strict-parse checks** -- a strengthening of
the validity gate, applied uniformly, not a repair of any individual response. No
existing frozen response file (unconstrained, v1, or v2) was edited to add this field
retroactively; it is populated only for responses generated from this point forward.

**`qwen3_14b_mlx_4bit_constrained_v2` reclassified**: the 30-query pilot already run
under this key (`artifacts/reports/QWEN3_14B_PILOT_REPORT.md`) is retroactively
labeled **development/diagnostic, not the final scientific Qwen3 pilot** -- its own
report already documented the 1.044% rate as exceeding the acceptance bar and
recommended against scaling; this decision formalizes that its numbers must not be
carried into later scientific cross-model tables. The response files themselves are
kept, untouched, as the diagnostic record that led to v3.

**Model keys**: two new registry entries (`configs/models.yaml`), both with
`constrained_decoding: true` (now v3 behavior, since the class was revised in place --
same versioning convention as v1->v2):
- `qwen3_14b_mlx_4bit_constrained_v3_technical` -- technical validation only (the
  original 5 smoke-test queries + `q_5294`, the pilot's failing query). Acceptance
  criterion: 100% structurally valid, zero trailing-generation leaks. If not met: stop
  and diagnose, do not proceed to a v3 pilot.
- `qwen3_14b_mlx_4bit_constrained_v3` -- the authoritative pilot key, used only if the
  technical validation passes. Run from scratch (no reuse of any prior Qwen3 response
  set); reuses only the frozen prompts/query IDs/pools/MRs/seed schedule.

**Tooling addendum**: `scripts/08_run_source_condition.py` and
`scripts/10_run_metamorphic_experiment.py` gain a `--only-queries <comma-separated
ids>` flag alongside the existing `--limit-queries N` (Phase 23) -- targets specific
query IDs (needed for `q_5294`, which is not reachable via "first N sorted") rather
than a sorted prefix. Same category of change as `--limit-queries`: a request-set
filter, not a change to frozen prompt/MR generation.

**How to apply**: `artifacts/reports/QWEN3_14B_PILOT_V3_REPORT.md` (or equivalent) once
the technical validation and, if it passes, the v3 pilot are complete. Meeting every
v3 acceptance criterion still does not itself authorize the 500-query final
experiment, which remains a separate, explicit decision.

## D30 (result) — v3 reached, technical validation and authoritative pilot both passed

**What actually shipped, after three more same-day corrections beyond the design
described above** (each falsified by live regeneration of the exact `q_5294` request
before being trusted -- not by unit tests alone, which passed at every intermediate,
still-wrong stage): the BETWEEN-phase separator grammar was corrected from `,"` to
`","` (the tag's own closing quote must come before the comma); an unbounded-
whitespace stall (the model, once, emitted ~1900 consecutive tab tokens and
exhausted the full budget rather than reaching the closing quote) was closed with a
24-character trailing-whitespace cap (`_MAX_TRAILING_WHITESPACE`, a structural bound
that never touches tag selection); and a control-character bug (whitespace tolerated
immediately before/after the boundary quotes, which are inside an open JSON string,
producing unescaped tabs/newlines inside tag strings) was closed by forbidding
whitespace at exactly those two positions while still tolerating it at genuinely
structural gaps. Full account and worked example:
`src/jth_mr/llm/providers/mlx_constrained_decoding.py` module docstring "History".

**Technical validation** (`qwen3_14b_mlx_4bit_constrained_v3_technical`: the 5
original smoke-test queries + `q_5294`, all conditions, 72 requests): **72/72
(100%) valid**, `response_complete=True` on every response, zero `think_tag_detected`
occurrences. Acceptance criterion met.

**Authoritative 30-query pilot** (`qwen3_14b_mlx_4bit_constrained_v3`, run from
scratch, 383 requests): **383/383 (100%) valid**, `response_complete=True` on every
response, zero `think_tag_detected` occurrences, no model reload, flat memory
throughout. `qwen3_14b_mlx_4bit_constrained_v2`'s pilot is confirmed reclassified as
development/diagnostic; this run is the authoritative Qwen3 pilot going forward.

**Discipline maintained**: `validate_ranking()` and the strict `json.loads()` parse
remain byte-for-byte unchanged throughout every correction; nothing was ever
repaired -- each bug was fixed at the decoder level and re-verified against live
generation, never patched after the fact.

**How to apply**: full results in
`artifacts/reports/QWEN3_14B_PILOT_V3_REPORT.md`. Meeting every v3 acceptance
criterion (§14 of that report) does **not** itself authorize the 500-query final
experiment -- that remains a separate, explicit decision, not made here.

# Final Qwen3-14B 500-query experiment (2026-09-24)

## D31 — Final experiment executed under `qwen3_14b_mlx_4bit_constrained_v3`; cross-model comparison added

**Trigger**: the authoritative constrained-v3 pilot (D30) was approved; the final
500-query Qwen3 experiment was authorized under the frozen `qwen3_14b_mlx_4bit_
constrained_v3` configuration -- zero methodology changes from the pilot (same HF
revision, decoder version, generation parameters, seed schedule; same frozen 500
final query IDs, candidate pools, SOURCE inputs, MR transformations/applicability
decisions, RQ5 subgroup definitions, primary n=100 exact-repeat design, metrics, and
query-level statistical procedures already used for GPT-5.6 Luna).

**Cache reuse**: 29 of the 30 pilot query IDs are also in the 500-query final sample;
prompt hashes were verified identical for the overlapping queries (spot-checked
`q_5294`, architecturally guaranteed for the rest since candidate pools/prompts are
built once per query_id, not per sample). Because the request key
(`{model_key}__{strategy}__{query_id}__{condition}__{variant}__rep{replicate}`) does
not distinguish pilot from final, 318 of the pilot's already-generated, already-valid
responses were automatically reused by the existing `already_done()` resumability
check -- no special code was needed, and no GPT response could ever enter this
namespace (disjoint model-key prefixes by construction).

**Result**: 5414/5414 requests valid (100%), `response_complete=True` on every one,
zero `think_tag_detected` occurrences, zero new failure modes, ~10.54 hours total
runtime, no model reload beyond one per script invocation, no memory growth. Full
results: `artifacts/reports/FINAL_QWEN3_14B_REPORT.md`.

**New script**: `scripts/20_cross_model_comparison.py` -- the formal GPT-vs-Qwen
cross-model comparison (Delta_m,MR = RBO_repeat,m − RBO_MR,m per model, paired
query-level comparison of Delta_Qwen,MR − Delta_GPT,MR) did not exist as reusable
code before this task; it applies the project's EXISTING `paired_bootstrap_diff_ci`,
`paired_permutation_test`, and `benjamini_hochberg` functions unmodified to this new
paired quantity -- no new statistical method was introduced. Also fixed a pre-existing
cosmetic bug in `scripts/18_final_deep_analysis.py` (the effectiveness figure
hardcoded the legend label `"GPT-5.6 Luna"` regardless of `--model`, which would have
mislabeled Qwen's own figure); changed to use `args.model` generically.

**Key finding requiring explicit record**: after accounting for each model's own
intrinsic exact-repeat variability, Qwen3-14B shows significantly greater
metamorphic sensitivity than GPT-5.6 Luna for 4 of 7 MRs (MR_JOB_ORDER,
MR_SERIALIZATION, MR_MISSING_REPRESENTATION, MR_JOB_FIELD_ORDER), BH-FDR corrected --
despite Qwen's raw exact-repeat RBO being itself higher (more self-consistent) than
GPT's (0.9665 vs. 0.9340, n=100 primary each). Qwen's SOURCE effectiveness is also
formally below the first-stage retriever on 4/5 metrics (only HitRate@10 not
significant) -- a different qualitative picture from the 30-query pilot, where no
formal SOURCE-vs-retriever test had been run.

**Discipline maintained**: no repair logic anywhere; `validate_ranking()` and the
strict JSON parse remain unchanged; no upstream artifact (prompts, pools, sample, MR
audit) was regenerated; the decoder was not modified during or after the run.

**How to apply**: `artifacts/reports/FINAL_QWEN3_14B_REPORT.md` is now the
authoritative final Qwen3-14B result set. Per the explicit stop condition on this
task, no further model (Gemma, GPT-OSS, another commercial API) was downloaded or
called, and no methodology change was made in response to these results.

# Post-final-experiment corrections (2026-09-25)

Two no-inference corrections to `artifacts/reports/FINAL_QWEN3_14B_REPORT.md`,
performed before adding any further model. No new LLM response was generated (local
or API); both corrections only re-read and re-combined already-cached, already-frozen
query-level tables. Neither changes any methodology, metric definition, sample,
prompt, candidate pool, MR, or the decoder.

## D32 — Effectiveness-vs-robustness wording correction (no numeric result changed)

**Error**: §12 of `FINAL_QWEN3_14B_REPORT.md` stated "GPT is descriptively (and, for
4/5 metrics, formally vs. the retriever) more effective." This was factually wrong.
GPT-5.6 Luna's own paired vs.-retriever comparison
(`final_gpt56_luna_table3_rq1_paired_effectiveness.csv`, computed earlier in the
project, unchanged by this correction) shows **none** of its 5 effectiveness
differences are FDR-significant (`fdr_rejected=False` on all 5 rows). The sentence
appears to have conflated this with **Qwen's own** vs.-retriever result (§4 of the
same report), which correctly IS formally significant on 4/5 metrics -- in Qwen's
case showing Qwen significantly *worse* than the retriever, not GPT better than it.

**Correction**: §12's paragraph is rewritten (in place, with an explicit inline note)
to state plainly: (a) GPT vs. retriever -- no metric is FDR-significant; (b) Qwen vs.
retriever -- significantly worse on HitRate@1/5, MRR, NDCG@10, not significant on
HitRate@10 (this was already correctly stated in §4 and is unchanged); (c) GPT has
descriptively higher effectiveness than Qwen on every metric, but **no formal, paired
GPT-vs-Qwen effectiveness test was performed** anywhere in this project -- §10's
formal cross-model test is about excess RBO loss (robustness), not effectiveness --
so that specific comparison must be described as descriptive, never formal. No number
in any table changed; this was a wording-only error. Checked for the same error in
`FINAL_GPT56_LUNA_REPORT.md` and `README.md`: neither contains it (GPT's own report
already correctly says "formally tested: not significant" for its retriever
comparison) -- no other file required correction.

## D33 — MARD-based repeat-control baseline made consistent with the RBO baseline (n=100 primary)

**Error**: Table 6 (`{which}_{model}_table6_mr_vs_repeat_excess_instability.csv`,
produced by `scripts/18_final_deep_analysis.py`) computed
`excess_rank_displacement = MARD_MR - MARD_repeat` using `MARD_repeat` averaged over
whatever repeat-control rows happened to be cached (123 for the final runs) --
**not** the same pre-specified n=100 primary subset the adjacent RBO-based
`excess_rbo_loss` columns in the same table used (those correctly came from
`scripts/19_repeat_control_100_primary.py`, the D25 fix). This was an internal
inconsistency within one table, not a deliberate design choice, and not a
newly-discovered scientific problem -- both populations were already valid,
already-computed data; they were simply not being paired consistently.

**Correction**: `scripts/19_repeat_control_100_primary.py`'s `analyze()` function now
also computes `mard_mean`, `repeat_control_mard_mean`, and
`excess_rank_displacement_vs_repeat_control` under the exact same `label`-specific
repeat-control population as its existing RBO figures (PRIMARY n=100 or SENSITIVITY
n=123, never mixed). `scripts/18`'s Table 6 was rewritten to read both the RBO- and
MARD-based repeat-control baselines from this single, already-consistent source,
keeping the n=123 sensitivity values alongside every primary n=100 value, clearly
suffixed, never dropped. `scripts/18` now fails loudly (not silently) if
`scripts/19` has not already been run for the requested model.

**Corrected primary baseline**: `MARD_repeat` (Qwen, n=100 primary) = **0.6653**
(previously, Table 6 effectively used 0.6615, the n=123-available mean) -- a 0.0038
absolute difference. (This same fix was applied to `gpt56_luna`'s Table 6 for
project-wide consistency; GPT's primary/sensitivity MARD gap is larger, ~0.06, but
produces no ordering or decision change there either.)

**Verified unchanged**: full project test suite re-run, 173/173 passing. Every
`excess_rank_displacement` value shifted by only the corresponding small,
consistent amount (~0.004 for Qwen); **MR_JOB_ORDER remains, by a wide margin, the
largest excess rank displacement**, and the relative ordering of all 7 MRs is
identical between the n=100 primary and n=123 sensitivity columns, for both models.
No RBO-based result changed at all (Table 6's RBO columns, the primary n=100 MR
significance decisions in §6, the exact-repeat baselines in §5, and the formal
GPT-vs-Qwen excess-RBO-loss comparison in §10/`scripts/20_cross_model_comparison.py`
are entirely MARD-independent and were not touched or re-run by this correction).
**No conclusion in the final report changes.**

**How to apply**: `artifacts/reports/FINAL_QWEN3_14B_REPORT.md` §7 updated in place
with the corrected values and an inline note. Regenerated artifacts:
`final_{gpt56_luna,qwen3_14b_mlx_4bit_constrained_v3}_mr_statistics_repeat100_vs_repeat123.csv`
(now includes MARD columns) and `final_{model}_table6_mr_vs_repeat_excess_instability.csv`
(restructured to the consistent primary100/sensitivity123 form) for both models.

# Gemma 3 12B local-model integration (2026-09-26)

GPT-5.6 Luna and Qwen3-14B (constrained v3) are scientifically frozen. This phase adds
a third local model, through the technical smoke-test stage only. No prompt, pool,
sample, MR, RQ5 definition, metric, or statistical procedure changes; no upstream
artifact regenerated for Gemma.

## D34 — Model artifact verification, mlx-vlm requirement, and generalized constrained decoding

**Target artifact**: `mlx-community/gemma-3-12b-it-4bit`, HF revision (commit)
`86cc6a8dedbc456dd0e4af01a9d09f396f77e558`, base model reference in its own
`config.json`/card metadata is `google/gemma-3-12b-pt` (the pretrained checkpoint the
mlx conversion's metadata points to; the instruction-tuned semantics come from this
being the `-it` conversion, matching the task's target `google/gemma-3-12b-it`).
4-bit quantization (`config.json: quantization.bits=4, group_size=64`), 8.03 GB per
the model card, verified to match actual on-disk size after download (see below).
License: Gemma (custom Google license); the ORIGINAL `google/gemma-3-12b-it` repo is
gated (requires accepting Google's terms), but the `mlx-community` repackaging is
**not** gated (`HfApi().model_info(...).gated == False`, checked directly, not
assumed) -- downloaded anonymously, no HF token configured or required.

**Runtime stack, verified not assumed**: the repo contains `preprocessor_config.json`
and `processor_config.json` (vision-specific files absent from the Qwen3 `mlx-lm`
conversion) and `config.json`'s `architectures` is `["Gemma3ForConditionalGeneration"]`
with a populated `vision_config` -- this is a vision-language conversion, loadable
only through **`mlx-vlm`**, not `mlx-lm`. Confirmed practically: `mlx_lm.load()` on
this repo was never attempted; `mlx_vlm.load()` succeeds (2.47 s) and
`mlx_vlm.generate`/`stream_generate`'s `image` parameter defaults to `None` --
text-only generation is valid, verified by actually running a real frozen prompt
through it (see D-log addendum below) before writing the provider. Added as a new,
separate `gemma` optional dependency group (`pyproject.toml`) so `mlx-lm`-only
(Qwen3) installs never pull in the vision stack (`mlx-vlm>=0.1`, resolved to
`mlx-vlm==0.7.2`).

**Download anomaly (recorded, not silently worked around)**: the first
`snapshot_download()` call reported success but left both safetensors weight files
as dangling blob symlinks (target blob absent) -- `hf-xet`'s chunked-transfer path
failed silently, with no exception and a normal-looking progress bar, leaving only
~1.3 MB of small config/tokenizer files actually on disk out of an expected 8 GB.
Caught by checking actual on-disk size with `du`, not by trusting the library's own
"success" signal. Fixed by re-downloading with `HF_HUB_DISABLE_XET=1` (forcing the
standard HTTP transfer path instead); the resulting 7.5 GB on disk (safetensors:
2.66 GB + 5.37 GB) matches the model card's stated 8.03 GB.

**Chat template, verified via actual `apply_chat_template()` output on a real frozen
prompt, not the template source alone**: `<bos><start_of_turn>user\n{content}
<end_of_turn>\n<start_of_turn>model\n` for a single user turn with
`add_generation_prompt=True`. No genuine system-turn role -- the template would merge
a system message into the first user turn -- but this is **irrelevant to this
project**: `src/jth_mr/prompts/builder.py` has no system-role concept at all, and
`request.rendered_prompt` is always sent as a single user message for every provider
(Qwen3 included) already. `enable_thinking` is not a meaningful concept for Gemma 3
12B (no thinking variant at this size); no template kwarg is needed or passed for it.
EOS: the tokenizer's own `eos_token_ids` reports only `{106}` (`<end_of_turn>`), but
`mlx-vlm`'s actual generation loop stops on `resolve_eos_token_ids(model.config.
eos_token_id, tokenizer)` = the UNION with the model config's `eos_token_id`, giving
`{1, 106}` -- confirmed directly via `tokenizer.stopping_criteria.eos_token_ids`
after `load()`, the library's own ground-truth runtime stop-set, not assumed to equal
`tok.eos_token_ids` alone (which would have been wrong, missing token `1`).

**Tokenizer/tag representation, verified via actual tokenization, not assumed to
match Qwen3**: `"J"`, each digit `0`-`9`, `"`, `,`, `[`, `]`, `{`, `}` are all single,
stable tokens for this tokenizer (GemmaTokenizer, vocab size 262,145). Every tag
`J01`..`J20` tokenizes as exactly 3 tokens (`J`, digit, digit) -- checked both in
isolation and in realistic array context (a full sample `{"ranking": [...]}` string),
matching Qwen3's pattern. This is a genuine empirical finding, not an assumption
carried over from Qwen3.

**Constrained decoding generalized, not reused blindly**:
`src/jth_mr/llm/providers/mlx_constrained_decoding.py`'s `RankingConstraint` is
revised so that (1) `eos_token_ids` is now a required, explicit constructor
parameter -- each provider passes its own runtime's actual authoritative stop-set
(Qwen3: `tokenizer.eos_token_ids`; Gemma: `tokenizer.stopping_criteria.
eos_token_ids`) instead of the constraint reading `tok.eos_token_ids` itself, which
would have been silently wrong for Gemma; and (2) the `"J" + digit + digit`-specific
`AWAIT_D1`/`AWAIT_D2` states and hardcoded single `"J"` token id are replaced by a
generic per-tag TOKEN-SEQUENCE mechanism (`_build_tag_sequences`): each tag's actual
`tok.encode(tag, add_special_tokens=False)` sequence is used, verified prefix-free
across all tags (fails loudly -- not silently -- if any tag's sequence would be an
ambiguous prefix of another's), and a single `TAG` phase tracks partial-sequence
progress generically. This works for any tag length/shape a future tokenizer might
produce, not only the 3-token shape both Qwen3 and Gemma happen to share. The
BETWEEN/CLOSING character-level grammars (already built from decoded token text, not
hardcoded ids) are unchanged.

**Qwen3 non-regression, explicitly verified, not assumed**: `MLXProvider` was updated
to pass `eos_token_ids=tokenizer.eos_token_ids` explicitly (the identical value used
implicitly before this change). Qwen3's full regression suite
(`tests/test_mlx_constrained_decoding.py`, 31 tests) was re-run unchanged against the
generalized code and passes byte-for-byte. The exact `q_5294` live-generation replay
that validated the frozen v3 decoder (D30) was re-run against the generalized code
with the identical derived seed: **identical result** (140 generated tokens, fully
valid, `response_closed_legally=True`) -- the generalization is behavior-preserving
for the already-frozen, published Qwen3 500-query results (D31); nothing about them
is affected by this change.

**Provider architecture**: a new `GemmaProvider`
(`src/jth_mr/llm/providers/gemma_provider.py`), registered under provider name
`"gemma"` in `src/jth_mr/llm/registry.py` -- mirrors `MLXProvider`'s structure
(double-checked-locking model cache, single shared generation lock, `derive_seed()`
schedule, strict local JSON parsing, the D30 `response_complete` invariant) exactly,
so no downstream script (`scripts/08`, `10`, `11`, `12`, `18`, ...) requires any
Gemma-specific branch -- they only ever call `resolve_model(models_cfg, model_key)`
and use the returned `LLMProvider`/`ModelConfig` generically, unchanged. The
`mlx-vlm` dependency is isolated entirely inside this one file. A new
`chat_template_hash` field (the rendered, model-specific chat-template string's own
hash, distinct from `request.prompt_hash`, the frozen prompt's semantic hash) is
recorded in `accepted_api_params` for Gemma responses -- an addition specific to this
provider, not retrofitted onto the frozen Qwen3/GPT response schemas.

## D35 — Gemma 3 generation parameters (frozen before examining any Gemma result)

**Decision**: `temperature=1.0, top_p=0.95, top_k=64, min_p=0.0`
(`GEMMA3_SAMPLING` in `gemma_provider.py`).

**Source**: `generation_config.json` (both the `mlx-community` conversion's and, by
inspection, the upstream default) sets NO sampling defaults at all (only
`bos_token_id`, `eos_token_id`, `pad_token_id`, `cache_implementation`) -- there is no
config-file discrepancy to resolve because there is no config-file recommendation to
compare against. The values above come from the Gemma team's own out-of-band
documented guidance: a Google team member's direct reply on the official
`google/gemma-3-12b-it` HF discussion #25 states "Temperature: 1.0" and "Top_P: 0.95"
as AI Studio's recommended settings for general use, with `top_k` around 64 alongside
`top_p=0.95`, and an explicit note that `top_k=1` (fully greedy) "should generally be
avoided for this type of model." This was cross-checked against independent
secondary summaries citing the identical temp=1.0/top_k=64/top_p=0.95 combination
(no min_p recommendation found anywhere; left at 0.0/disabled, the neutral default,
for the same reason Qwen3's D26 min_p=0.0 was chosen -- no documented reason for a
non-zero value -- not because Qwen3's value was reused).

**Explicitly NOT inherited**: Qwen3's D26 values (temp=0.7/top_p=0.8/top_k=20) are a
different model family's own documented recommendation and are not used here; GPT's
D10 `reasoning_effort=none` has no analog for a local sampling-based model at all.

**Applied uniformly, hardcoded, not a `configs/models.yaml` knob**: same convention
as D26 -- generation policy is a property of "how do we correctly drive this model
family," not a free per-run experimental parameter.

**How to apply**: `src/jth_mr/llm/providers/gemma_provider.py::GEMMA3_SAMPLING`,
passed to every Gemma `rank()` call, frozen before any Gemma-model result (technical
or scientific) was examined.

## D36 — Opt-in PREAMBLE constraint (markdown-code-fence finding, Gemma-only)

**Finding**: the initial Gemma 3 micro-test (`gemma3_12b_mlx_4bit_technical`,
3 requests on `q_10036`) returned `ok=0 invalid=3`. Raw-response inspection showed
all 3 responses began with a markdown code fence, e.g.
`` ```json\n{\n  "ranking": [\n ... `` -- the JSON parser correctly rejected this as
invalid (`Expecting value: line 1 column 1 (char 0)`). Critically,
`accepted_api_params.constraint_all_tags_emitted_exactly_once` and
`constraint_response_closed_legally` were `true` in all 3 cases: the constrained
array itself (the `TAG`/`BETWEEN`/`CLOSING` phases, unchanged from D34) was always
structurally perfect. The failure was entirely confined to the PREAMBLE phase, which
-- for Qwen3, and for Gemma before this decision -- has always been left fully
unconstrained (the model is free to emit anything before its first recognized tag
token). Qwen3 never exhibited this behavior in any prior run.

**Decision**: add an opt-in `constrain_preamble: bool = False` parameter to
`RankingConstraint.__init__` (`mlx_constrained_decoding.py`). When `True`, the
PREAMBLE phase is constrained to the literal frozen JSON-schema prefix
`{"ranking": [ "` via `_PREAMBLE_SEGMENTS = ["{", '"', "ranking", '"', ":", "[", '"']`
(7 segments; the final segment is deliberately the first tag's *opening quote*, not
just the array bracket -- otherwise a bare, unquoted identifier such as `[J01...`
would remain legal, since nothing would yet require a string boundary). Matching is
via new generic `_is_legal_literal_sequence_prefix` /
`_is_legal_literal_sequence_complete(text, segments, trailing_whitespace_ok=True)`
helpers (literal multi-character segment matching, generalizing the existing
single-character BETWEEN/CLOSING checkers). `trailing_whitespace_ok=False` is passed
at all 3 PREAMBLE call sites: the segment list's last element is a string boundary
(the tag's opening quote), and -- per the same string-boundary principle established
during Qwen3's v3 corrections (D30) -- whitespace must never be tolerated immediately
after an opening quote begins a string.

**Default is `False` (Qwen3's exact prior behavior, unchanged)**:
`MLXProvider` (Qwen3) does not pass `constrain_preamble`, so it keeps the fully
unconstrained PREAMBLE it has always had -- zero behavior change, zero risk to any
frozen Qwen3 result. Verified: Qwen3's full 31-test regression suite passes unchanged
after this addition, and a live re-generation of `q_5294` (the same request used to
verify D34) produced a byte-identical 140-token response to the pre-D36 code.
`GemmaProvider` passes `constrain_preamble=True`.

**Verification discipline applied**: two design bugs were caught via pure-Python
logic sanity-checks *before* any tokenizer- or model-dependent test was run: (1) the
segment list was initially written without the final opening-quote segment, which
would have let a bare unquoted identifier follow `[`; (2) the trailing-whitespace
tolerance initially defaulted to `True` for every call site, which would have
wrongly permitted whitespace immediately after the PREAMBLE's final (string-boundary)
segment. Both were fixed before writing any test.

A subsequent 2-test failure in `tests/test_gemma_constrained_decoding.py`
(`test_preamble_constrained_no_whitespace_after_opening_quote`,
`test_preamble_constrained_allows_legal_preamble_and_completes_ranking`) was
diagnosed and found to be a test-helper bug, not a constraint-logic bug: the
`_feed_preamble` test helper fed only 6 of the 7 `_PREAMBLE_SEGMENTS` (omitting the
final opening-quote segment), under-delivering the sequence the constraint actually
requires. Fixed by correcting the helper to feed all 7 segments; all 26 Gemma tests
then pass (including the 3 PREAMBLE tests that had passed throughout: default-off,
markdown-fence-blocking, wrong-key-blocking -- confirming the core mechanism was
correct even while the helper bug was unresolved).

**Live verification**: after the fix, the Gemma technical micro-test
(`gemma3_12b_mlx_4bit_technical`, `q_10036`, 3 replicates) was re-run.
Result: `ok=3 invalid=0 error=0`. All 3 raw responses are clean, fence-free JSON
(e.g. `{"ranking": ["J02", "J01", ...]}`) with `response_complete: true` and all
`constraint_*` fields `true`.

**How to apply**: `src/jth_mr/llm/providers/mlx_constrained_decoding.py`
(`RankingConstraint.__init__`, `_PREAMBLE_SEGMENTS`, `_preamble_mask`,
`_is_legal_literal_sequence_prefix`/`_complete`); `gemma_provider.py`
(`constrain_preamble=True` at construction). Gemma-only; no other provider is
affected.

## D37 — Gemma final-experiment cache namespace kept separate from the pilot (prompt-hash integrity finding)

**Finding (pre-run verification, before any final-sample generation)**: 29 of the
pilot's 30 frozen query IDs are also present in the frozen 500-query final sample
(only `q_14355` is pilot-only). Independently comparing `ranking_request.prompt_hash`
between `artifacts/prompts/pilot/` and `artifacts/prompts/final/` for every
`(query_id, mr_name, variant)` combination present in both found **8 of 304
overlapping combinations have DIFFERENT prompt hashes**, confined exactly to the 3
permutation-based MRs affected by D18's no-op-transformation fix:
`MR_CANDIDATE_FIELD_ORDER` (3/29 mismatched), `MR_CANDIDATE_SKILL_ORDER` (3/21),
`MR_JOB_FIELD_ORDER` (2/29). `source`, `MR_JOB_ORDER` (all 3 seeds), `MR_SERIALIZATION`,
`MR_INSTRUCTION_PARAPHRASE`, `MR_MISSING_REPRESENTATION`, and `MR_MONOTONICITY` show
**zero** mismatches. Cause: the pilot's prompt files were generated before D18's
`permute_non_identity()` fix and were never regenerated afterward (frozen,
historical); the final prompt set was generated after the fix.

**Why this matters**: the response cache's `already_done()` check
(`scripts/08_run_source_condition.py`, `scripts/10_run_metamorphic_experiment.py`)
keys only on `request_id` (`model_key__strategy__query_id__condition__variant__repN`)
and does **not** independently re-verify that a cached response's stored
`prompt_hash` matches what the currently-active prompt file would produce. If
Gemma's final run shared a model key with its pilot (the pattern already used for
GPT-5.6 Luna and Qwen3-14B, `qwen3_14b_mlx_4bit_constrained_v3`/`gpt56_luna`, where
this same 29-query overlap produced legitimate pilot-cache reuse), the cache would
silently serve these 8 stale, pre-fix (no-op) pilot responses as if they were valid
final-sample data for those specific (query, MR) cells -- an error smaller in scope
than, but of the same character as, the exact bug D18 exists to prevent.

**Decision**: `gemma3_12b_mlx_4bit_final` (`configs/models.yaml`) is a **new,
dedicated** cache key, never sharing any cached response with
`gemma3_12b_mlx_4bit_pilot`. Every one of the 5,414 final-design requests is
generated fresh under this key. This is a deliberate, conservative departure from the
GPT/Qwen precedent of reusing one key across pilot and final (which was safe for
those models only because their own pilot-vs-final prompt-hash agreement was not
independently re-verified at this level of granularity before this task) -- it is not
a claim that the GPT/Qwen reuse was wrong, only that this specific risk is now known
and Gemma's final run avoids it by construction rather than by surgical per-file
invalidation. No experimental methodology changes: identical model artifact,
revision, quantization, generation parameters (D35), chat-template handling, and
constrained decoder (D34/D36) as the pilot -- only the cache identity differs.

**How to apply**: any future model's final run that shares 29/30-scale pilot/final
query overlap should repeat this exact prompt-hash cross-check before deciding
whether to share a cache key across pilot and final stages.

## D38 — Three-model (GPT/Qwen/Gemma) cross-model excess-RBO comparison: 21-test FDR family (frozen before any final Gemma result was seen)

**Decision, frozen before processing any Gemma final-experiment output**: with three
scientific model configurations now authoritative (GPT-5.6 Luna, Qwen3-14B, Gemma 3
12B), the primary multi-model robustness inference is the **paired, per-MR,
per-model-pair excess-RBO-loss difference**:

    Delta(model, MR, query) = RBO_repeat(model, query) - RBO_MR(model, query)
    H0: mean_query( Delta(model_B, MR, query) - Delta(model_A, MR, query) ) == 0

for each of the 3 model pairs (GPT vs Qwen, GPT vs Gemma, Qwen vs Gemma) across the 7
MRs = **21 pairwise MR-level comparisons, forming ONE Benjamini-Hochberg FDR family
at alpha=0.05** -- frozen now, before any final Gemma result exists, so the
correction family cannot be retroactively narrowed after seeing which comparisons
turn out significant.

**Procedure (reuses every existing statistical primitive unmodified)**: for each
model pair and MR, the paired analysis uses the intersection of (a) each model's own
pre-specified n=100 primary exact-repeat subset and (b) queries where the MR was
applicable (PASSED the D18 audit) for both models -- computed independently per pair,
never silently padded. `paired_bootstrap_diff_ci` for the 95% CI, `paired_permutation_test`
(sign-flip) for the p-value, `benjamini_hochberg` (alpha=0.05) applied once across all
21 raw p-values together (not per-pair or per-MR separately).

**Relationship to the existing 2-model (GPT-vs-Qwen) analysis**: `scripts/20_cross_model_comparison.py`
and its Table X4 (7-test family, GPT vs Qwen only) remain unmodified and may
continue to be cited as the originally frozen two-model analysis -- that FDR family
is not retroactively merged into the 21-test family. Once the three-model analysis
exists, however, the project's main multi-model inference uses the new 21-test
family, not the older 7-test one.

**How to apply**: a new script generalizing `scripts/20_cross_model_comparison.py`
to 3 models x 7 MRs, producing one 21-row table (model pair, MR, n, diff, 95% CI,
raw p, adjusted p, significance) plus the existing per-model side-by-side tables.
Implemented as `scripts/21_three_model_comparison.py`.

## D39 — Four-model (GPT/Qwen/Gemma/GPT-OSS) cross-model excess-RBO comparison: 42-test FDR family (frozen before starting GPT-OSS technical integration, before any GPT-OSS result exists)

**Decision, frozen before downloading or running GPT-OSS 20B**: with a fourth
scientific model configuration about to be added (GPT-OSS 20B, technical
integration only at this point -- no scientific run yet), the primary multi-model
robustness inference generalizes from D38's 3-model/21-test family to a **4-model,
42-test family**:

    Delta(model, MR, query) = RBO_repeat(model, query) - RBO_MR(model, query)
    H0: mean_query( Delta(model_B, MR, query) - Delta(model_A, MR, query) ) == 0

for each of C(4,2) = **6 model pairs** (GPT-Qwen, GPT-Gemma, GPT-GPTOSS, Qwen-Gemma,
Qwen-GPTOSS, Gemma-GPTOSS) across the 7 MRs = **42 pairwise MR-level comparisons,
forming ONE Benjamini-Hochberg FDR family at alpha=0.05** -- frozen now, before any
GPT-OSS result exists (not merely before its final 500-query run; before its
technical smoke test even begins), so the correction family cannot be shaped by
foreknowledge of which comparisons turn out significant.

**Procedure (identical primitives to D38, reused unmodified)**: for each model pair
and MR, the paired analysis uses the intersection of (a) each model's own
pre-specified n=100 primary exact-repeat subset and (b) queries where the MR was
applicable (PASSED the D18 audit) for both models in that pair -- computed
independently per pair, never a fixed four-way intersection and never silently
padded. `paired_bootstrap_diff_ci` for the 95% CI, `paired_permutation_test`
(sign-flip) for the p-value, `benjamini_hochberg` (alpha=0.05) applied once across
all 42 raw p-values together (not per-pair, per-MR, or reusing the 21-test family's
already-computed adjusted p-values).

**Relationship to the existing 21-test (3-model) and 7-test (2-model) analyses**:
`scripts/20_cross_model_comparison.py` (GPT vs Qwen only, 7-test family) and
`scripts/21_three_model_comparison.py` (GPT/Qwen/Gemma, 21-test family, D38) remain
unmodified and continue to be citable as the previously frozen analyses at their own
scope -- neither is retroactively merged into or superseded within its own family
by the addition of a fourth model. Once GPT-OSS's final 500-query run is complete,
however, the project's **main** multi-model inference uses the new 42-test family,
not the 21-test or 7-test ones.

**How to apply**: a new script generalizing `scripts/21_three_model_comparison.py`
to 4 models x 7 MRs (6 pairs), producing one 42-row table (model pair, MR, n, diff,
95% CI, raw p, adjusted p, significance) plus the existing per-model side-by-side
tables, MR-ordering consistency (now 6 pairwise correlations), and the
effectiveness-vs-robustness summary (4 rows, still no composite score, still no
global ranking). To be implemented once GPT-OSS has a final 500-query result;
**not run during the technical/smoke-test stage**, which produces no scientific
robustness data to compare.

## D40 — GPT-OSS 20B model/runtime verification, harmony chat template, reasoning-effort selection, and constrained-decoding design (technical stage only)

**Model artifact (verified before downloading, not assumed)**: `openai/gpt-oss-20b`
(21B total / 3.6B active MoE parameters, 24 layers, 32 local experts, 4
experts/token, Apache 2.0, not gated, `max_position_embeddings=131072`). Weight
artifact used: `mlx-community/gpt-oss-20b-MXFP4-Q8`
(revision `773a7da77e569019bb0fd17a554b263738d669a3`, verified via
`HfApi().model_info()`, not gated) -- a faithful MLX repackaging of OpenAI's own
native MXFP4 MoE quantization (4.25 bits/parameter for the MoE weights, which are
90%+ of total parameter count; Q8 for the remaining non-MoE layers), **not** an
independent further re-quantization (unlike a "-Q4" variant would be). ~11.2 GB on
disk (3 safetensors shards), verified as real weight data (not a repeat of the
Gemma hf-xet dangling-symlink failure -- downloaded with `HF_HUB_DISABLE_XET=1`
from the start and each blob's size independently checked before any load was
attempted).

**Runtime choice**: `mlx-lm`, the SAME runtime already used for Qwen3-14B --
**not** `mlx-vlm` (GPT-OSS is a text-only MoE checkpoint, unlike Gemma 3's
vision-language checkpoint) and **not** Ollama (the project's original
`gpt_oss_local` placeholder entry assumed Ollama; left untouched, per the same
precedent as Gemma's `gemma_local` placeholder, and superseded by new,
correctly-researched entries). Verified directly, not assumed: the installed
`mlx-lm==0.31.3` already contains `mlx_lm/models/gpt_oss.py` (native architecture
support -- no version bump needed, even though the mlx-community conversion itself
used `mlx-lm==0.27.0`, comfortably older than what's installed).

**Chat template (harmony response format)**: verified by rendering a real message
and decoding the token IDs, not by reading documentation alone. The template
auto-generates a `system` message (model identity, date, `Reasoning: <level>`, and
the three valid channels: `analysis`, `commentary`, `final`) from a `reasoning_effort`
kwarg passed to `apply_chat_template`; no `developer` message is used, since this
project has no separate "tool definitions" content -- `request.rendered_prompt`
goes entirely into a single `user` message, unmodified, exactly the same "our
content goes entirely in the user turn" convention already established for every
other model (D34 item 4). `add_generation_prompt=True` renders the prompt ending at
bare `<|start|>assistant` (open -- the model chooses its own channel at generation
time; there is no documented, officially-supported way to force-skip straight to
the `final` channel via the chat template alone).

**Tokenizer / EOS (verified live, not assumed)**: `tokenizer.eos_token_ids` already
resolves to the full 3-token harmony stop-set (`{200002 <|return|>, 200012 <|call|>,
199999 <|endoftext|>}`) automatically -- the same simple pattern already used for
Qwen3 (`eos_token_ids=tokenizer.eos_token_ids`), unlike Gemma 3's mlx-vlm stack,
which required an explicit union with `model.config.eos_token_id` (D34). All 20 job
tags (`J01`-`J20`) tokenize as exactly 2 tokens each (`J` + one unique combined
2-digit token), verified prefix-free -- no ambiguity, no special-casing needed
beyond the already-generalized `_build_tag_sequences` (D34).

**Reasoning-effort selection**: `reasoning_effort="low"` is the officially
documented minimal setting (there is no "off"/"none" level for GPT-OSS). **Live
pre-integration testing against 5 real frozen SOURCE prompts, unconstrained, found
two genuine problems at this setting, neither assumed from Qwen3/Gemma 3
behavior**:

1. The model reliably opens a short `<|channel|>analysis<|message|>...<|end|>`
   chain-of-thought block before its answer -- short at "low" (tens of tokens),
   but present, violating "do not allow long chain-of-thought generation" in
   spirit even when brief in practice.
2. **More seriously**: unconstrained, the model frequently returns an
   *incomplete* ranking -- filtering down to only the job IDs it judges
   "relevant" by literal keyword matching, rather than all 20 as instructed. One
   of the 5 test queries (`q_10036`, the same one whose blank "Candidate profile:"
   field this project's cold-start-heavy sample intentionally includes) returned a
   completely empty `{"ranking": []}`, reasoning "We don't have candidate profile
   details. So can't rank." Repeats of the same query with different seeds also
   sometimes produced all-20 by the model's own "I'll output all ids arbitrarily"
   reasoning -- inconsistent, not merely under-covered.

**Constrained-decoding design (D34/D36 machinery reused completely unmodified)**:
`constrain_preamble=True` was tested against the exact `{"ranking": []}` failure
case and **eliminates both problems as a single side effect of its existing literal
schema-prefix constraint**: because the model's very first legal tokens are
restricted to the `{"ranking": [ "` character set, it is structurally unable to
emit the `<|channel|>` control token (not in the allowed preamble charset) --
eliminating chain-of-thought leakage **by construction**, a stronger guarantee than
`reasoning_effort` alone provides -- and it cannot close the array before placing
at least one legal tag, eliminating the empty-ranking case. Re-verified against
the same 5 queries with `constrain_preamble=True`: **5/5 valid, all `completed_all_tags=True`,
finish_reason="stop" (clean EOS, never truncated), 67-111 generation tokens each
(2.3-3.0s)** -- faster and more compact than Qwen3 or Gemma 3, since there is no
extended analysis phase to generate through.

**Decision**: `GptOssProvider` (`src/jth_mr/llm/providers/gpt_oss_provider.py`)
uses `constrain_preamble=True` **from the start**, not added reactively after a
smoke-test failure (unlike Gemma's D36 history) -- the failure mode was already
found and fixed during pre-integration live testing, before this provider was
written. `accepted_api_params` additionally records `analysis_channel_detected`
(a live text-scan for `<|channel|>analysis`, expected to always be `False` under
`constrain_preamble=True`; kept as an explicit, verified assertion rather than an
unchecked assumption).

**Generation parameters (D40, frozen before any GPT-OSS scientific result)**:
`temperature=1.0, top_p=1.0, top_k=0 (disabled), min_p=0.0` -- sourced from a direct
OpenAI staff statement on the official `openai/gpt-oss-120b` HF discussion #21:
*"The recommended sampling parameters are temp = 1.0 and top_p = 1"*, with `top_k`
disabled per the reference implementation's convention (matches `mlx-lm`'s own
`top_k=0` = disabled default). `min_p=0.0` for the same reason as D26/D35: no
documented reason for a non-zero value, not copied from another model. **Explicitly
NOT inherited** from Qwen3 (D26: 0.7/0.8/20/0) or Gemma 3 (D35: 1.0/0.95/64/0) --
every value here was independently sourced or verified.

**How to apply**: `src/jth_mr/llm/providers/gpt_oss_provider.py`
(`GPT_OSS_SAMPLING`, `GPT_OSS_REASONING_EFFORT`, `constrain_preamble=True` at
construction); `configs/models.yaml` (`gpt_oss_20b_mlx_technical`,
`gpt_oss_20b_mlx_constrained`). Technical stage only -- no 30-query pilot, no
500-query experiment, per this task's explicit stop condition.

**Addendum -- a real thread-safety finding, found and fixed during this stage**:
the micro-test's first live runs hit `There is no Stream(gpu, N) in current
thread.` (an MLX/Metal error) on 2-4 of the first several concurrent requests
immediately after the provider's very first cold model load in a process (a burst
of `ThreadPoolExecutor` workers becoming runnable at once right after
`_get_model()`'s double-checked lock releases). Investigated directly, not assumed:
reproduced live via `scripts/08`/`scripts/10` on repeated fresh cold starts (100%
reproduction across 2 attempts), but could NOT be reproduced in isolated
single-process repro scripts using the identical locking pattern, the identical
`GptOssProvider` class, and the identical constrained-decoding call across several
attempts -- indicating a narrow, timing-sensitive race specific to the exact moment
a burst of waiting threads unblock together, not a deterministic per-thread
limitation and not something a from-scratch single-call test would ever catch.
Never observed after the initial post-load burst in any run. **Fixed the same way
`OpenAIProvider` already retries a transient 429/5xx** (D-series precedent, same
`tenacity` library already a project dependency): `GptOssProvider.rank()` wraps
generation in a `@retry` block matched narrowly on this exact message text
(`_is_retryable_mlx_stream_race`), up to 5 attempts, exponential backoff --
`retry_count` is recorded honestly in every response (never hidden, never silently
reset to 0). Re-verified live after the fix: a fresh cold-start 3-request micro-test
that previously reproduced the race now completes with 0 visible errors and
`retry_count=1` correctly recorded on the one request that actually needed a retry
-- the race still occurs at the same underlying rate, it is simply no longer a
hard failure. This is an infrastructure retry for a transient local-compute
condition, not a methodology change, and is analogous in kind (not mechanism) to
the double-checked-locking model-load race Qwen3's own technical stage found and
fixed (D27).

## D41 — GPT-OSS's scientific condition is "direct constrained-ranking protocol," not unrestricted low-reasoning generation (clarification, frozen before the pilot)

**Clarification, frozen before any GPT-OSS pilot result is observed**: GPT-OSS uses
the officially supported minimum `reasoning_effort="low"` (D40), but the study's
constrained-output layer (`constrain_preamble=True`, D40) prevents generation of the
harmony `analysis` channel entirely and forces direct structured ranking output from
the first token. **Therefore this experimental condition must be described as
"GPT-OSS under a direct constrained-ranking protocol," not "unrestricted" or
"native low-reasoning generation."** The two are not the same condition: the latter
would still permit a short analysis-channel preamble (as observed unconstrained in
D40's pre-integration testing); the former structurally forbids it.

**This is intentional for the primary experiment and must not be changed after
observing pilot results** — `constrain_preamble=True` stays on exactly as already
frozen in D40, for the same reasons already given there (it also prevents the
empty-ranking failure mode). This entry exists purely to fix the correct
description of the condition being measured, not to change any configuration value.

**How to apply**: whenever GPT-OSS results are reported (pilot, final, cross-model
comparison, the eventual paper), refer to the condition as "GPT-OSS, direct
constrained-ranking protocol (`reasoning_effort=low` + `constrain_preamble=True`),"
not as GPT-OSS's general/native behavior at low reasoning effort. This distinction
matters most when interpreting GPT-OSS's robustness/effectiveness relative to the
other three models: any difference could reflect this protocol choice as well as
the model itself, and neither this document nor any report should imply otherwise
without saying so explicitly.

## D42 — PREAMBLE grammar bug found during the GPT-OSS pilot: intermediate string-interior segments wrongly tolerated leading whitespace (shared module, fixed)

**Finding (30-query GPT-OSS pilot, SOURCE+repeat stage)**: 2 of the first 90
requests (`q_8550`, `q_8860`, both `rep1`) failed JSON parsing with "Invalid
control character" errors. Direct inspection of the raw text showed a literal
newline immediately after the `"ranking"` key's OPENING quote
(`{"\n\nranking":[...`) and, in the second case, additional newlines/tabs in
several other whitespace-tolerant positions including immediately after
`"ranking"` and before its CLOSING quote. Both positions are **inside** the JSON
string the key's opening quote begins -- a raw control character there is invalid
JSON, exactly the class of bug D30 (Qwen3 v3) and D36 (Gemma 3 PREAMBLE) already
established a principle for: whitespace must never be tolerated immediately inside
an open string.

**Root cause**: `_is_legal_literal_sequence_prefix`/`_is_legal_literal_sequence_complete`
(the generic PREAMBLE literal-segment matchers used by `constrain_preamble=True`,
D36) skipped whitespace unconditionally *before every segment*, including segment 2
(`"ranking"`, which begins immediately after segment 1's opening quote -- inside the
string) and segment 3 (the closing quote, which begins immediately after "ranking"
ends -- still inside the string). Only the sequence's own *trailing* boundary
(`trailing_whitespace_ok`) was ever guarded against this; two *intermediate*
string-interior segment boundaries were not. This bug existed in the shared module
since D36 and therefore was equally present for Gemma 3's `constrain_preamble=True`
usage -- **it was never observed in Gemma 3's own 383-request pilot or 5,414-request
final run**, almost certainly because GPT-OSS's officially-recommended
`temperature=1.0, top_p=1.0` (D40 -- no nucleus restriction at all) samples
low-probability whitespace tokens at this exact position far more readily than
Gemma 3's `top_p=0.95` or Qwen3's `top_p=0.8`. This is consistent with, and
plausibly connected to, the smoke-test's separately-noted finding of GPT-OSS having
much lower exact-repeat RBO than the other two local models (D40 §11) -- both point
to the same underlying property (GPT-OSS's fully-open sampling explores far more of
the token distribution than the other models' narrower nucleus settings).

**Decision**: fixed generally, not with a GPT-OSS-specific patch. Both matcher
functions gained a `no_leading_ws_at: frozenset[int]` parameter (segment indices
where leading-whitespace-skip is suppressed because that position is inside an
already-open string); `_PREAMBLE_NO_LEADING_WS_AT = frozenset({2, 3})` marks
`_PREAMBLE_SEGMENTS`'s two affected indices. Default is the empty set, so every
prior call site's behavior is unchanged unless it explicitly opts in -- Gemma 3's
own 3 call sites now also pass `no_leading_ws_at=_PREAMBLE_NO_LEADING_WS_AT`
(the fix applies to the shared function all `constrain_preamble=True` providers use,
not a GPT-OSS-only code path).

**Non-regression, re-verified live after the fix, not merely unit-tested**:
`tests/test_mlx_constrained_decoding.py` (Qwen3): 31/31 passed, unchanged.
`tests/test_gemma_constrained_decoding.py` (Gemma 3): 26/26 passed, unchanged.
`tests/test_gpt_oss_constrained_decoding.py`: 25/26 passed (1 pre-existing N/A
skip), plus 2 new regression tests added for this exact finding
(`test_preamble_no_control_char_leak_before_ranking_key_pilot_regression`,
`test_preamble_constrained_rejects_control_char_after_ranking_quote_live`), both
passing. Since Gemma 3's own scientific results (pilot and final) never actually
exhibited this failure mode in practice (0 occurrences across 5,797 total Gemma
requests), **no Gemma 3 result is affected or requires recomputation** -- this is a
latent-bug fix that happened to matter for GPT-OSS's specific sampling regime, not a
correction to any already-produced, already-reported number.

**How to apply**: `src/jth_mr/llm/providers/mlx_constrained_decoding.py`
(`_is_legal_literal_sequence_prefix`, `_is_legal_literal_sequence_complete`,
`_PREAMBLE_NO_LEADING_WS_AT`, all 3 `_PREAMBLE_SEGMENTS` call sites). The 2 stale
invalid pilot responses (`q_8550`, `q_8860` `rep1`) were removed (never repaired)
so the pipeline's existing resumability mechanism regenerates them fresh under the
corrected decoder -- consistent with "no post-hoc repair," since nothing about an
already-produced malformed string was edited; a fresh generation-time decision was
made instead.

## D43 — GPT-5.6 Luna / Qwen3-14B final cache-integrity correction: prompt_hash added as a required cache-reuse condition

**Finding**: prompted by D37 (the Gemma 3 final pre-run check, which found 8/304
overlapping pilot/final prompt-hash mismatches and led Gemma to use a dedicated,
never-shared final cache key), GPT-5.6 Luna's and Qwen3-14B's own final 500-query
runs were independently audited (`scripts/22_audit_final_cache_integrity.py`) --
unlike Gemma, both of these models' final runs **did** share a cache key with
their own pilot (the pattern documented and accepted at the time, per the original
`FINAL_EXPERIMENT_PRECHECK.md`/`FINAL_QWEN3_14B_REPORT.md`), so this reuse risk was
real and had not previously been checked at the individual-response level.

**Result**: exactly **8 stale responses per model** (16 total), all confined to 3
of the 7 permutation-based MRs (`MR_CANDIDATE_FIELD_ORDER`, `MR_CANDIDATE_SKILL_ORDER`,
`MR_JOB_FIELD_ORDER`) -- the identical 8 (query_id, MR, variant) combinations
already found for Gemma 3 in D37, confirming the issue is a property of the frozen
prompt artifacts (the D18 no-op fix regenerated final prompts with different random
permutations for these specific queries; pilot prompts were never regenerated), not
of any particular model. No SOURCE or `MR_MONOTONICITY` response was ever affected.
Full audit: `artifacts/audit/final_gpt_qwen_stale_cache_audit.csv`.

**Correction**: the 8 stale responses per model were moved (never deleted) to
`artifacts/{raw_responses,rankings}/superseded_stale_cache/` and regenerated fresh
-- Qwen3-14B locally (no cost), GPT-5.6 Luna via 8 real API calls under explicit
paid-API authorization (estimated $0.0022, actual $0.0020, both comfortably within
budget). Re-auditing confirmed 0 stale responses remain for either model.

**Recomputation and impact assessment**: `scripts/11/12/18/19/20/21` were re-run
for both models (effectiveness/monotonicity were unaffected by construction, since
no SOURCE or monotonicity response changed, and Table 3/9's re-run values are
confirmed byte-identical to before). Point-estimate shifts across all recomputed
quantities (per-MR RBO, excess RBO loss, GPT-vs-Qwen 7-test diffs, the 3-model
21-test diffs) are all under 0.003 in magnitude (typically ~0.0001-0.0005) --
consistent with correcting 8 of ~500 (1.6%) data points in 3 of 7 MRs. **Zero FDR
significance decisions changed** in any of: the within-model 7-MR tests (either
model), the GPT-vs-Qwen 7-test family, or the 3-model 21-test family (D38). MR
ordering (Spearman/Kendall, both pairwise and 3-model) is unchanged. **No
substantive conclusion in any prior report changes.** Full before/after comparison:
`artifacts/reports/GPT_QWEN_CACHE_CORRECTION_REPORT.md`.

**Permanent fix (not a one-time patch)**: `already_done()` in both
`scripts/08_run_source_condition.py` and `scripts/10_run_metamorphic_experiment.py`
now requires an explicit `expected_prompt_hash` parameter and treats a cached
response as reusable **only if both** `status == "ok"` **and**
`stored_prompt_hash == expected_prompt_hash` -- request_id equality
(model_key/strategy/query_id/condition/variant/replicate, which already
transitively fixes the seed/generation-parameters/model identity via D27's seed
schedule and the model config itself) is no longer sufficient on its own. A
mismatched-hash cached response is now treated exactly like a missing one: never
silently accepted, always regenerated. `tests/test_cache_integrity.py` (10 tests,
covering both scripts) permanently guards this, including the exact regression
case: same request identifier, different prompt_hash -> not reusable.

**How to apply**: any future run (including GPT-OSS's) that might ever share a
cache key across two artifact-generation stages is now protected by this check
automatically -- no per-model opt-in needed. GPT-OSS's final run nonetheless still
uses a dedicated `gpt_oss_20b_mlx_final` key with zero pilot-response reuse (the
Gemma-style safer strategy, D37), so this check is not expected to reject anything
there, but exists as defense in depth.

## D44 — One invalid GPT-OSS final response: a genuine external sampler mask-violation, not a bug in this project's constraint logic

**Finding**: the GPT-OSS final 500-query run produced exactly 1 invalid response
out of 5,414 (`q_12082`/`MR_INSTRUCTION_PARAPHRASE`, "JSON parse failed") —
correctly caught by the existing `response_complete`/`validate_ranking()` gate,
excluded from analysis, never repaired. Direct inspection of the raw text showed a
single token decoding to the Arabic word "ملكة" injected mid-array, between two
legal tag separators, where only whitespace/comma/quote should be possible.

**Investigated directly, not assumed** (the request is deterministically
reproducible given its frozen seed): live-replayed the exact request with
`RankingConstraint.__call__` instrumented to record, at every generation step, (a)
the token actually sampled, (b) the constraint's resulting phase/`tail_text`, and
(c) whether the specific vocabulary id for "ملكة" (49016) was allowed by the
returned mask. Result: **the mask correctly excluded token 49016 at the exact step
that produced it** (`allowed49016=False`) -- confirmed both that 49016 is correctly
absent from `_separator_candidate_tokens` (the pre-filtered whitespace/quote/comma
candidate set) and that the live per-step mask returned by `__call__` assigned it
`NEG_INF`, yet the sampler selected it anyway. This is the **first observed
instance, across tens of thousands of constrained generations spanning Qwen3
(D28-D30), Gemma 3 (D34/D36), and GPT-OSS (D40/D42) combined, of a sampled token
that the returned mask did not permit.**

**Conclusion**: this rules out a construction bug in this project's masking logic
for this case -- the mask was correct. The failure occurred somewhere in
`mlx-lm`'s/`mlx`'s sampling execution not fully honoring the externally-supplied
`logits_processors` mask at that specific step, external to this codebase. No
further root-cause investigation (which would require instrumenting `mlx-lm`'s or
MLX's own internals) was pursued, given the extreme rarity (1/5,414 = 0.018%,
comparable in order of magnitude to GPT-5.6 Luna's own 4/5,410 = 0.07% unrelated
invalid rate) and that the existing validation gate already caught and correctly
excluded it -- exactly the kind of rare escape this project's "never repair,
always validate downstream" design exists to handle safely.

**Decision**: not fixed (there is nothing in this project's code to fix), not
regenerated (matching the established precedent of GPT-5.6 Luna's own 4 invalid
final-run responses, which were documented and excluded rather than retried), and
explicitly **not treated as a "systematic" failure** warranting a mid-run stop --
a single, non-recurring occurrence, immediately caught and excluded, is
qualitatively different from a repeating pattern. Recorded here as a transparent,
fully-investigated finding for the final report.

**How to apply**: `artifacts/raw_responses/gpt_oss_20b_mlx_final__listwise__q_12082__MR_INSTRUCTION_PARAPHRASE__v1__rep1.json`
(`status="invalid_ranking"`, excluded from all final analyses exactly like any
other invalid response). No code change.

## D45 — Gemini 3.8 Flash: verified API facts, five-model 70-test/50-test analysis plan (frozen before any Gemini result), and generation configuration

**Verified API facts (checked live/documentarily at integration time, 2026-09-28,
not assumed from older Gemini versions)**:

- Stable model ID: `gemini-3.8-flash` (confirmed via `ai.google.dev/gemini-api/docs/models/gemini-3.8-flash`).
- `thinking_level` supports `low`, `medium` (default), `high` for this model;
  `minimal` is documented as unsupported and returns an error for gemini-3.8-flash
  specifically (the SDK's generic `ThinkingLevel` enum includes `MINIMAL` across
  all Gemini models, but this model rejects it).
- Current official SDK: `google-genai==2.25.0` (PyPI, released 2026-09-22) --
  **not** the deprecated `google-generativeai` package. Added as a new
  `gemini_api` optional dependency group (named to avoid visual confusion with
  the unrelated `gemma` extra, the local Gemma 3 12B provider).
- Pricing (standard/paid tier, re-verified against `ai.google.dev/gemini-api/docs/pricing`,
  independently confirming the figures already supplied): input $0.75/1M tokens,
  output $3.75/1M tokens (thinking tokens billed as output), both through
  2026-12-31 (input $1.50/output $7.50 from 2027-01-01). Cached-input pricing
  exists ($0.075/1M through 2026-12-31) but is **not used** in this integration
  (no explicit context caching, per the task's explicit prohibition).
- Structured outputs: supported. `Schema` (the SDK's JSON-schema type) supports
  `min_items`/`max_items` (usable to enforce exactly 20 array elements) and
  `enum` (usable to constrain each array element's value to the 20 supplied
  tags), but has **no `unique_items` field** -- Gemini's structured-output
  schema subset does not support a uniqueness constraint. Not invented; the
  project's existing `validate_ranking()` enforces uniqueness downstream exactly
  as it already does for every other provider.
- Token accounting fields (`GenerateContentResponseUsageMetadata`):
  `prompt_token_count`, `candidates_token_count`, `thoughts_token_count`,
  `cached_content_token_count`, `total_token_count`, plus a `traffic_type` field
  whose value must be `ON_DEMAND` (standard tier) -- `ON_DEMAND_PRIORITY` exists
  as a distinct enum value and is verified absent from every response, confirming
  Priority inference was never used.
- Model/version metadata: `GenerateContentResponse.model_version` and
  `response_id` are both present directly on the response object.
- Reproducibility: `seed` (integer) is a field of `GenerateContentConfig`,
  "best effort," determinism not guaranteed by Google -- documented as a
  limitation, never claimed as guaranteed, and exact-repeat controls are
  unchanged (the project's existing 3-replicate exact-repeat design, not an
  external determinism emulation).

**API surface decision (investigated, not silently chosen)**: Google's current
documentation names the newer **Interactions API** (`client.interactions.create`)
as the generally-recommended surface as of mid-2026, with the older
**generateContent API** (`client.models.generate_content`) documented as
"legacy" but "fully supported." Both surfaces document support for `seed`,
`thinking_level`, and structured output -- so no experimental control forces a
choice either way. However, directly inspecting the installed SDK
(`google-genai==2.25.0`) found a material engineering difference: `generate_content`
is backed by a mature, fully-typed `GenerateContentConfig`/`GenerateContentResponse`/
`GenerateContentResponseUsageMetadata` Pydantic model family with every field this
project needs already present and documented (`model_fields` inspected directly);
`client.interactions.create`'s signature is `(*, request=None, ..., **body: Any)`
-- a generic, untyped passthrough in this SDK version, with no corresponding
`InteractionCreateParams`/typed-request class found anywhere in `google.genai.types`.
**Decision**: use `generate_content`, for reliability and correctness (a
strongly-typed request/response contract, verified field-by-field against the
actual installed library, rather than hand-constructing an untyped request body
from web documentation) -- not because the Interactions API lacks a needed
scientific control, but because the CURRENT SDK's support for it is materially
less mature. Documented here per the explicit instruction to record this
tradeoff rather than silently picking one surface.

**Generation configuration (frozen before any Gemini result is examined)**:
`thinking_level="low"` (the lowest level gemini-3.8-flash actually supports).
Per current Gemini 3.8 migration guidance, `temperature`, `top_p`, and `top_k`
are **not explicitly set** -- the model's own defaults are used, and are
**not** copied from GPT-5.6 Luna, Qwen3-14B, Gemma 3, or GPT-OSS (matching this
project's standing principle, D26/D35/D40, that generation policy is never
inherited across model families). Recorded in every response's
`accepted_api_params` as `sampling_parameters: "model_default"` and
`thinking_level: "low"`. This condition is described as **"Gemini 3.8 Flash with
low thinking under native structured-output generation"** -- never
"non-thinking," since thinking is not disabled, only set to its lowest available
level. No Priority inference, no Batch API, no explicit context caching, no
Google Search/grounding/tools/code execution/file search/URL context -- this is
a text-only ranking experiment.

**Five-model cross-model analysis plan (frozen now, before any Gemini scientific
response is examined -- technical/smoke-test only at this stage)**: with a fifth
model (Gemini 3.8 Flash) about to be added, the primary multi-model robustness
inference generalizes from D39's 4-model/42-test family to a **5-model, 70-test
family**:

    Delta(model, MR, query) = RBO_repeat(model, query) - RBO_MR(model, query)

for each of C(5,2) = **10 model pairs** across the 7 MRs = **70 pairwise
MR-level comparisons, forming ONE Benjamini-Hochberg FDR family at alpha=0.05**,
using paired query-level inference on the common applicable-query intersection
for each pair, exactly the same primitives already used for D38/D39
(`paired_bootstrap_diff_ci`, `paired_permutation_test`, `benjamini_hochberg`) --
reused unmodified. This is the project's main multi-model robustness inference
once Gemini's final n=500 result exists; the previously frozen 42-test (D39),
21-test (D38), and 7-test (D20) families remain unmodified, citable at their own
historical scope.

**Secondary five-model effectiveness family (also frozen now)**: 10 model pairs
x 5 effectiveness metrics (HitRate@1, HitRate@5, HitRate@10, MRR, NDCG@10) =
**50 paired tests, forming its own separate Benjamini-Hochberg FDR family** --
kept fully separate from the 70-test robustness family (never merged, never
sharing a correction). Exact-repeat stability across all five models may be
reported descriptively (means/CIs side by side); no new inferential family is
invented for it at this stage. No composite score, no global model ranking, at
either the four-model or (eventually) five-model scope.

**How to apply**: `src/jth_mr/llm/providers/gemini_provider.py` (once written);
a future `scripts/24_five_model_comparison.py` generalizing
`scripts/23_four_model_comparison.py` to 5 models x 7 MRs (10 pairs, 70 tests)
plus the parallel 50-test effectiveness family -- **not run at this technical/
smoke-test stage**, which produces no scientific robustness data to compare.

## D46 — Missing/invalid-response handling frozen before the Gemini 500-query final run (matched-query-intersection protocol, generalized for all five models)

**Context**: the Gemini pilot (30 queries, 383 requests) produced 3 structurally
invalid responses (duplicate job tag, all on `q_14355`) -- the first live
occurrence of the schema limitation already flagged in D45 (Gemini's `Schema`
type has no `unique_items` field). This is accepted as a genuine model/API-output
failure under the already-frozen "never repair, never resample a structurally
invalid ranking" policy (D13/the project's standing validation discipline,
already exercised for GPT-5.6 Luna's 4 final invalid responses and GPT-OSS's 1,
D44). **No schema, prompt, thinking-level, or sampling change is made in
response to this.**

This entry freezes, in writing, before any Gemini final API call, exactly how
every downstream analysis handles a world in which not every requested response
is valid -- extending the existing per-comparison intersection logic already
implemented in `scripts/20/21/23_*_comparison.py`'s `per_query_delta()` (which
already restricts every delta computation to the intersection of query IDs
present in both the repeat-control and MR query-level tables) into an explicit,
general rule covering every analysis family in this project, not only the
excess-RBO-loss family. None of this is a new statistical method -- it is a
precise, written specification of "exclude, never impute, never resample,
always report the effective n," applied consistently to every table.

**1. Invalid rankings.** A response is invalid if `validate_ranking()` fails for
any reason: duplicate ID, omitted supplied ID, unknown ID, wrong length,
malformed JSON, or any other API/output-format failure. Invalid responses are
(a) never repaired, (b) never resampled merely because the ranking is invalid,
and (c) excluded from every scientific metric that requires that specific
response. Transient 429/5xx/network failures remain governed by the existing,
separate retry policy (`_is_retryable`, D-series precedent) and are not
"invalid rankings" -- a retried request that eventually succeeds contributes a
valid response; one that exhausts retries is recorded as `status="error"` and
is also excluded (it never produced a ranking to evaluate).

**2. SOURCE effectiveness.** A query without a valid SOURCE ranking for a given
model cannot contribute to that model's effectiveness metrics. For any pairwise
cross-model effectiveness comparison, use the intersection of queries with a
valid SOURCE ranking for BOTH models in the pair; report the effective n for
every such test. No imputation, no substitution. The retriever's own ranking is
available for all 500 queries by construction (it is not an LLM response and
cannot be "invalid" in this sense); when comparing a model against the
retriever, restrict to queries where that model has a valid SOURCE ranking, so
the comparison stays paired (same query set on both sides).

**3. Exact-repeat baseline.** The primary repeat-control set remains the
pre-specified n=100 query IDs (D25/D33, unchanged). Per query: 3 valid
replicates -> average all 3 pairwise RBO/Kendall/MARD/Jaccard comparisons into
one query-level value (existing behavior, unchanged); exactly 2 valid
replicates -> use the single valid pair as the query-level estimate; fewer than
2 valid replicates -> the query has no estimable repeat baseline and is excluded
from every analysis requiring a per-query repeat estimate. No replacement
replicates are ever generated. Every final report states, for the repeat-control
set: intended n=100, n with 3 valid replicates, n with exactly 2, n with fewer
than 2, and the resulting effective repeat-baseline n. This rule is encoded
generically (applies identically to all five models, not a Gemini-specific
branch) wherever it is implemented in code.

**4. MR analysis.** For a given MR, a query is included in that MR's analysis
only if: the SOURCE ranking the MR comparison requires is valid, the
transformed (MR) ranking is valid, and the MR was applicable to that query (D18
PASSED, not NOT_APPLICABLE or FAILED). For MR_JOB_ORDER specifically, aggregate
only the valid variants within a query (1, 2, or 3 of its 3 permutations may be
valid) before that query contributes a single query-level value -- never
substitute another variant for an invalid one. Every MR-level report states both
the intended raw variant count and the valid raw variant count, plus the
resulting effective query-level n.

**5. Excess-RBO-loss analysis.** `Delta(model, MR, query) = RBO_repeat(model,
query) - RBO_MR(model, query)` is defined, per model and MR, only for queries
with BOTH a valid query-level repeat estimate (rule 3) AND a valid MR comparison
(rule 4); the paired test runs on exactly that intersection -- this is already
how `per_query_delta()` in scripts/20/21/23 is written, so no code change is
required for the single-model case, only this written confirmation that the
behavior is frozen and intentional, never "subtracting two unrelated global
means." The existing descriptive `mean_repeat_RBO - mean_MR_RBO` summary tables
may continue to be reported alongside, but every inferential (p-value-bearing)
test uses the matched query-level intersection, never the two raw means.

**6. Five-model pairwise robustness family (70 tests).** For every model-pair x
MR comparison, use the intersection of queries where BOTH models have a valid MR
observation (rule 4) AND a valid primary repeat-control observation (rule 3) for
that model. This is exactly `per_query_delta()`'s existing per-model
intersection, paired across the two models via `set(delta_a.index) &
set(delta_b.index)` -- already generic to any two models, requiring no change to
extend from 6 pairs (four models, D39) to 10 pairs (five models). Report the
effective n for every one of the 70 comparisons. No imputation, no replacement
generation, ever.

**Decision**: this is a specification of existing, already-implemented behavior
(scripts/11's exclusion of invalid responses from every query-level table;
`per_query_delta()`'s intersection logic) made explicit and binding before the
Gemini final run, generalized to the 5-model effectiveness family (which is new
code, not yet written) and written down so no ad-hoc choice is made mid-analysis
under the pressure of a partially-invalid dataset. No config, prompt, schema, MR
definition, candidate pool, metric, or statistical procedure changes as a result
of this entry -- it governs bookkeeping around missing data only.

**How to apply**: `scripts/11_evaluate.py` (existing exclusion behavior,
unchanged), `scripts/20/21/23_*_comparison.py` (existing `per_query_delta()`
intersection logic, unchanged, reused by the forthcoming
`scripts/24_five_model_comparison.py`), and a forthcoming formal 50-test
five-model effectiveness comparison (new code) that must join per-query
effectiveness rows by `query_id` on the intersection of valid-SOURCE-ranking
queries for each pair, exactly per rule 2, before computing any paired
difference.

## D47 — Post-hoc cross-model integrity audit: primary repeat-control membership was reconstructed from a model-specific table, not the frozen population (found via a genuine Gemini SOURCE invalidity, fixed, 70-test family recomputed)

**Finding**: after the five-model 70-test/50-test analyses (D45/D46) were
first computed, a requested cross-model integrity audit
(`artifacts/reports/FINAL_CROSS_MODEL_INTEGRITY_AUDIT.md`) found that
`official_repeat_control_ids()` -- present, identically, in
`scripts/20_cross_model_comparison.py`, `scripts/21_three_model_comparison.py`,
`scripts/23_four_model_comparison.py`, and (copied into) the new
`scripts/24_five_model_comparison.py` -- reconstructed each model's primary
n=100 repeat-control query set by sampling from
`sorted(set(eff[model]["query_id"]))`, i.e. that model's own effectiveness
table, rather than from the fixed, model-independent frozen 500-query final
population. `random.Random(seed).sample(population, k)` is a deterministic
function of the *exact* population list (content and order), not merely
"which k of a known universe of IDs" -- removing even one element before
sampling produces an unrelated k-subset. This coincided with the correct
canonical set for every model whose effectiveness table has all 500 rows
(true for GPT-5.6 Luna, Qwen3-14B, Gemma 3 12B, GPT-OSS 20B) but silently
diverged for Gemini 3.8 Flash, whose table has 499 rows because one query's
SOURCE ranking is genuinely invalid and is correctly excluded per D46 rule 2
-- Gemini's analysis-derived set shared only 69/100 IDs with its true,
correctly-generated primary repeat-control set (independently verified: `random.
Random(42).sample(sorted(<full 500-query population>), 100)` exactly equals
Gemini's actual generated repeat-response query IDs, 100/100 match).

**Also found in the same audit**: a separate reporting/aggregation bug in the
integrated report's structural-validity denominators for GPT-5.6 Luna and
Qwen3-14B (5,104 instead of the correct, canonical 5,414) -- caused by
summing only incrementally-new per-manifest request counts, which undercounts
responses reused from these two models' shared pilot/final cache namespace
(unlike Gemma/GPT-OSS/Gemini, which each use a dedicated `_final` cache key).
Corrected to 5,410/5,414 and 5,414/5,414, matching each model's own already-
published D25 primary-n100 figures exactly.

**Fix**: a new canonical helper,
`jth_mr.utils.repeat_control.load_primary_repeat_control_ids()`, loads the
frozen population from `artifacts/manifests/sample_{which}_query_ids.json`
(never from an effectiveness table, robustness table, available response
files, or any other model-specific or validity-dependent source), applies the
unchanged `random.Random(seed).sample(sorted(population), n)` rule, and
asserts the population size and subset membership. `scripts/20/21/23/24_*.py`
were refactored to call it (their local buggy functions kept, renamed
`_unused_official_repeat_control_ids`, as documented historical reference,
never called). 8 new regression tests
(`tests/test_repeat_control.py`) pin the fix, including two integration tests
against this project's own real cached final-run data (Gemini's actual
generated repeat set matches the canonical 100 exactly; GPT-5.6 Luna's 23
extra historical repeat queries, D25, are confirmed present but excluded from
the canonical 100).

**Verification before republishing anything**: every existing output file of
`scripts/20/21/23` was backed up, each script was re-run for real under the
corrected helper, and every output was byte-for-byte diffed against its
backup -- all 14 files identical, confirming the historical two-model,
three-model, and four-model (42-test, D39) families were never affected and
did not need republication; the backups were then restored. The 50-test
effectiveness family (which never depends on `official_repeat_control_ids()`)
was independently diffed byte-for-byte before/after and is also confirmed
unaffected.

**Recomputation of the (unchanged) 70-test family**: same statistic
(`Delta(model, MR, query) = RBO_repeat - RBO_MR`), same paired bootstrap CI,
same permutation test, same single BH-FDR correction over the same 70 tests
-- only the input population for Gemini's repeat-control membership changed.
Significant count: 27/70 -> **31/70**. Exactly 4 significance decisions
changed, all non-significant -> significant (none the other direction): 3 are
direct consequences of corrected Gemini query membership
(`Qwen_vs_Gemini`/`MR_CANDIDATE_FIELD_ORDER`, `Gemma_vs_Gemini`/`MR_CANDIDATE_FIELD_ORDER`,
`GPTOSS_vs_Gemini`/`MR_JOB_FIELD_ORDER`); 1 is an indirect consequence of the
joint BH-FDR adjustment shifting across the corrected family even though its
own n/diff/raw-p are unchanged (`GPT_vs_GPTOSS`/`MR_MISSING_REPRESENTATION`,
a pair not involving Gemini at all). Full before/after, per test:
`artifacts/audit/final_70test_correction_before_after.csv`. A new
substantive finding emerged from the correction: Gemini now shows
significantly *larger* excess RBO loss than GPT-OSS 20B on exactly one MR
(MR_JOB_FIELD_ORDER) -- the only case, across all 70 tests, where Gemini is
the more-disrupted side of a significant comparison; every other significant
Gemini comparison in either direction is smaller-not-larger.

**Decision**: fixed, tests added, historical families independently verified
unaffected (not republished), the 70-test family and the five-model summary
table recomputed under the unchanged methodology, `FINAL_FIVE_MODEL_COMPARISON_REPORT.md`
updated to show only the corrected results (old values retained only in the
audit trail). No model was run, no API call was made, no prompt/pool/metric/
RBO-parameter/statistical-procedure changed, no new hypothesis test was
introduced. This is a correction of an analysis-input bug, not a methodology
change.

**How to apply**: `src/jth_mr/utils/repeat_control.py` (new canonical
helper); `scripts/20/21/23/24_*.py` (refactored to use it);
`tests/test_repeat_control.py` (8 regression tests); full diagnosis and
verification: `artifacts/reports/FINAL_CROSS_MODEL_INTEGRITY_AUDIT.md`,
`artifacts/reports/FINAL_70TEST_CORRECTION_REPORT.md`.








---

## D48 — JBCS revision: design of the new experiments (frozen 2026-12-02, before any new result is analyzed)

**Context**: reviews of an earlier conference version of this study motivated a
revised manuscript for the Journal of the Brazilian Computer Society. The
reviewers asked for (R1) a single, paired estimand and an equivalence test instead of
"invariance by non-rejection"; (R1, R2) separating display position from the temporary
identifier in MR_JOB_ORDER; (R2, R3) controlling decoding temperature; (R2, R3) a
mitigation strategy evaluated with the framework; (R3) more generality. This entry
freezes the design of every new run BEFORE any of its results is looked at. Local
models run first; the commercial models (GPT-5.6 Luna and Claude Haiku 5.5, which
replaces Gemini 3.8 Flash for cost reasons) run afterwards under the same design.

**E1 — repeat control on all 500 queries.** `scripts/08 --repeat-control-n 500`
adds replicates 2-3 for the 400 queries outside the n=100 primary set (800 requests
per model; existing replicates are cache hits). With every query having 3 SOURCE
replicates, the excess-loss estimand is paired over the same queries for every MR
(R1-W1): δ_{m,r}(q) = RBO_repeat(q) − RBO_r(q), where RBO_repeat(q) is the mean of
the 3 pairwise RBOs among {rep1, rep2, rep3} and RBO_r(q) the mean over the MR's
variants of RBO(rep1, variant) (3 variants for MR_JOB_ORDER, 1 otherwise). The
"Excess Sensitivity" Δ_{m,r} = mean_q δ_{m,r}(q) is THE estimand of the revision; the
old unpaired L_{m,r} (Eq. 1 of the earlier version) is retired. The n=100 primary analysis
(D25) stays reproducible: `jth_mr.utils.repeat_control` reads n from the config,
which is unchanged. Caveat: re-running `scripts/11_evaluate.py` on the final models
would now see 500 repeat-control queries in its "all replicates" sensitivity table
(the D25 "repeat123" sensitivity); the earlier version's tables are not regenerated.

**Equivalence (TOST), margin frozen here.** ε is anchored to a minimal, interpretable
perturbation rather than to any observed result: ε = 1 − RBO_{p=0.9}(π, π') where π'
swaps ranks 3 and 4 of a 20-item list, i.e. **ε = 0.027**. Sensitivity margins: swap
of ranks 5-6 (ε = 0.013, strict) and ranks 2-3 (ε = 0.045, lenient). TOST at α = 0.05
is implemented as "the 90% percentile-bootstrap CI of Δ lies inside (−ε, ε)" (10,000
resamples, query = unit), BH-FDR per model over the MRs (separate family from the
difference tests). Each MR × model is classified: *sensitive* (difference significant
and not equivalent), *negligible-but-detectable* (both significant), *practically
invariant* (equivalent, difference not significant), *inconclusive* (neither).

**E2 — greedy decoding (T = 0).** New keys `<final_key>_t00` (only `sampling_override`
differs; `resolve_sampling` in `src/jth_mr/llm/base.py` lets only the temperature
change). Full original design: 500 SOURCE + all MR prompts. Smoke test: three
replicates of q_15166 were byte-identical on all three local models, so at T = 0 the
repeat baseline is 1 by construction and Δ = 1 − RBO_r isolates transformation
sensitivity from sampling noise. Repeat replicates are run on 50 queries only, to
document determinism.

**E3 — temperature sweep.** Grid {0, 0.3, 0.7, 1.0}; each model's native temperature
is already covered by its final key (Qwen 0.7; Gemma 1.0; GPT-OSS 1.0), T = 0 by E2.
New keys: Qwen `_t03`, `_t10`; Gemma `_t03`, `_t07`; GPT-OSS `_t03`, `_t07`. Subset:
the canonical n=100 primary repeat-control queries. Per query: SOURCE × 3,
MR_JOB_ORDER × 3, MR_SERIALIZATION, MR_JOB_FIELD_ORDER, MR_INSTRUCTION_PARAPHRASE.
Only temperature varies; top_p/top_k/min_p stay at each model's documented defaults.

**E4 — order/identifier decomposition (all 500 queries).** New relations in
`invariance.py`, sharing MR_JOB_ORDER's seeds 101/202/303:
MR_JOB_ORDER_FIXED_ID (same permutation, every job keeps its SOURCE tag),
MR_ID_PERMUTATION (source order, each job gets the tag MR_JOB_ORDER(seed) gives it),
MR_NEUTRAL_ID (source order, tags "X" + 2 random digits from 10-99, no ordinal
relation to position). {SOURCE, FIXED_ID, ID_PERM, JOB_ORDER} at one seed is a full
2×2 over (position, tag). Audits verify the intended factor changed and the other did
not. Letter-only neutral codes were tried first and produced invalid outputs on Qwen
and Gemma (context-dependent BPE segmentation of letter trigrams broke the constrained
decoder's per-tag token matching); the "X + two digits" format was valid on 36/36
smoke requests across the three local models. For MR_NEUTRAL_ID only, the output-
format example `"J01".."J20"` is replaced by the first/last displayed codes, otherwise
the instruction would contradict the input; no J-scheme prompt is altered.

**E6 — mitigation: permutation self-consistency (PSC).** Aggregated ranking = Borda
count over k = 4 presentations (ties broken by the lower sum of positions, then by
retriever order). Set A = {SOURCE rep1, MR_JOB_ORDER 101/202/303} (already run); set
B = {SOURCE rep2 (E1), PSC_B_JOB_ORDER 404/505/606} (new, 500 queries). RBO(A, B) is
the repeat stability of the mitigated system; A vs retriever/SOURCE gives its
effectiveness. On a frozen 200-query subset (`artifacts/prompts/revision_psc_subset_
query_ids.json`, `random.Random(derive_seed(42, "D48_psc_subset"))`), each of
MR_SERIALIZATION, MR_JOB_FIELD_ORDER, MR_INSTRUCTION_PARAPHRASE and
MR_CANDIDATE_FIELD_ORDER is applied first and the set-A permutations on top
(PSC_<MR> × seeds 101/202/303, plus the original MR v1 prompt): Δ for the mitigated
system = RBO(A, B) − RBO(A, A_MR). Cost: k = 4 calls per ranking (reported).

**E5 (blind monotonicity) is dropped — the check was already label-blind.** R1-W4
assumed the added skill comes from the held-out ground-truth job. It does not:
`first_valid_monotonicity_case` walks the RETRIEVER order and picks the first pool job
whose skills include one the candidate lacks; the relevance label is never read. In
the final sample this job coincides with the ground-truth job in 17.4% of queries (the
retriever's top-1 is the ground-truth job in 36.6%). The earlier text called it "the target
job", which caused the misreading; the manuscript must say "the counterfactual job
(first retriever-ranked job with an addable skill)".

**Isolation.** E4/E6 prompts live in `artifacts/prompts/revision/` (scripts/26, which
first re-renders all 5,214 original prompts and aborts on any hash mismatch: 0
mismatches); `scripts/10 --which revision` writes to `artifacts/raw_responses_revision/`
and `artifacts/rankings_revision/`, with condition names disjoint from the originals.
E2/E3 use new model keys (separate cache namespaces and per-request seeds).

**Run order (local)**: E1 → E4 → E6 → E2 → E3, model by model, so that the most
important results complete first.

---

## D49 — Djinni sensitivity replication (frozen 2026-12-02, before any Djinni result)

**Why**: R2/R3 asked for evidence beyond one dataset. No second public job dataset with
candidates, postings AND application records under an open license was found (the
CareerBuilder file obtained is a 2020 job-listing-only marketing sample; the LinkedIn
files are scraped postings only, whose platform terms forbid scraping -- neither is
used). The Djinni Recruitment Dataset (English subsets, MIT license, 210,250 candidate
profiles and 141,897 postings, Ukrainian IT market, UNLP 2024) has candidates and
postings with free text but no applications, so it supports a **sensitivity-only
replication**: Δ/TOST exactly as D48, no effectiveness, no monotonicity.

**Design** (`scripts/28_build_djinni_replication.py`): 500 candidates stratified by
Primary Keyword (proportional, largest remainder, seed 42) among profiles with a
Position and a Moreinfo of >= 100 characters; pools = top-20 postings by TF-IDF cosine
(uni+bigrams, sublinear tf, English stop words, min_df=2) between candidate full text
and posting full text, exact-duplicate postings removed, SOURCE = retriever order.
Five rendered fields per side (position, primary keyword/area, experience, English
level, summary = Moreinfo / Long Description truncated at a word boundary within 400
characters). Relations: MR_JOB_ORDER (101/202/303), MR_CANDIDATE_FIELD_ORDER,
MR_JOB_FIELD_ORDER, MR_SERIALIZATION, MR_INSTRUCTION_PARAPHRASE,
MR_MISSING_REPRESENTATION (389/500 applicable); MR_CANDIDATE_SKILL_ORDER is not
applicable (no skill list). Repeat control on all 500 queries (3 replicates). Same
instruction templates, same model keys and decoding as the JTH final runs. Prompts are
~3x longer than JTH (free-text summaries), a deliberate contrast in representation
(structured short fields vs. free text). Outputs go to `*_djinni/` directories.

---

## D50 — Pool-size variation on JTH (K = 10, 40; frozen 2026-12-02, before any result)

R2 criticized the fixed Top-20. On the frozen 200-query PSC subset (D48), K=10 = first
10 jobs of the frozen pool; K=40 = the frozen retriever's top-40, whose first 20 were
verified identical to the frozen top-20 pool for all 200 queries
(`scripts/29_build_poolsize_prompts.py`). Per K: SOURCE x3, MR_JOB_ORDER x3 (seeds
101/202/303), MR_SERIALIZATION, MR_JOB_FIELD_ORDER, MR_INSTRUCTION_PARAPHRASE; query IDs
suffixed "@k10"/"@k40"; K=20 reference = the original final run on the same queries.
Sensitivity (Δ/TOST) only. For K != 20 the output-format example cites the actual range
("J01".."J10"/"J01".."J40") instead of "J01".."J20"; every K=20 prompt is unchanged
(verified against the prompt hashes of all responses recorded so far).

---

## D51 — Crash-safe, resumable runs (2026-12-02; engineering, no effect on results)

Runners 08/10 now write each request's ranking file first and its raw response last,
both atomically (temp file + fsync + os.replace, `jth_mr/utils/atomic_io.py`); the raw
response is the commit marker. A request is skipped on resume only if its raw response
parses, has status ok or invalid_ranking (D46: invalid is a final outcome, never
re-sampled), matches the current prompt hash, and its ranking file parses; anything
else (missing, truncated, transport error, stale prompt) is re-sent. Verified by a
simulated-crash unit check (7/7 cases) and a hard kill (-9) of all local runs followed
by `scripts/resume_local.sh`: 0 corrupt files among 61,091; work resumed from the cache.

---

## D52 — Low-memory execution (2026-12-02; engineering, no effect on results)

At the user's request (machine unusable), local runs switched from 4 parallel chains
(~41 GB wired GPU memory) to one model at a time (`scripts/resume_local.sh` default;
`JTH_PARALLEL=1` restores the old mode), and MLX's freed-buffer cache is capped at 2 GB
(`apply_mlx_memory_limits`, env `JTH_MLX_CACHE_LIMIT_GB`). Neither changes prompts,
sampling, seeds or outputs; only wall-clock time.

---

## D53 — E6 fair baselines (2026-12-10; POST HOC, exploratory, recorded after all E6 results were seen)

**Why.** All E6 data were collected under the frozen D48 design; reading the results
showed that two frozen E6 contrasts compare unlike quantities, so their sign is
largely fixed by construction:

1. *PSC vs single call (effectiveness).* The single-call reference is the SOURCE
   presentation, whose job order IS the retriever order. Through position bias a
   SOURCE call inherits retriever quality (RBO of the output to the retriever order:
   e.g. GPT-5.6 Luna 0.677 with SOURCE vs 0.595 under a random order). PSC aggregates
   three randomly ordered presentations, so "PSC vs SOURCE" measures retriever
   anchoring, not the mitigation.
2. *`psc_vs_single_repeat_gain`.* RBO(A, B) compares two PSC aggregates whose four
   presentations all differ (seeds 101/202/303 vs 404/505/606), against a single-call
   repeat of an IDENTICAL prompt; it is negative by construction.
3. *`PSC_Delta_<MR>`.* RBO(A, B) (different permutations) minus RBO(A, A_MR), where
   A_MR reuses A's permutation seeds; also negative by construction. The design has no
   same-permutation PSC repeat, so the PSC excess sensitivity under the non-order MRs
   is NOT identifiable from the E6 data. The manuscript reports this as a limitation,
   not as a result.

**What is added (`scripts/30_e6_fair_baselines.py`, no new LLM calls).** PSC is also
compared with what it is meant to fix, a single call under an arbitrary order:
MRR vs the mean MRR of the six single permuted calls of sets A/B; stability RBO(PSC_A,
PSC_B) vs RBO between single calls under different random orders (pairs 101-404,
202-505, 303-606). Paired percentile-bootstrap 95% CIs (10,000, seed 42). Outputs:
`artifacts/reports/revision/D53_e6_fair_{means,contrasts}.csv` and per-query files.
The frozen D48 E6 numbers remain in `revision_results.csv` and are reported alongside.

**Result (n = 489–500 queries per model; all CIs exclude 0).** PSC improves on a single
randomly ordered call in MRR (+0.020 Haiku … +0.072 GPT-OSS) and in stability (+0.072
GPT-OSS … +0.112 Gemma RBO), for all five models. It remains below the single SOURCE
call (−0.031 … −0.064 MRR) and below the retriever itself (−0.043 … −0.105 MRR); no LLM
configuration beats the retriever's MRR (0.517–0.521), the best being GPT-5.6 Luna's
SOURCE call (0.526; minus retriever +0.006, 95% CI [−0.023, +0.036]). Status: exploratory; it informs the discussion of
E6 and must be labeled post hoc in the manuscript.

## Note — experiment labels in the JBCS manuscript (2026-12-11)

The manuscript labels the pool-size study (D50) as **E5**. In this log, "E5" refers to the
blind-monotonicity experiment that was dropped in D48; it was never run. All other labels
(E1–E4, E6) are the same in the log, the scripts and the manuscript.
