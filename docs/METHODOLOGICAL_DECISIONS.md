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

