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
configuration in the RBO literature (it puts ~86% of the weight on the top 10 ranks for
a list of 20) and is kept fully configurable
(`configs/experiment.yaml: robustness.rbo_p`).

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
