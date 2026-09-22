# JTH Dataset Notes

This document records **only information verified directly from the official public JTH
sources**: the Zenodo record, the `Aunsiels/JTH` GitHub repository, and empirical
inspection of the downloaded CSV files themselves. It is the authoritative reference for
all dataset-related implementation decisions in this project.

Verification date: 2026-09-22.

---

## 1. Provenance

| Item | Value |
|---|---|
| Dataset name | JTH — Job Tracking History |
| Version (per README) | v1.1 |
| GitHub repository | https://github.com/Aunsiels/JTH |
| GitHub commit pinned by this project | `a98d827dfa8b76f76390c4692e700ca484d046c0` (2026-07-16, "Update Zenodo") |
| Zenodo record (version-specific) | https://zenodo.org/records/21390581 |
| Zenodo DOI (this version) | `10.5281/zenodo.21390581` |
| Zenodo concept DOI (all versions) | `10.5281/zenodo.20020465` |
| Zenodo publication date | 2026-07-16 |
| License | CC BY-NC 4.0 (`cc-by-nc-4.0`), confirmed both in the Zenodo record metadata and `vendor/JTH/License.md` |
| Associated paper | Romero, Millet & Behar, *"JTH: A Dataset for Evaluating Cold-Start and Temporal Dynamics in Job Recommendation"*, RecSys '26, DOI `10.1145/3773078.3831846` |

The GitHub repository has no tags/releases; the pinned commit hash above is the sole
version identifier for the code side of the artifact. The dataset itself is versioned
via its own Zenodo DOI, which is authoritative for the data files.

**Scope note on the associated paper.** Per the project's methodological constraints, no
metrics, framework, or terminology from that RecSys '26 paper (or any other
peer-reviewed / unpublished manuscript) is used to design *our* study. The paper is
referenced here only because it is the dataset's own citation, exactly as the public
GitHub README instructs users to cite it — this is dataset attribution, not
methodological borrowing.

---

## 2. Files and checksums

Downloaded from Zenodo record `21390581` on 2026-09-22 via `src/jth_mr/data/download.py`
(discovered dynamically from the Zenodo API, not hardcoded). All checksums below were
verified against the MD5 digests published in the Zenodo record's `files[].checksum` field.

| file | size (bytes) | MD5 (Zenodo) | verified |
|---|---|---|---|
| `candidates.csv` | 19,880,295 | `277c43a8f683726764a76dea1704be67` | ✅ match |
| `jobs.csv` | 2,394,286 | `3c586b3e87b95ed4efac3bcce1a68140` | ✅ match |
| `history.csv` | 2,749,081 | `c2e0b7626f1c010d3eeb12567a7e37f2` | ✅ match |
| `dataset_card.md` | 18,095 | `5b54471b4d0d5775f1f282d1871a01ee` | ✅ match |
| `README.md` (Zenodo copy, 14 bytes, pointer only) | 14 | `cd9028e2c36483376d8b899c7770e355` | ✅ match |

Raw files are stored under `data/raw/` (git-ignored). The full documentation README
lives in `vendor/JTH/README.md` (cloned repo), which is far more complete than the
14-byte Zenodo `README.md` stub.

---

## 3. Actual row counts and identifier integrity (empirically verified)

| entity | rows | unique IDs |
|---|---|---|
| `candidates.csv` | 37,554 | 37,554 (`candidate_id` is a unique key) |
| `jobs.csv` | 6,011 | 6,011 (`job_id` is a unique key) |
| `history.csv` | 42,288 | 42,288 unique `application_id`; **41,308 unique (candidate_id, job_id) pairs** |

- `history.candidate_id` ⊆ `candidates.candidate_id`: **100%** referential integrity.
- `history.job_id` ⊆ `jobs.job_id`: **100%** referential integrity.
- **980 duplicated (candidate_id, job_id) pairs** exist in `history.csv` (i.e., the same
  candidate applied to the same job more than once, each with its own `application_id`
  and its own dates). Inspection of examples shows these are genuine repeat events
  (e.g., two "Application Made" records a few days apart), not data corruption.
  **Decision**: this project treats each `application_id` row as an independent
  candidate–job *process* (matching the row granularity actually used in the dataset),
  not a deduplicated (candidate, job) pair. See `METHODOLOGICAL_DECISIONS.md`.

---

## 4. Actual CSV schema (as downloaded) — deviations from the documented README/dataset_card

The published README (`vendor/JTH/README.md`) and `dataset_card.md` describe the schema
at a conceptual level, but the **actual CSV headers differ in two ways** that are
important for implementation:

1. `history.csv` has an **`application_id`** column (primary key of each application
   record) that is **not documented** in either the README or the dataset card.
2. `history.csv`'s application-source column is named **`application_source`**, not
   `source` (the README's schema table does not explicitly list this column at all,
   though the "Quick start" Python join example and evaluator scripts do not reference
   it either).

All other columns match the documented schema exactly, including all `llm_*` fields on
`candidates.csv` and `jobs.csv`.

### 4.1 `history.csv` — verified column list (16 columns)

```
application_id, candidate_id, job_id,
spontaneous_application_date, shortlist_date, qualification_date,
resume_sent_to_company_date, 1st_interview_date, 2nd_interview_date,
3rd_interview_date, 4th_interview_date,
job_offer_proposed_date, job_offer_accepted_date,
end_of_process_date, last_stage_reached, application_source
```

Note: `code/utils/binary_splitter.py` in the official repo excludes date columns
containing `"KO"` or named `"job_offer_opening_date"` from its min-date computation.
**Neither of these columns exists in the actual v1.1 `history.csv`** — this exclusion
logic is dead code relative to the current release (likely inherited from an earlier,
unpublished internal schema). Our own implementation does not need to special-case
these columns, but we replicate the *intent* (exclude anything that is not a genuine
chronological funnel-progress column) explicitly and defensively.

### 4.2 `candidates.csv` — verified column list (52 columns)

11 human-entered core columns (`candidate_id`, `create_date`, `skills`,
`expertise_area`, `job_category`, `years_experience`, `actual_salary`,
`actual_daily_salary`, `contract_type`, `zipcode`, `source`) + 41 `llm_*` columns,
exactly matching the documented list in `vendor/JTH/README.md` §3.1.

### 4.3 `jobs.csv` — verified column list (33 columns)

11 human-entered core columns (`job_id`, `create_date`, `job_category`, `skills`,
`contract_type`, `expertise_area`, `years_experience`, `zipcode`, `salary`,
`daily_rate`, `source`) + 22 `llm_*` columns, exactly matching the documented list.

---

## 5. Empirically measured missing-value rates

Measured directly from the downloaded CSVs (empty string or NaN after `pandas.read_csv`
with `dtype=str`), 2026-09-22. **These are the authoritative rates for this project** —
several diverge materially from the published tables in the README / dataset card,
which appear to be stale or to have misaligned rows in at least two cells (see notes).

| column | candidates (measured) | candidates (README §5) | jobs (measured) | jobs (README §5) |
|---|---|---|---|---|
| `create_date` | 7.4% | 7% | 0.0% | 0% |
| `skills` | 11.4% | 5% | 2.2% | 0% |
| `expertise_area` | 8.0% | 8% | 30.6% | 30% |
| `job_category` | 26.8% | 27% | **78.6%** | 30% ⚠️ |
| `years_experience` | 83.5% | 83% | 88.9% | 89% |
| `contract_type` | 14.9% | 15% | 0.0% | 0% |
| `zipcode` | 41.6% | 41% | **2.6%** | 68% ⚠️ |
| `actual_salary` / `salary` | 93.9% | 94% | 34.2% | 34% |
| `actual_daily_salary` / `daily_rate` | 97.7% | 98% | **68.0%** | 68% (matches, but under `zipcode`'s row in our re-check) |

⚠️ Two cells disagree substantially: `jobs.job_category` (measured 78.6% vs documented
30%) and `jobs.zipcode` (measured 2.6% vs documented 68%, which instead matches the
measured `daily_rate` missingness). This is consistent with a row-alignment slip in the
README/dataset-card table rather than an actual data problem — most other cells match
to within rounding. **Decision**: this project always computes missingness directly from
the data (`scripts/01_validate_data.py` → `artifacts/tables/missingness.csv`) and never
relies on the documented percentages.

---

## 6. Rare-value sentinels — `_rare_skill_` AND TWO MORE (correction)

Confirmed present as a token *inside* the semicolon-separated `skills` list (not a
standalone value replacing the whole field):

- `candidates.csv`: 579 rows (1.5%) contain the `_rare_skill_` token, always mixed with
  other real skill tokens (mean 7.8 tokens per such row, min 1, max 20).
- `jobs.csv`: 591 rows (9.8%) contain the `_rare_skill_` token; here it is much more
  often the *only* token (mean 2.7 tokens per such row).

**Correction (found 2026-09-22, during prompt-rendering spot checks in Phase 14/23):
the same suppression pattern exists for two more core fields**, not just `skills`. A
full scan of all tokens in `skills`, `expertise_area`, `job_category`, and
`contract_type` across both `candidates.csv` and `jobs.csv` for any `_..._`-shaped
token found:

| field | sentinel | candidates: rows (rate) | jobs: rows (rate) |
|---|---|---|---|
| `skills` | `_rare_skill_` | 579 (1.5%) | 591 (9.8%) |
| `expertise_area` | `_rare_expertise_area_` | 9 (0.0%) | 19 (0.3%) |
| `job_category` | `_rare_job_category_` | 70 (0.2%) | 249 (4.1%) |
| `contract_type` | *(none found)* | — | — |

`contract_type` has a small closed vocabulary (3 values: `permanent`, `freelance`,
`fixed-term`) and carries no rare-value sentinel — consistent with there being nothing
"rare" to suppress in a 3-category field.

This confirms and generalizes the task brief's premise: each of `_rare_skill_`,
`_rare_expertise_area_`, and `_rare_job_category_` is a suppression sentinel
representing "this profile/vacancy also had one or more infrequent values in this field
that were redacted for anonymity," not an actual shared value. Treating any of them as a
normal token would create spurious overlap matches between unrelated candidates and
jobs, and displaying the literal sentinel string to an LLM could be misread as a real
skill/area/category. **Decision and implementation**: see
`METHODOLOGICAL_DECISIONS.md` D2, which was revised in place to cover all three fields
once this was found (`src/jth_mr/data/schemas.py::RARE_VALUE_SENTINELS`,
`src/jth_mr/features/human_features.py::parse_field_set` /
`parse_display_tokens`).

No other malformed semicolon-list patterns were found: zero instances of double
semicolons, leading/trailing semicolons, or whitespace-padded tokens across `skills`,
`expertise_area`, `job_category`, and `contract_type` in both `candidates.csv` and
`jobs.csv`. All values are already lower-cased.

---

## 7. `last_stage_reached` — verified funnel order and stage depth

Ten distinct values were found in `history.last_stage_reached`:

```
Application Made, Shortlist, Qualification, Resume Sent,
1st Interview, 2nd Interview, 3rd Interview, 4th Interview,
Offer Received, Offer Accepted
```

**The chronological funnel order was derived empirically, not assumed from string
sorting**, using two independent checks:

1. **Pairwise within-row date comparisons.** For every pair of the 11 date columns, and
   every history row where both dates are present, the earlier-listed column's date is
   `<=` the later-listed column's date in **100% of cases** (n ranging from 7 to 23,006
   per pair) when the columns are taken in this order: `spontaneous_application_date`,
   `shortlist_date`, `qualification_date`, `resume_sent_to_company_date`,
   `1st_interview_date`, `2nd_interview_date`, `3rd_interview_date`,
   `4th_interview_date`, `job_offer_proposed_date`, `job_offer_accepted_date`,
   `end_of_process_date`.
2. **Non-null pattern per `last_stage_reached` label.** Grouping rows by
   `last_stage_reached` and computing the mean non-null rate of each date column shows a
   clean, monotone "staircase" pattern: e.g., rows labeled `"1st Interview"` have
   `spontaneous_application_date` populated only 1% of the time but
   `qualification_date`/`resume_sent_to_company_date`/`1st_interview_date` populated
   ~97–100% of the time and everything after `1st_interview_date` at 0%.

This yields the following verified `stage_depth` mapping (0 = shallowest):

| `stage_depth` | `last_stage_reached` label | funnel date column that is last populated |
|---|---|---|
| 0 | Application Made | `spontaneous_application_date` |
| 1 | Shortlist | `shortlist_date` |
| 2 | Qualification | `qualification_date` |
| 3 | Resume Sent | `resume_sent_to_company_date` |
| 4 | 1st Interview | `1st_interview_date` |
| 5 | 2nd Interview | `2nd_interview_date` |
| 6 | 3rd Interview | `3rd_interview_date` |
| 7 | 4th Interview | `4th_interview_date` |
| 8 | Offer Received | `job_offer_proposed_date` |
| 9 | Offer Accepted | `job_offer_accepted_date` |

`end_of_process_date` is excluded from the ordering above because it is a terminal
marker column, not a funnel stage; it is always chronologically last or absent, and is
not represented as a `last_stage_reached` label.

This mapping is implemented in `src/jth_mr/data/schemas.py` /
`src/jth_mr/features/human_features.py` and used to compute `stage_depth` — **it is not
derived from alphabetic/string sorting of the label**, per the task brief's explicit
requirement.

---

## 8. Date columns and `process_start_time`

- `spontaneous_application_date` is the *least* populated funnel column (91.9%
  missing) — most processes do not start with a spontaneous application (they start
  further along the funnel, e.g. shortlisted by a recruiter without a logged initial
  application date).
- `shortlist_date` is the *most* populated stage column (10.8% missing, i.e. present in
  ~89% of rows) — it is the practical "process start" for the large majority of records.
- Global date range across all funnel columns: **2018-03-09 to 2025-05-03**. This is
  consistent with (and very slightly wider than) the README's stated "2018-03 → 2025-04"
  coverage — plausibly explained by the documented ±5-day Laplace date-noising.
- `candidates.create_date` range: 2018-03-04 to 2025-04-03. `jobs.create_date` range:
  2018-03-05 to 2025-03-27.
- `application_source` (history) has 15 distinct values (LinkedIn, Indeed, Apec,
  Cooptation, etc.). `candidates.source` and `jobs.source` are numeric-coded strings
  (`"0.0"`, `"1.0"`, …), 23 and 10 distinct codes respectively — anonymized channel
  identifiers, not human-readable.

**`process_start_time` definition** (used throughout this project): the minimum
non-null value among the 11 funnel date columns listed in §7 (i.e., excluding
`application_id`, `candidate_id`, `job_id`, `last_stage_reached`, `application_source`).
This mirrors `code/utils/binary_splitter.py`'s `min_date` computation exactly (its `"KO"`
/ `"job_offer_opening_date"` exclusions are no-ops on this schema — see §4.1).

---

## 9. Categorical field values (for prompt design and normalization)

- `years_experience` (both files): exactly 3 categories — `"0-2 years"`,
  `"3-6 years"`, `"+6 years"` — plus missing.
- `contract_type`: jobs use exactly 3 single-valued categories (`permanent`,
  `freelance`, `fixed-term`); candidates use the same 3 tokens but as
  semicolon-separated multi-valued lists (7 observed combinations).
- `expertise_area` (candidates): 12 distinct tokens.
- `job_category` (candidates): 81 distinct tokens.
- `skills` (candidates): 286 distinct tokens (before `_rare_skill_` removal).
- All categorical string values are already lower-cased and free of extraneous
  whitespace in the raw CSVs.

---

## 10. Official baseline behavior relevant to our retriever design

Read directly from `vendor/JTH/code/baselines/feature_classifier_baseline.py` (the
official Logistic Regression / Random Forest baseline referenced in the README's results
table):

- **Negative sampling in the official baseline is uniform-random over all jobs/candidates
  in the target pool, with no temporal filtering** (`sample_negs()` calls
  `rng.choice(job_ids)` over the *entire* job universe, independent of the query
  timestamp `ts`). This means the official baseline's negatives can include jobs created
  *after* the query time — a form of temporal leakage for our purposes.
- **Decision**: our own first-stage retriever (`src/jth_mr/retrieval/logistic.py`)
  deliberately diverges from this and enforces `job.create_date <= t` when sampling
  negatives for a query at time `t`, per the task brief's explicit anti-leakage
  requirement. This divergence is intentional and documented in
  `METHODOLOGICAL_DECISIONS.md`.
- The official evaluator (`code/utils/evaluator.py`) filters *predictions* at scoring
  time by `target_dates.get(tgt) <= ts` (i.e., it discards predicted items whose
  `create_date` is after the query date before computing rank), which is the correct
  direction of leakage control at evaluation time, but does not by itself fix the
  training-time negative-sampling leakage above.
- Official feature engineering treats `_rare_skill_` as an ordinary token inside
  `parse_list()` (`{tok.strip().lower() for tok in str(s).split(";") if tok.strip()}`),
  i.e., **the official baseline does not special-case `_rare_skill_`** and would count
  it as a shared "skill" between any two entities that both happen to have suppressed
  rare skills. Our project explicitly deviates from this (see §6 and
  `METHODOLOGICAL_DECISIONS.md`), because two unrelated profiles both having *some*
  unspecified rare skill is not evidence of a professional match.

---

## 11. Limitations acknowledged from official sources

From `dataset_card.md` §"Limitations" (official text, reproduced for reference):

- Geographic scope predominantly France; results may not generalize elsewhere.
- No explicit age/ethnicity; `llm_sex` is LLM-inferred and may be noisy (not used in our
  primary experiment in any case).
- Many salary/experience values are absent (confirmed empirically above).
- Interactions reflect recruiter screening choices and may embed subjective preference
  bias.
- Research-only license; commercial use or de-anonymization is forbidden.

Additionally, from our own inspection (§8): **JTH provides `create_date` for jobs but no
explicit vacancy-closing / expiry date column.** This means "eligible" jobs at query time
`t` (`create_date <= t`) cannot be guaranteed to still be open at `t`; see
`METHODOLOGICAL_DECISIONS.md` for how this limitation is handled (Phase 25 sensitivity
filters).
