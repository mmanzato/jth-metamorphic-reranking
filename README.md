# jth-metamorphic-reranking

Metamorphic Robustness of LLM-Based Job Re-Ranking: Reliability under
Semantics-Preserving Transformations.

## Project objective

This project studies the **reliability** of Large Language Models used as re-rankers in
job recommendation. The central hypothesis: if a candidate profile, a set of candidate
jobs, and their professional meaning are unchanged, transformations that preserve that
semantic information (reordering fields, reordering list items, alternative
serializations, paraphrased instructions) should not substantially change the ranking an
LLM produces. This is **not** a demographic-fairness study — no demographic variables are
used in the primary experiment (see `docs/METHODOLOGICAL_DECISIONS.md`, decision D1).

## Research questions

- **RQ1** — Does LLM-based re-ranking improve job recommendation effectiveness over the
  first-stage retriever?
- **RQ2** — How stable are LLM-based job rankings under semantics-preserving
  transformations?
- **RQ3** — Which metamorphic transformations most strongly affect LLM-generated job
  rankings?
- **RQ4** — How do different LLM re-ranking strategies (listwise / pointwise / pairwise)
  differ in effectiveness and robustness? *(future work; only listwise is implemented
  initially)*
- **RQ5** — Are cold-start candidates, sparse profiles, or deep-funnel matches
  differently affected by metamorphic instability?

## Dataset

[JTH — Job Tracking History](https://github.com/Aunsiels/JTH)
([Zenodo record](https://zenodo.org/records/21390581), CC BY-NC 4.0, non-commercial
research use only). See `docs/DATASET_NOTES.md` for the verified schema, checksums,
missing-value rates, and funnel-stage ordering used throughout this codebase, and
`docs/METHODOLOGICAL_DECISIONS.md` for the reasoning behind every non-obvious
implementation choice.

## Architecture

```
configs/            YAML configuration (experiment params, model registry, prompt
                     templates, paths) — nothing experiment-relevant is hardcoded here.
data/                raw / interim / processed data (git-ignored).
vendor/JTH/          pinned clone of the official JTH GitHub repo (git-ignored).
src/jth_mr/
  data/              download, validation, preprocessing, temporal split, query
                     construction, canonical schemas.
  features/          human-entered professional-field parsing (rare-skill handling,
                     coverage features).
  retrieval/         first-stage retrievers (logistic regression primary; Jaccard +
                     recency secondary/sensitivity).
  reranking/         re-ranking strategies (listwise implemented; pointwise/pairwise
                     are extension points).
  llm/               provider-agnostic LLM abstraction + per-provider adapters
                     (OpenAI, dummy, and disabled extension points for Anthropic,
                     Ollama, MLX).
  prompts/           prompt template rendering, versioned and hashed.
  metamorphic/        invariance MRs, monotonicity MR (separate family), audit engine.
  metrics/           effectiveness (HitRate/MRR/NDCG) and robustness (RBO, Kendall tau,
                     Jaccard@K, rank displacement, target dropout) metrics.
  statistics/        paired bootstrap, hypothesis tests, multiple-testing correction.
  utils/              logging, seeding, hashing, manifests, config loading.
scripts/             one script per pipeline stage (00_download_data.py … 13_make_
                     tables_figures.py), the only place pipeline stages are orchestrated.
tests/               pytest suite (dataset integrity, metamorphic invariants, metrics).
artifacts/           all generated outputs (manifests, prompts, rankings, tables,
                     figures) — most of this tree is git-ignored except small, final
                     tables/figures.
```

Adding a new LLM provider or a new re-ranking strategy must never require touching
`data/`, `metamorphic/`, `metrics/`, or `statistics/` — see
`docs/METHODOLOGICAL_DECISIONS.md` for the architectural rationale.

## Installation

Requires Python 3.11+. `uv` is the preferred environment manager; a `pip` fallback is
provided.

```bash
# Preferred (once uv is installed: https://docs.astral.sh/uv/):
uv sync --all-extras

# Fallback:
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY` (never commit `.env`).

```bash
make check     # verifies environment + dependencies + .env presence
```

## Reproducing the pipeline

Each stage is a script under `scripts/`, also wired into the `Makefile`:

```bash
make download     # scripts/00_download_data.py  — Zenodo dataset + vendor/JTH clone
make validate      # scripts/01_validate_data.py  — integrity checks -> artifacts/tables/
python scripts/02_eda.py
make splits         # scripts/03_make_splits.py    — official-split sanity check + 70/10/20 split
make retriever      # scripts/04_train_retriever.py
make pools           # scripts/05_build_candidate_pools.py
make sample           # scripts/06_build_experiment_sample.py
make prompts           # scripts/07_generate_prompts.py
python scripts/08_run_source_condition.py --dry-run --model gpt56_luna
python scripts/09_generate_metamorphic_conditions.py
python scripts/10_run_metamorphic_experiment.py --dry-run
python scripts/11_evaluate.py
python scripts/12_run_statistics.py
python scripts/13_make_tables_figures.py
```

### Dry run and cost estimation

Any script that calls a paid LLM API supports `--dry-run`, `--max-requests`, and
`--max-cost-usd`. Every such script prints the number of requests and estimated input/
output tokens and monetary cost **before** sending anything, and refuses to proceed past
the configured budget caps (`configs/experiment.yaml: api_safety`). See
`docs/METHODOLOGICAL_DECISIONS.md` D10 for provider-parameter handling and Phase 13 of
the original design brief for the full safety contract.

### Pilot before full run

The full paid experiment (`final_n_queries: 500` in `configs/experiment.yaml`) is never
run without explicit authorization. The mandatory sequence is: generate & validate
prompts locally → smoke test (3–5 queries) → 30-query pilot → evaluate the pilot →
**stop and report** → only then, with authorization, scale to the final sample.

## Adding a new LLM

1. If the provider is new, implement `src/jth_mr/llm/providers/<provider>_provider.py`
   against the `LLMProvider` interface in `src/jth_mr/llm/base.py`.
2. Add one entry to `configs/models.yaml`.
3. Nothing else changes — the experiment runner, metamorphic engine, metrics, and
   statistics code are provider-agnostic by construction.

## Adding a new re-ranking strategy

Implement against `src/jth_mr/reranking/base.py`'s interface (see `listwise.py` for the
reference implementation) and register it; evaluation/statistics code is
strategy-agnostic.

## Reproducibility

Every experimental run writes a manifest (`artifacts/manifests/`) capturing the project
and `vendor/JTH` git commit hashes, the Zenodo dataset version/checksums, split cutoffs,
every random seed used, the exact sampled query IDs, candidate-pool content hashes,
prompt-template version/hash, model ID, provider, API parameters actually accepted,
strategy, MR definition version, timestamps, environment/package versions, token counts,
and estimated cost. Manifests are never overwritten; each run has a unique `run_id`.

## Data license and attribution

JTH is released under **CC BY-NC 4.0** by its authors (Romero, Millet & Behar) —
non-commercial research use only; re-identification of individuals or companies is
forbidden. See `vendor/JTH/License.md` and `docs/DATASET_NOTES.md` for full provenance.
This repository contains no raw JTH data (git-ignored) and no API keys.

## Claim discipline

This is **offline ranking evaluation** on historical, pseudonymized data with no
exposure/impression log. Outputs describe *ranking instability*, *metamorphic
violation*, and *offline recommendation effectiveness* — never claims of real-world
employment outcomes, demographic unfairness, or internal LLM causal mechanisms. See
`docs/METHODOLOGICAL_DECISIONS.md` D15.
