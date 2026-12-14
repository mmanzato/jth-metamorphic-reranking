"""Build the Zenodo archive with the experiment artifacts of the JBCS manuscript.

Writes dist/zenodo/jth-metamorphic-reranking-artifacts.zip containing only the five
models and the experiments reported in the manuscript:

  prompts/                 every prompt sent to the models (JTH final, revision, pool size; Djinni)
  raw_responses*/          one JSON per request: raw provider response, tokens, status
  rankings*/               the parsed ranking of every request
  candidate_pools/         JTH query definitions and top-20 pools of the first-stage retriever
  djinni/                  Djinni sample and TF-IDF pools
  analysis/                per-query and aggregated results used by the tables and figures

Pilot, smoke-test, technical and superseded runs, and any model not reported in the
manuscript, are excluded. The script refuses to package a file that contains an
absolute local path or a credential-like string.

Usage:  uv run python scripts/32_build_zenodo_package.py
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT_DIR = ROOT / "dist" / "zenodo"
ZIP_NAME = "jth-metamorphic-reranking-artifacts.zip"

# Request-id prefixes (text before "__listwise__") of the runs reported in the manuscript.
MODEL_KEYS = {
    "gpt56_luna",
    "claude_haiku_5_5_final",
    "gemma3_12b_mlx_4bit_final",
    "gemma3_12b_mlx_4bit_final_t00",
    "gemma3_12b_mlx_4bit_final_t03",
    "gemma3_12b_mlx_4bit_final_t07",
    "qwen3_14b_mlx_4bit_constrained_v3",
    "qwen3_14b_mlx_4bit_constrained_v3_t00",
    "qwen3_14b_mlx_4bit_constrained_v3_t03",
    "qwen3_14b_mlx_4bit_constrained_v3_t10",
    "gpt_oss_20b_mlx_final",
    "gpt_oss_20b_mlx_final_t00",
    "gpt_oss_20b_mlx_final_t03",
    "gpt_oss_20b_mlx_final_t07",
}
RESPONSE_DIRS = ["raw_responses", "raw_responses_revision", "raw_responses_djinni", "raw_responses_poolsize",
                 "rankings", "rankings_revision", "rankings_djinni", "rankings_poolsize"]
PROMPT_DIRS = ["final", "revision", "djinni", "poolsize"]
FORBIDDEN = re.compile(rb"/Users/|/home/|[A-Za-z]:\\\\Users|sk-[A-Za-z0-9_-]{20,}|sk-ant-|AIza[0-9A-Za-z_-]{20,}|icmc\.usp\.br")

README = """# Artifacts: Repeat-Adjusted Metamorphic Sensitivity Testing of LLM-Based Job Re-Ranking

Experiment artifacts of the manuscript "How Much Does Presentation Matter? Repeat-Adjusted
Metamorphic Sensitivity Testing of LLM-Based Job Re-Ranking" (Ferraz and Manzato).
Code, configuration and the decision log: https://github.com/mmanzato/jth-metamorphic-reranking

## Contents

| Folder | Content |
|---|---|
| `prompts/final` | JTH prompts of E1 and the counterfactual check (500 queries) |
| `prompts/revision` | JTH prompts of the exact repetitions, E4 and E6 |
| `prompts/poolsize` | JTH prompts with K = 10 and K = 40 jobs (E5, 200 queries) |
| `prompts/djinni` | Djinni prompts (500 queries) |
| `raw_responses*` | one JSON per request: raw provider response, model served, tokens, latency, status |
| `rankings*` | the parsed ranking of each request (job identifiers mapped back to job ids) |
| `candidate_pools` | JTH queries, held-out target job and top-20 pool of the first-stage retriever |
| `djinni` | Djinni candidate sample and TF-IDF pools |
| `analysis` | aggregated and per-query results behind the tables and figures |

Request identifiers have the form `<model>__listwise__<query>__<transformation>__<variant>__rep<k>`.
Model keys: `gpt56_luna` (GPT-5.6 Luna), `claude_haiku_5_5_final` (Claude Haiku 5.5),
`gemma3_12b_mlx_4bit_final` (Gemma 3 12B), `qwen3_14b_mlx_4bit_constrained_v3` (Qwen3-14B),
`gpt_oss_20b_mlx_final` (GPT-OSS 20B). The suffixes `_t00`, `_t03`, `_t07` and `_t10` mark the
decoding runs at temperature 0, 0.3, 0.7 and 1.0 (E2 and E3). Experiments E1-E6 are described
in the manuscript.

## Licenses

The prompts, responses and rankings derived from JTH v1.1 are released under CC BY-NC 4.0, the
license of JTH. The material derived from the Djinni recruitment dataset (MIT license) keeps the
attribution to its authors. Please cite the manuscript, JTH and the Djinni dataset when using
these artifacts.
"""


def model_key(name: str) -> str | None:
    return name.split("__listwise__", 1)[0] if "__listwise__" in name else None


def collect() -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for d in PROMPT_DIRS:
        for f in sorted((ART / "prompts" / d).rglob("*")):
            if f.is_file():
                files.append((f, f"prompts/{f.relative_to(ART / 'prompts')}"))
    files.append((ART / "prompts" / "revision_psc_subset_query_ids.json", "prompts/revision_psc_subset_query_ids.json"))
    for d in RESPONSE_DIRS:
        for f in sorted((ART / d).iterdir()):
            if f.is_file() and model_key(f.name) in MODEL_KEYS:
                files.append((f, f"{d}/{f.name}"))
    files.append((ART / "candidate_pools" / "candidate_pools.parquet", "candidate_pools/candidate_pools.parquet"))
    for f in sorted((ART / "djinni").glob("*.csv")):
        files.append((f, f"djinni/{f.name}"))
    for f in sorted((ART / "reports" / "revision").glob("*.csv")):
        files.append((f, f"analysis/{f.name}"))
    return files


def main() -> None:
    files = collect()
    bad = [arc for src, arc in files if FORBIDDEN.search(src.read_bytes())]
    if bad:
        raise SystemExit(f"Refusing to package {len(bad)} file(s) with local paths or credentials, e.g. {bad[:3]}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zpath = OUT_DIR / ZIP_NAME
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("README.md", README)
        for src, arc in files:
            z.write(src, arc)
    (OUT_DIR / "README.md").write_text(README, encoding="utf-8")
    sha = hashlib.sha256(zpath.read_bytes()).hexdigest()
    counts: dict[str, int] = {}
    for _, arc in files:
        top = arc.split("/", 1)[0]
        counts[top] = counts.get(top, 0) + 1
    for k, v in sorted(counts.items()):
        print(f"{k:28s} {v:7d} files")
    print(f"{zpath}  {zpath.stat().st_size / 1e6:.1f} MB  sha256 {sha}")


if __name__ == "__main__":
    main()
