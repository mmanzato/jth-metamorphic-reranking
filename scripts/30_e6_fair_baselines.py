#!/usr/bin/env python3
"""D53 (post hoc, exploratory): fair baselines for the E6 permutation self-consistency
(PSC) mitigation. Not part of the frozen D48 analysis; see D53 for why it exists.

The frozen E6 contrasts compare PSC against the SOURCE presentation, whose job order
IS the retriever order; through position bias a single SOURCE call inherits retriever
quality, so "PSC vs single SOURCE" measures retriever anchoring, not the mitigation.
Here PSC (Borda over set A = SOURCE rep1 + MR_JOB_ORDER seeds 101/202/303) is also
compared with what it is meant to fix -- a single call under an arbitrary order:

  effectiveness  MRR of the target job: retriever, single SOURCE call, single call
                 under a random order (mean over the 6 permuted calls of sets A/B),
                 PSC (set A), PSC (set B), Borda over the 3 random orders of A only.
  stability      RBO between two independent single calls under DIFFERENT random
                 orders (pairs 101-404, 202-505, 303-606) vs RBO(PSC_A, PSC_B), whose
                 four presentations also differ; same-prompt SOURCE rep1-rep2 for reference.
  anchoring      RBO of each output to the retriever order.

Paired percentile-bootstrap 95% CIs (10,000 resamples, seed 42) for the PSC contrasts.

Usage:
    python scripts/30_e6_fair_baselines.py --models gpt56_luna,claude_haiku_5_5_final,...
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jth_mr.utils.config import load_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("revision_analysis", ROOT / "scripts" / "27_revision_analysis.py")
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)  # reuse load_rankings / rbo / borda exactly as in E6

SEEDS_A, SEEDS_B = (101, 202, 303), (404, 505, 606)
B, SEED = 10_000, 42
CONTRASTS = [
    ("mrr_psc", "mrr_single_random"),
    ("mrr_psc", "mrr_single_source"),
    ("mrr_psc", "mrr_retriever"),
    ("stab_psc", "stab_single_diffperm"),
]


def query_rows(df: pd.DataFrame, retr: dict, target: dict) -> pd.DataFrame:
    get = {(r.query_id, r.condition, r.variant, r.replicate): tuple(r.ranking) for r in df.itertuples()}
    rows = []
    for q in sorted(set(df.query_id)):
        A = [get.get((q, "source", "source", 1))] + [get.get((q, "MR_JOB_ORDER", f"seed{s}", 1)) for s in SEEDS_A]
        Bs = [get.get((q, "source", "source", 2))] + [get.get((q, "PSC_B_JOB_ORDER", f"seed{s}", 1)) for s in SEEDS_B]
        if any(x is None for x in A + Bs):
            continue
        t, order = target[q], tuple(retr[q])

        def rr(r):
            return 1.0 / (r.index(t) + 1) if t in r else 0.0

        agg_a, agg_b = ra.borda(A, retr[q]), ra.borda(Bs, retr[q])
        rows.append({
            "query_id": q,
            "mrr_retriever": rr(order),
            "mrr_single_source": rr(A[0]),
            "mrr_single_random": float(np.mean([rr(x) for x in A[1:] + Bs[1:]])),
            "mrr_psc": rr(agg_a),
            "mrr_psc_B": rr(agg_b),
            "mrr_borda_random3": rr(ra.borda(A[1:], retr[q])),
            "stab_single_sameprompt": ra.rbo(A[0], Bs[0]),
            "stab_single_diffperm": float(np.mean([ra.rbo(a, b) for a, b in zip(A[1:], Bs[1:])])),
            "stab_psc": ra.rbo(agg_a, agg_b),
            "anchor_single_source": ra.rbo(A[0], order),
            "anchor_single_random": float(np.mean([ra.rbo(x, order) for x in A[1:]])),
            "anchor_psc": ra.rbo(agg_a, order),
        })
    return pd.DataFrame(rows)


def boot_ci(x: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    means = x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", required=True)
    args = ap.parse_args()

    paths = load_config("paths", ROOT)
    pools = pd.read_parquet(ROOT / paths["candidate_pools_dir"] / "candidate_pools.parquet")
    retr = dict(zip(pools.query_id, pools.pool_job_ids.apply(json.loads)))
    sample = pd.read_parquet(ROOT / paths["processed_data_dir"] / "sample_final.parquet")
    target = dict(zip(sample.query_id, sample.target_job_id.astype(str)))
    valid = set()
    for sub in ("final", "revision"):
        for f in (ROOT / paths["prompts_dir"] / sub).glob("*.json"):
            valid.add(tuple(f.stem.split("__")))

    out_dir = ROOT / "artifacts" / "reports" / "revision"
    out_dir.mkdir(parents=True, exist_ok=True)
    means, contrasts = [], []
    for model in args.models.split(","):
        df = pd.concat([ra.load_rankings([ROOT / paths["rankings_dir"]], model),
                        ra.load_rankings([ROOT / (paths["rankings_dir"] + "_revision")], model)],
                       ignore_index=True)
        df = df[[(q, c, v) in valid for q, c, v in zip(df.query_id, df.condition, df.variant)]]
        d = query_rows(df, retr, target)
        if d.empty:
            print(f"no complete PSC sets for {model}")
            continue
        d.to_csv(out_dir / f"D53_e6_fair_query_level_{model}.csv", index=False)
        m = d.drop(columns="query_id").mean()
        means.append({"model": model, "n": len(d), **m.to_dict()})
        for a, b in CONTRASTS:
            x = (d[a] - d[b]).to_numpy()
            lo, hi = boot_ci(x)
            contrasts.append({"model": model, "contrast": f"{a} - {b}", "n": len(x),
                              "mean": float(x.mean()), "ci95_low": lo, "ci95_high": hi})

    means_df, con_df = pd.DataFrame(means), pd.DataFrame(contrasts)
    means_df.to_csv(out_dir / "D53_e6_fair_means.csv", index=False)
    con_df.to_csv(out_dir / "D53_e6_fair_contrasts.csv", index=False)
    pd.set_option("display.width", 250)
    print(means_df.set_index("model").round(4).T.to_string())
    print()
    print(con_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
