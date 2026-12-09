#!/usr/bin/env python3
"""JBCS-revision analysis (D48): paired Excess Sensitivity, TOST equivalence, the
order/identifier decomposition (E4), permutation self-consistency (E6), greedy
decoding (E2) and the temperature sweep (E3).

Estimand (D48): for query q, model m, relation r,
    delta_{m,r}(q) = RBO_repeat(q) - RBO_r(q)
    RBO_repeat(q)  = mean of the 3 pairwise RBOs among SOURCE rep1..rep3
    RBO_r(q)       = mean over r's variants of RBO(SOURCE rep1, variant)
    Delta_{m,r}    = mean_q delta_{m,r}(q), over queries having both quantities.
Difference test: sign-flip permutation (10,000), BH-FDR per model over its MRs.
Equivalence: TOST via percentile bootstrap (10,000), p = max of the two one-sided
bootstrap tail proportions with the (b+1)/(B+1) correction, BH-FDR per model;
margins eps = 0.027 (primary), 0.013 and 0.045 (sensitivity).

Usage:
    python scripts/27_revision_analysis.py --models gpt_oss_20b_mlx_final,qwen3_14b_mlx_4bit_constrained_v3,...
    python scripts/27_revision_analysis.py --models ... --parts e1,e4,e6,e2,e3
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from jth_mr.metrics.robustness import rank_biased_overlap  # noqa: E402
from jth_mr.statistics.hypothesis_tests import paired_permutation_test  # noqa: E402
from jth_mr.statistics.multiple_testing import benjamini_hochberg  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402

logger = get_logger("scripts.27_revision_analysis")

EPS_PRIMARY = 0.027
EPS_ALL = {"strict": 0.013, "primary": 0.027, "lenient": 0.045}
B = 10_000
SEED = 42
RBO_P = 0.9

ORIGINAL_MRS = ["MR_JOB_ORDER", "MR_CANDIDATE_SKILL_ORDER", "MR_CANDIDATE_FIELD_ORDER", "MR_JOB_FIELD_ORDER",
                "MR_SERIALIZATION", "MR_INSTRUCTION_PARAPHRASE", "MR_MISSING_REPRESENTATION"]
E4_MRS = ["MR_JOB_ORDER", "MR_JOB_ORDER_FIXED_ID", "MR_ID_PERMUTATION", "MR_NEUTRAL_ID"]
PSC_MRS = ["MR_SERIALIZATION", "MR_JOB_FIELD_ORDER", "MR_INSTRUCTION_PARAPHRASE", "MR_CANDIDATE_FIELD_ORDER"]


# ----------------------------------------------------------------------------- loading
def load_rankings(dirs: list[Path], model_key: str) -> pd.DataFrame:
    rows = []
    prefix = f"{model_key}__"
    for d in dirs:
        if not d.exists():
            continue
        for f in d.iterdir():
            # exact model-key match: "<key>__listwise__..." (a key that is a prefix of
            # another key, e.g. X and X_t00, must not capture the other's files)
            if not f.name.startswith(prefix) or not f.name[len(prefix):].startswith("listwise__"):
                continue
            with f.open(encoding="utf-8") as fh:
                r = json.load(fh)
            if r.get("status") != "ok" or not r.get("ranked_job_ids"):
                continue
            rows.append({"query_id": r["query_id"], "condition": r["condition"], "variant": r["variant"],
                         "replicate": int(r.get("replicate", 1)), "ranking": tuple(r["ranked_job_ids"])})
    return pd.DataFrame(rows, columns=["query_id", "condition", "variant", "replicate", "ranking"])


def rbo(a, b) -> float:
    return rank_biased_overlap(list(a), list(b), p=RBO_P)


# ----------------------------------------------------------------------------- statistics
def tost_p(values: np.ndarray, eps: float, rng_seed: int = SEED) -> tuple[float, float, float]:
    """Percentile-bootstrap TOST for H0: |mean| >= eps. Returns (p, ci90_low, ci90_high)."""
    rng = np.random.default_rng(rng_seed)
    n = len(values)
    means = values[rng.integers(0, n, size=(B, n))].mean(axis=1)
    p_low = (np.sum(means <= -eps) + 1) / (B + 1)   # H0: mu <= -eps
    p_high = (np.sum(means >= eps) + 1) / (B + 1)   # H0: mu >= +eps
    return float(max(p_low, p_high)), float(np.percentile(means, 5)), float(np.percentile(means, 95))


def boot_ci95(values: np.ndarray, rng_seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(rng_seed)
    n = len(values)
    means = values[rng.integers(0, n, size=(B, n))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def classify(diff_sig: bool, equiv: bool) -> str:
    if diff_sig and not equiv:
        return "sensitive"
    if diff_sig and equiv:
        return "negligible_but_detectable"
    if equiv:
        return "practically_invariant"
    return "inconclusive"


def delta_table(deltas: dict[str, pd.Series], model: str, family: str) -> pd.DataFrame:
    """deltas: relation -> per-query delta series. Applies the D48 tests + BH per family."""
    rows = []
    for rel, s in deltas.items():
        v = s.dropna().to_numpy(dtype=float)
        if len(v) < 5:
            continue
        perm = paired_permutation_test(v, np.zeros_like(v), n_permutations=B, seed=SEED)
        lo, hi = boot_ci95(v)
        row = {"model": model, "family": family, "relation": rel, "n": len(v), "Delta": v.mean(),
               "ci95_low": lo, "ci95_high": hi, "p_diff": perm["p_value"]}
        for name, eps in EPS_ALL.items():
            p, l90, h90 = tost_p(v, eps)
            row[f"p_tost_{name}"] = p
            if name == "primary":
                row["ci90_low"], row["ci90_high"] = l90, h90
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["q_diff"] = benjamini_hochberg(df["p_diff"].tolist())["adjusted_p_values"]
    for name in EPS_ALL:
        df[f"q_tost_{name}"] = benjamini_hochberg(df[f"p_tost_{name}"].tolist())["adjusted_p_values"]
        df[f"class_{name}"] = [classify(d < 0.05, e < 0.05) for d, e in zip(df["q_diff"], df[f"q_tost_{name}"])]
    return df


# ----------------------------------------------------------------------------- per-query quantities
def repeat_rbo(df: pd.DataFrame) -> pd.Series:
    src = df[df.condition == "source"]
    out = {}
    for q, g in src.groupby("query_id"):
        reps = g.sort_values("replicate")["ranking"].tolist()
        if len(reps) >= 3:
            reps = reps[:3]
            out[q] = np.mean([rbo(a, b) for a, b in itertools.combinations(reps, 2)])
    return pd.Series(out, dtype=float)


def source_rep1(df: pd.DataFrame) -> dict[str, tuple]:
    s = df[(df.condition == "source") & (df.replicate == 1)]
    return dict(zip(s.query_id, s.ranking))


def mr_rbo(df: pd.DataFrame, cond: str, src: dict[str, tuple]) -> pd.Series:
    g = df[df.condition == cond]
    out = defaultdict(list)
    for q, r in zip(g.query_id, g.ranking):
        if q in src:
            out[q].append(rbo(src[q], r))
    return pd.Series({q: float(np.mean(v)) for q, v in out.items()}, dtype=float)


# ----------------------------------------------------------------------------- PSC (E6)
def borda(rankings: list[tuple], tiebreak: list[str]) -> tuple:
    n = len(rankings[0])
    score = defaultdict(float)
    possum = defaultdict(float)
    for r in rankings:
        for pos, j in enumerate(r):
            score[j] += n - pos
            possum[j] += pos
    tb = {j: i for i, j in enumerate(tiebreak)}
    return tuple(sorted(score, key=lambda j: (-score[j], possum[j], tb.get(j, 10**6))))


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", required=True)
    ap.add_argument("--parts", default="e1,e4,e6")
    ap.add_argument("--temps", default="", help="E3: comma list of key suffixes, e.g. t03,t07,t10")
    args = ap.parse_args()

    root = find_project_root()
    paths = load_config("paths", root)
    main_dir = root / paths["rankings_dir"]
    rev_dir = root / (paths["rankings_dir"] + "_revision")
    out_dir = root / "artifacts" / "reports" / "revision"
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = set(args.parts.split(","))

    pools = pd.read_parquet(root / paths["candidate_pools_dir"] / "candidate_pools.parquet")
    retriever_order = dict(zip(pools.query_id, pools.pool_job_ids.apply(json.loads)))
    sample = pd.read_parquet(root / paths["processed_data_dir"] / "sample_final.parquet")
    target = dict(zip(sample.query_id, sample.target_job_id.astype(str)))
    psc_ids = set(json.load(open(root / "artifacts/prompts/revision_psc_subset_query_ids.json"))["query_ids"])

    valid_requests = set()
    for sub in ("final", "revision"):
        for f in (root / paths["prompts_dir"] / sub).glob("*.json"):
            q, c, v = f.stem.split("__")
            valid_requests.add((q, c, v))
    all_tables, coverage = [], []
    for model in args.models.split(","):
        df = pd.concat([load_rankings([main_dir], model), load_rankings([rev_dir], model)], ignore_index=True)
        # the main rankings dir also holds pilot/smoke-test files (e.g. 21 for Qwen): keep only
        # requests that exist in the frozen final/revision prompt sets
        df = df[[(q, c, v) in valid_requests for q, c, v in zip(df.query_id, df.condition, df.variant)]]
        if df.empty:
            logger.warning("No rankings for %s", model)
            continue
        rep = repeat_rbo(df)
        src = source_rep1(df)
        coverage.append({"model": model, "n_source": len(src), "n_repeat_queries": len(rep),
                         **{f"n_{c}": int((df.condition == c).sum()) for c in sorted(df.condition.unique())}})

        if "djinni" in parts:  # D49: sensitivity-only replication, same estimand as E1
            dj = load_rankings([root / (paths["rankings_dir"] + "_djinni")], model)
            if not dj.empty:
                d_rep, d_src = repeat_rbo(dj), source_rep1(dj)
                deltas = {r: (d_rep - mr_rbo(dj, r, d_src)) for r in ORIGINAL_MRS if (dj.condition == r).any()}
                all_tables.append(delta_table(deltas, model, "D49_djinni"))
                coverage[-1]["djinni_n_repeat_queries"] = len(d_rep)
                coverage[-1]["djinni_mean_repeat_rbo"] = float(d_rep.mean())

        if "poolsize" in parts:  # D50: K=10/40 on the PSC subset; K=20 = main run, same queries
            ps = load_rankings([root / (paths["rankings_dir"] + "_poolsize")], model)
            ps_mrs = ["MR_JOB_ORDER", "MR_SERIALIZATION", "MR_JOB_FIELD_ORDER", "MR_INSTRUCTION_PARAPHRASE"]
            if not ps.empty:
                for k in (10, 40):
                    sub = ps[ps.query_id.str.endswith(f"@k{k}")]
                    k_rep, k_src = repeat_rbo(sub), source_rep1(sub)
                    deltas = {r: (k_rep - mr_rbo(sub, r, k_src)) for r in ps_mrs}
                    all_tables.append(delta_table(deltas, model, f"D50_pool_K{k}"))
                    coverage[-1][f"pool_K{k}_mean_repeat_rbo"] = float(k_rep.mean())
                ref = df[df.query_id.isin(psc_ids)]
                r_rep, r_src = repeat_rbo(ref), source_rep1(ref)
                all_tables.append(delta_table({r: (r_rep - mr_rbo(ref, r, r_src)) for r in ps_mrs},
                                              model, "D50_pool_K20_ref"))
                coverage[-1]["pool_K20_mean_repeat_rbo"] = float(r_rep.mean())

        if "e1" in parts:
            deltas = {r: (rep - mr_rbo(df, r, src)) for r in ORIGINAL_MRS}
            all_tables.append(delta_table(deltas, model, "E1_paired_excess"))

        if "e4" in parts:
            deltas = {r: (rep - mr_rbo(df, r, src)) for r in E4_MRS}
            t = delta_table(deltas, model, "E4_order_id_decomposition")
            # 2x2 contrasts on the paired-excess scale (same estimand as E1; the repeat
            # floor cancels in the interaction). position = Δ(FIXED_ID), tag = Δ(ID_PERM),
            # interaction = Δ(JOB_ORDER) - Δ(FIXED_ID) - Δ(ID_PERM) (0 = additive).
            # (Earlier version used 1 - RBO, which double-counts the sampling floor.)
            ix = pd.concat([deltas[c] for c in E4_MRS[:3]], axis=1, keys=["jo", "fx", "id"]).dropna()
            contrasts = {
                "position_effect": ix["fx"],
                "tag_effect": ix["id"],
                "interaction(jo-fx-id)": ix["jo"] - ix["fx"] - ix["id"],
            }
            t2 = delta_table(contrasts, model, "E4_2x2_contrasts")
            all_tables += [t, t2]

        if "e6" in parts:
            def preds(conds_variants: list[tuple[str, str, int]], q: str):
                rs = []
                for c, v, rep_i in conds_variants:
                    m = df[(df.query_id == q) & (df.condition == c) & (df.variant == v) & (df.replicate == rep_i)]
                    if m.empty:
                        return None
                    rs.append(m.iloc[0]["ranking"])
                return rs
            set_a = [("source", "source", 1)] + [("MR_JOB_ORDER", f"seed{s}", 1) for s in (101, 202, 303)]
            set_b = [("source", "source", 2)] + [("PSC_B_JOB_ORDER", f"seed{s}", 1) for s in (404, 505, 606)]
            psc_rows = []
            for q in sorted(src):
                a, b = preds(set_a, q), preds(set_b, q)
                if a is None or b is None:
                    continue
                agg_a, agg_b = borda(a, retriever_order[q]), borda(b, retriever_order[q])
                single_rep = df[(df.query_id == q) & (df.condition == "source") & (df.replicate == 2)]
                row = {"query_id": q, "psc_repeat_rbo": rbo(agg_a, agg_b),
                       "single_repeat_rbo": rbo(src[q], single_rep.iloc[0]["ranking"]),
                       "psc_target_rank": agg_a.index(target[q]) + 1 if target[q] in agg_a else np.nan,
                       "single_target_rank": src[q].index(target[q]) + 1 if target[q] in src[q] else np.nan,
                       "retriever_target_rank": retriever_order[q].index(target[q]) + 1}
                if q in psc_ids:
                    for mr in PSC_MRS:
                        sm = [(mr, "v1", 1)] + [(f"PSC_{mr}", f"seed{s}", 1) for s in (101, 202, 303)]
                        pm = preds(sm, q)
                        if pm is not None:
                            row[f"psc_rbo_{mr}"] = rbo(agg_a, borda(pm, retriever_order[q]))
                psc_rows.append(row)
            pdf = pd.DataFrame(psc_rows)
            pdf.to_csv(out_dir / f"E6_psc_query_level_{model}.csv", index=False)
            if not pdf.empty:
                deltas = {"psc_vs_single_repeat_gain": pdf["psc_repeat_rbo"] - pdf["single_repeat_rbo"]}
                for mr in PSC_MRS:
                    c = f"psc_rbo_{mr}"
                    if c in pdf:
                        deltas[f"PSC_Delta_{mr}"] = (pdf["psc_repeat_rbo"] - pdf[c]).where(pdf[c].notna())
                all_tables.append(delta_table(deltas, model, "E6_psc"))
                for k in ("psc", "single", "retriever"):
                    r = pdf[f"{k}_target_rank"]
                    coverage[-1][f"E6_{k}_MRR"] = float((1 / r).mean())
                    coverage[-1][f"E6_{k}_HR@1"] = float((r <= 1).mean())
                    coverage[-1][f"E6_{k}_HR@5"] = float((r <= 5).mean())

        if "e2" in parts:
            g = pd.concat([load_rankings([main_dir], f"{model}_t00")], ignore_index=True)
            g = g[[(q, c, v) in valid_requests for q, c, v in zip(g.query_id, g.condition, g.variant)]]
            if not g.empty:
                src0 = source_rep1(g)
                rep0 = repeat_rbo(g)
                coverage[-1]["E2_determinism_queries"] = len(rep0)
                coverage[-1]["E2_determinism_all_identical"] = bool(np.isclose(rep0, 1.0).all()) if len(rep0) else None
                deltas = {r: 1.0 - mr_rbo(g, r, src0) for r in ORIGINAL_MRS}
                all_tables.append(delta_table(deltas, model, "E2_greedy_T0"))

        if "e3" in parts and args.temps:
            e3_ids = set(json.load(open(root / "artifacts/manifests/revision_E3_primary100_query_ids.json"))["query_ids"])
            sweep_mrs = ["MR_JOB_ORDER", "MR_SERIALIZATION", "MR_JOB_FIELD_ORDER", "MR_INSTRUCTION_PARAPHRASE"]
            for suffix in ["native"] + args.temps.split(","):
                key = model if suffix == "native" else f"{model}_{suffix}"
                g = load_rankings([main_dir], key)
                g = g[[(q, c, v) in valid_requests for q, c, v in zip(g.query_id, g.condition, g.variant)]]
                if g.empty:
                    continue
                g = g[g.query_id.isin(e3_ids)]
                rp, s1 = repeat_rbo(g), source_rep1(g)
                deltas = {r: rp - mr_rbo(g, r, s1) for r in sweep_mrs}
                t = delta_table(deltas, model, f"E3_temp_{suffix}")
                if not t.empty:
                    t["mean_repeat_rbo"] = rp.mean()
                all_tables.append(t)

    res = pd.concat([t for t in all_tables if t is not None and not t.empty], ignore_index=True) \
        if all_tables else pd.DataFrame()
    res.to_csv(out_dir / "revision_results.csv", index=False)
    pd.DataFrame(coverage).to_csv(out_dir / "revision_coverage.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.float_format", "{:.4f}".format):
        cols = [c for c in ["model", "family", "relation", "n", "Delta", "ci95_low", "ci95_high", "q_diff",
                            "q_tost_primary", "class_primary"] if c in res.columns]
        print(res[cols].to_string(index=False) if not res.empty else "no results")
        print(pd.DataFrame(coverage).T.to_string())


if __name__ == "__main__":
    main()
