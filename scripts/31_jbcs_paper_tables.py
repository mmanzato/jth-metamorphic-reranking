#!/usr/bin/env python3
"""JBCS manuscript: every number-bearing table and figure, generated from frozen
artifacts only (no LLM calls, no hand-typed numbers). Writes LaTeX snippets to
paper/jbcs/tables/ and PDF figures to paper/jbcs/figures/, plus a plain-text
digest of the numbers quoted in the prose to paper/jbcs/tables/numbers.txt.

Inputs: artifacts/reports/revision/revision_results.csv (scripts/27, run with
--parts e1,e4,e6,e2,e3,djinni,poolsize --temps t03,t07,t10), D53_e6_fair_*.csv
(scripts/30), artifacts/tables/final_<model>_{table3_rq1_paired_effectiveness,
monotonicity}.csv (scripts/11 + 18) and the rankings/raw-response caches.

Usage:
    python scripts/31_jbcs_paper_tables.py
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jth_mr.statistics.multiple_testing import benjamini_hochberg  # noqa: E402
from jth_mr.utils.config import load_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("revision_analysis", ROOT / "scripts" / "27_revision_analysis.py")
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)

MODELS = [  # display order: API models, then local models
    ("gpt56_luna", "GPT-5.6 Luna"),
    ("claude_haiku_5_5_final", "Claude Haiku 5.5"),
    ("gemma3_12b_mlx_4bit_final", "Gemma 3 12B"),
    ("qwen3_14b_mlx_4bit_constrained_v3", "Qwen3-14B"),
    ("gpt_oss_20b_mlx_final", "GPT-OSS 20B"),
]
LOCAL = MODELS[2:]
NAME = dict(MODELS)
MRS = [
    ("MR_JOB_ORDER", "Job order"),
    ("MR_JOB_FIELD_ORDER", "Job field order"),
    ("MR_CANDIDATE_FIELD_ORDER", "Candidate field order"),
    ("MR_CANDIDATE_SKILL_ORDER", "Candidate skill order"),
    ("MR_SERIALIZATION", "Serialization"),
    ("MR_INSTRUCTION_PARAPHRASE", "Instruction paraphrase"),
    ("MR_MISSING_REPRESENTATION", "Missing-value repr."),
]
MRNAME = dict(MRS)
CLS = {"sensitive": "S", "practically_invariant": "I", "inconclusive": "?", "negligible_but_detectable": "N"}
# Reference categorical palette (dataviz skill, slots 1-5, fixed order) + marker shapes
# as secondary encoding so the figures survive grayscale printing.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]
STYLE = {k: (c, m) for (k, _), c, m in zip(MODELS, COLORS, MARKERS)}
EPS = 0.027

TAB = ROOT / "paper" / "jbcs" / "tables"
FIG = ROOT / "paper" / "jbcs" / "figures"
REV = ROOT / "artifacts" / "reports" / "revision"
numbers: list[str] = []


def note(line: str) -> None:
    numbers.append(line)


def f3(x: float) -> str:
    return "--" if pd.isna(x) else f"{x:.3f}".replace("-", "$-$")


def write(name: str, body: str) -> None:
    (TAB / name).write_text(body)


def mpl_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "grid.color": "#e6e6e6",
        "grid.linewidth": 0.5, "lines.linewidth": 1.4, "lines.markersize": 4.5,
        "pdf.fonttype": 42,
    })


# --------------------------------------------------------------------- loaders
def load_valid_requests(paths) -> set:
    valid = set()
    for sub in ("final", "revision"):
        for f in (ROOT / paths["prompts_dir"] / sub).glob("*.json"):
            valid.add(tuple(f.stem.split("__")))
    return valid


def main_rankings(model: str, paths, valid) -> pd.DataFrame:
    df = pd.concat([ra.load_rankings([ROOT / paths["rankings_dir"]], model),
                    ra.load_rankings([ROOT / (paths["rankings_dir"] + "_revision")], model)], ignore_index=True)
    return df[[(q, c, v) in valid for q, c, v in zip(df.query_id, df.condition, df.variant)]]


def response_status(model: str, valid) -> dict[str, tuple[int, int]]:
    """(valid, total) per request set, read from raw responses (the commit markers)."""
    out = {}
    sets = {"JTH": ["raw_responses", "raw_responses_revision"], "Djinni": ["raw_responses_djinni"],
            "Pool size": ["raw_responses_poolsize"]}
    for label, dirs in sets.items():
        ok = tot = 0
        for d in dirs:
            for f in (ROOT / "artifacts" / d).glob(f"{model}__listwise__*.json"):
                parts = f.stem.split("__")
                if d == "raw_responses" and (parts[2], parts[3], parts[4]) not in valid:
                    continue  # stale pilot / smoke-test files in the shared cache
                st = json.loads(f.read_text()).get("status")
                tot += 1
                ok += st == "ok"
        out[label] = (ok, tot)
    return out


# ---------------------------------------------------------------------- tables
def table_validity(valid) -> None:
    rows = []
    for key, name in MODELS:
        s = response_status(key, valid)
        cells = []
        for lab in ("JTH", "Djinni", "Pool size"):
            ok, tot = s[lab]
            cells.append(f"{ok:,}/{tot:,} ({100 * ok / tot:.2f}\\%)" if tot else "--")
        allok, alltot = sum(v[0] for v in s.values()), sum(v[1] for v in s.values())
        note(f"validity {name}: {allok}/{alltot} = {100 * allok / alltot:.2f}%")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    write("validity.tex", "\n".join(rows) + "\n")


def table_effectiveness() -> None:
    metrics = [("hit_rate_at_1", "HR@1"), ("hit_rate_at_5", "HR@5"), ("hit_rate_at_10", "HR@10"),
               ("mrr", "MRR"), ("ndcg_at_10", "NDCG@10")]
    rows, retr = [], None
    for key, name in MODELS:
        t = pd.read_csv(ROOT / "artifacts" / "tables" / f"final_{key}_table3_rq1_paired_effectiveness.csv").set_index("metric")
        q = np.asarray(benjamini_hochberg(t.loc[[m for m, _ in metrics], "raw_p_value"].tolist())
                       ["adjusted_p_values"], dtype=float)
        if retr is None:
            retr = [t.loc[m, "retriever_mean"] for m, _ in metrics]
        cells = []
        for (m, _), qq in zip(metrics, q):
            v, d = t.loc[m, "llm_mean"], t.loc[m, "diff_mean"]
            mark = ("$^{\\downarrow}$" if d < 0 else "$^{\\uparrow}$") if qq < 0.05 else ""
            cells.append(f"{v:.3f}{mark}")
        nsig = int((q < 0.05).sum())
        note(f"effectiveness {name}: MRR {t.loc['mrr', 'llm_mean']:.3f} (diff {t.loc['mrr', 'diff_mean']:+.3f}); "
             f"significant worse metrics {nsig}/5")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    head = "Retriever & " + " & ".join(f"{v:.3f}" for v in retr) + " \\\\\n\\midrule\n"
    write("effectiveness.tex", head + "\n".join(rows) + "\n")


def table_e1(res: pd.DataFrame) -> None:
    """Delta with 95% CI and the primary-margin class, JTH and Djinni side by side."""
    for fam, fname in (("E1_paired_excess", "e1_jth.tex"), ("D49_djinni", "e1_djinni.tex")):
        sub = res[res.family == fam].set_index(["model", "relation"])
        rows = []
        for mr, mrname in MRS:
            cells = []
            for key, _ in MODELS:
                if (key, mr) not in sub.index:
                    cells.append("--")
                    continue
                r = sub.loc[(key, mr)]
                sym = CLS[r.class_primary]
                txt = f"{r.Delta:.3f}".replace("-", "$-$")
                if sym == "I":
                    txt = f"\\textbf{{{txt}}}$^{{\\mathrm{{I}}}}$"
                elif sym != "S":
                    txt = f"{txt}$^{{\\mathrm{{{sym}}}}}$"
                cells.append(txt)
            rows.append(f"{mrname} & " + " & ".join(cells) + " \\\\")
        write(fname, "\n".join(rows) + "\n")
    # class counts under the three margins
    for fam in ("E1_paired_excess", "D49_djinni"):
        sub = res[(res.family == fam) & res.model.isin(NAME)]
        for m in ("strict", "primary", "lenient"):
            c = sub[f"class_{m}"].value_counts().to_dict()
            note(f"{fam} classes ({m} margin, n={len(sub)} cells): {c}")


def table_e2(res: pd.DataFrame, cov: pd.DataFrame) -> None:
    sub = res[res.family == "E2_greedy_T0"].set_index(["model", "relation"])
    e1 = res[res.family == "E1_paired_excess"].set_index(["model", "relation"])
    rows = []
    for mr, mrname in MRS:
        cells = []
        for key, _ in LOCAL:
            r, n = sub.loc[(key, mr)], e1.loc[(key, mr)]
            sym = CLS[r.class_primary]
            cells.append(f"{f3(n.Delta)} & {f3(r.Delta)}" + ("" if sym == "S" else f"$^{{\\mathrm{{{sym}}}}}$"))
        rows.append(f"{mrname} & " + " & ".join(cells) + " \\\\")
    write("e2_t0.tex", "\n".join(rows) + "\n")
    for key, name in LOCAL:
        c = cov.set_index("model").loc[key]
        note(f"E2 determinism {name}: queries={c.E2_determinism_queries} all_identical={c.E2_determinism_all_identical}")


def table_e4(res: pd.DataFrame) -> None:
    dec = res[res.family == "E4_order_id_decomposition"].set_index(["model", "relation"])
    con = res[res.family == "E4_2x2_contrasts"].set_index(["model", "relation"])
    rows = []
    for key, name in MODELS:
        def cell(tab, rel):
            r = tab.loc[(key, rel)]
            sym = CLS[r.class_primary]
            s = f"{f3(r.Delta)} [{f3(r.ci95_low)}, {f3(r.ci95_high)}]"
            return s + ("" if sym == "S" else f"$^{{\\mathrm{{{sym}}}}}$")
        rows.append(f"{name} & {cell(dec, 'MR_JOB_ORDER')} & {cell(con, 'position_effect')} & "
                    f"{cell(con, 'tag_effect')} & {cell(con, 'interaction(jo-fx-id)')} & {cell(dec, 'MR_NEUTRAL_ID')} \\\\")
        jo, pos, tag = (dec.loc[(key, "MR_JOB_ORDER")].Delta, con.loc[(key, "position_effect")].Delta,
                        con.loc[(key, "tag_effect")].Delta)
        note(f"E4 {name}: job order {jo:.3f}, position {pos:.3f} ({100 * pos / jo:.0f}% of job order), tag {tag:.3f}")
    write("e4.tex", "\n".join(rows) + "\n")


def table_e6() -> None:
    m = pd.read_csv(REV / "D53_e6_fair_means.csv").set_index("model")
    c = pd.read_csv(REV / "D53_e6_fair_contrasts.csv")
    rows = []
    for key, name in MODELS:
        r = m.loc[key]

        def ci(contrast):
            x = c[(c.model == key) & (c.contrast == contrast)].iloc[0]
            return f"{x['mean']:+.3f}".replace("-", "$-$")

        rows.append(
            f"{name} & {r.mrr_retriever:.3f} & {r.mrr_single_source:.3f} & {r.mrr_single_random:.3f} & "
            f"{r.mrr_psc:.3f} & {ci('mrr_psc - mrr_single_random')} & "
            f"{r.stab_single_diffperm:.3f} & {r.stab_psc:.3f} & {ci('stab_psc - stab_single_diffperm')} \\\\")
        for _, x in c[c.model == key].iterrows():
            note(f"D53 {name}: {x.contrast} = {x['mean']:+.4f} [{x.ci95_low:+.4f}, {x.ci95_high:+.4f}] (n={x.n})")
        note(f"D53 {name}: anchoring RBO to retriever: source {r.anchor_single_source:.3f}, "
             f"random {r.anchor_single_random:.3f}, PSC {r.anchor_psc:.3f}")
    write("e6.tex", "\n".join(rows) + "\n")


def table_repeat(res: pd.DataFrame, cov: pd.DataFrame, paths, valid) -> None:
    covi = cov.set_index("model")
    rows = []
    for key, name in MODELS:
        df = main_rankings(key, paths, valid)
        rep = ra.repeat_rbo(df)
        dj = ra.repeat_rbo(ra.load_rankings([ROOT / (paths["rankings_dir"] + "_djinni")], key))
        note(f"repeat RBO {name}: JTH {rep.mean():.3f} (n={len(rep)}), Djinni {dj.mean():.3f} (n={len(dj)}); "
             f"share of queries with 3 identical JTH repeats {np.mean(np.isclose(rep, 1.0)):.3f}")
        k10, k20, k40 = (covi.loc[key, f"pool_K{k}_mean_repeat_rbo"] for k in (10, 20, 40))
        rows.append(f"{name} & {rep.mean():.3f} & {np.mean(np.isclose(rep, 1.0)):.2f} & {dj.mean():.3f} & "
                    f"{k10:.3f} & {k20:.3f} & {k40:.3f} \\\\")
    write("repeat.tex", "\n".join(rows) + "\n")


def table_monotonicity() -> None:
    rows = []
    for key, name in MODELS:
        d = pd.read_csv(ROOT / "artifacts" / "tables" / f"final_{key}_monotonicity.csv")
        d = d[d.new_rank.notna() & d.original_rank.notna()]
        worse = (d.new_rank > d.original_rank).mean()
        same = (d.new_rank == d.original_rank).mean()
        better = (d.new_rank < d.original_rank).mean()
        note(f"counterfactual skill addition {name}: n={len(d)} improves {better:.3f} unchanged {same:.3f} worsens {worse:.3f}")
        change = d.original_rank - d.new_rank  # positive = moved up
        at_top = d.original_rank == 1
        note(f"counterfactual detail {name}: already at rank 1 {at_top.mean():.3f}; "
             f"unchanged while already at rank 1 {((change == 0) & at_top).mean():.3f}; "
             f"median positions up {change[change > 0].median():.1f}; median positions down {(-change[change < 0]).median():.1f}; "
             f"in top 3 before {(d.original_rank <= 3).mean():.3f} after {(d.new_rank <= 3).mean():.3f}")
        rows.append(f"{name} & {len(d)} & {100 * better:.1f}\\% & {100 * same:.1f}\\% & {100 * worse:.1f}\\% \\\\")
    write("monotonicity.tex", "\n".join(rows) + "\n")


def rbo_reference_values() -> None:
    """Interpretive anchors for RBO(p=0.9) on 20-item lists."""
    base = tuple(range(20))
    for a, b in ((1, 2), (2, 3), (4, 5)):
        s = list(base)
        s[a], s[b] = s[b], s[a]
        note(f"1 - RBO for swap of ranks {a + 1}-{b + 1}: {1 - ra.rbo(base, tuple(s)):.4f}")
    rng = random.Random(42)
    vals = []
    for _ in range(20000):
        p = list(base)
        rng.shuffle(p)
        vals.append(ra.rbo(base, tuple(p)))
    note(f"RBO between two independent uniformly random 20-permutations: mean {np.mean(vals):.3f}")


def empty_profile_check(paths, valid) -> None:
    """Robustness: E1 Delta with and without the candidates whose rendered profile is empty."""
    empty = set()
    for f in (ROOT / paths["prompts_dir"] / "final").glob("*__source__source.json"):
        if not any(json.loads(f.read_text())["ranking_request"]["candidate_fields"].values()):
            empty.add(f.stem.split("__")[0])
    note(f"empty candidate profiles in the JTH sample: {len(empty)}/500")
    for key, name in MODELS:
        df = main_rankings(key, paths, valid)
        rep, src = ra.repeat_rbo(df), ra.source_rep1(df)
        for mr, mrname in MRS:
            d = (rep - ra.mr_rbo(df, mr, src)).dropna()
            ne = d[~d.index.isin(empty)]
            note(f"empty-profile check {name} {mrname}: all {d.mean():.3f} (n={len(d)}) "
                 f"non-empty {ne.mean():.3f} (n={len(ne)})")


def drift_check(paths, valid) -> None:
    """GPT-5.6 Luna: SOURCE rep1 (Sep 2026) vs rep2/rep3 (Dec 2026) against Dec-Dec agreement."""
    month = {}
    for f in (ROOT / "artifacts" / "raw_responses").glob("gpt56_luna__listwise__*__source__source__rep*.json"):
        p = f.stem.split("__")
        month[(p[2], int(p[-1][3:]))] = json.loads(f.read_text())["utc_timestamp"][:7]
    df = main_rankings("gpt56_luna", paths, valid)
    s = df[df.condition == "source"]
    R = {(q, r): tuple(x) for q, r, x in zip(s.query_id, s.replicate, s.ranking)}
    cross, dec = [], []
    for q in sorted({q for q, _ in R}):
        if [month.get((q, i)) for i in (1, 2, 3)] == ["2026-09", "2026-12", "2026-12"] and all((q, i) in R for i in (1, 2, 3)):
            cross.append(np.mean([ra.rbo(R[(q, 1)], R[(q, 2)]), ra.rbo(R[(q, 1)], R[(q, 3)])]))
            dec.append(ra.rbo(R[(q, 2)], R[(q, 3)]))
    x = np.array(cross) - np.array(dec)
    rng = np.random.default_rng(42)
    b = x[rng.integers(0, len(x), (10_000, len(x)))].mean(axis=1)
    note(f"Luna drift check (n={len(x)} queries): Sep-Dec {np.mean(cross):.4f} vs Dec-Dec {np.mean(dec):.4f}; "
         f"diff {x.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]")


# --------------------------------------------------------------------- figures
def fig_e1(res: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    for ax, (fam, title) in zip(axes, (("E1_paired_excess", "JTH (n $\\leq$ 500 queries)"),
                                        ("D49_djinni", "Djinni (n $\\leq$ 500 queries)"))):
        sub = res[res.family == fam].set_index(["model", "relation"])
        ax.axvspan(-EPS, EPS, color="#eeeeee", zorder=0, lw=0)
        ax.axvline(0, color="#999999", lw=0.6, zorder=1)
        for i, (mr, mrname) in enumerate(MRS):
            for j, (key, name) in enumerate(MODELS):
                if (key, mr) not in sub.index:
                    continue
                r = sub.loc[(key, mr)]
                y = i + (j - 2) * 0.15
                col, mk = STYLE[key]
                ax.plot([r.ci95_low, r.ci95_high], [y, y], color=col, lw=1.0, zorder=2)
                filled = r.class_primary == "sensitive"
                ax.plot(r.Delta, y, marker=mk, ms=4.5, zorder=3, color=col,
                        mfc=col if filled else "white", mec=col, mew=1.0, ls="none",
                        label=name if i == 0 else None)
        ax.set_yticks(range(len(MRS)), [n for _, n in MRS])
        ax.set_xlabel("Excess sensitivity $\\Delta$ (RBO, $p=0.9$)")
        ax.set_title(title)
        ax.grid(axis="x")
    axes[0].invert_yaxis()  # shared y: invert once, job order on top
    axes[1].text(0.25, 3, "n/a (no skill list\nin Djinni)", fontsize=6.5, color="#666666", va="center", ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(MODELS), frameon=False, bbox_to_anchor=(0.55, 1.07),
               handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_e1_delta.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_lines(res: pd.DataFrame, kind: str) -> None:
    if kind == "pool":
        mrs = ["MR_JOB_ORDER", "MR_SERIALIZATION", "MR_JOB_FIELD_ORDER", "MR_INSTRUCTION_PARAPHRASE"]
        xs, fams, models = [10, 20, 40], ["D50_pool_K10", "D50_pool_K20_ref", "D50_pool_K40"], MODELS
        xlabel, out = "Pool size $K$", "fig_poolsize.pdf"
    else:
        mrs = ["MR_JOB_ORDER", "MR_SERIALIZATION", "MR_JOB_FIELD_ORDER", "MR_INSTRUCTION_PARAPHRASE"]
        xs, models = [0.0, 0.3, 0.7, 1.0], LOCAL
        xlabel, out = "Sampling temperature $T$", "fig_temperature.pdf"
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True)
    for ax, mr in zip(axes, mrs):
        ax.axhspan(-EPS, EPS, color="#eeeeee", zorder=0, lw=0)
        ax.axhline(0, color="#999999", lw=0.6)
        for key, name in models:
            col, mk = STYLE[key]
            ys, lo, hi, xx = [], [], [], []
            for x in xs:
                if kind == "pool":
                    fam = fams[xs.index(x)]
                else:
                    native = {"qwen3_14b_mlx_4bit_constrained_v3": 0.7, "gemma3_12b_mlx_4bit_final": 1.0,
                              "gpt_oss_20b_mlx_final": 1.0}[key]
                    fam = ("E3_temp_native" if x == native else
                           "E3_temp_t" + f"{int(round(x * 10)):02d}")
                rows = res[(res.model == key) & (res.relation == mr) &
                           (res.family == (fam if not (kind == "temp" and x == 0.0) else "E2_greedy_T0"))]
                if kind == "temp" and x == 0.0:
                    # T = 0: E2 on all 500 queries; repeat baseline is 1 by determinism (Delta = 1 - RBO_r)
                    pass
                if rows.empty:
                    continue
                r = rows.iloc[0]
                xx.append(x)
                ys.append(r.Delta)
                lo.append(r.ci95_low)
                hi.append(r.ci95_high)
            if not xx:
                continue
            ax.fill_between(xx, lo, hi, color=col, alpha=0.12, lw=0)
            ax.plot(xx, ys, color=col, marker=mk, label=name)
        ax.set_title(MRNAME[mr])
        ax.set_xticks(xs)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y")
    axes[0].set_ylabel("$\\Delta$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(FIG / out, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    paths = load_config("paths", ROOT)
    valid = load_valid_requests(paths)
    res = pd.read_csv(REV / "revision_results.csv")
    cov = pd.read_csv(REV / "revision_coverage.csv")
    needed = {"E1_paired_excess", "D49_djinni", "E2_greedy_T0", "E3_temp_t03", "E4_2x2_contrasts", "D50_pool_K40"}
    missing = needed - set(res.family)
    assert not missing, f"revision_results.csv lacks {missing}: rerun scripts/27 with all parts and --temps"

    rbo_reference_values()
    table_validity(valid)
    table_effectiveness()
    table_repeat(res, cov, paths, valid)
    table_e1(res)
    table_e2(res, cov)
    table_e4(res)
    table_e6()
    table_monotonicity()
    empty_profile_check(paths, valid)
    drift_check(paths, valid)
    mpl_style()
    fig_e1(res)
    fig_lines(res, "pool")
    fig_lines(res, "temp")
    for fam in ("D50_pool_K10", "D50_pool_K20_ref", "D50_pool_K40"):
        for _, r in res[res.family == fam].iterrows():
            note(f"{fam} {NAME.get(r.model, r.model)} {r.relation}: {r.Delta:.3f} [{r.ci95_low:.3f}, {r.ci95_high:.3f}] "
                 f"n={r.n} {r.class_primary}")
    for _, r in res[res.family.str.startswith("E3")].iterrows():
        note(f"{r.family} {NAME.get(r.model, r.model)} {r.relation}: {r.Delta:.3f} {r.class_primary} "
             f"repeat={r.get('mean_repeat_rbo', float('nan')):.3f}")
    (TAB / "numbers.txt").write_text("\n".join(numbers) + "\n")
    print("\n".join(numbers))


if __name__ == "__main__":
    main()
