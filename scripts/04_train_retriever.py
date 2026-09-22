#!/usr/bin/env python3
"""Train the primary first-stage retriever (Phase 8): Logistic Regression on
human-entered professional match features, with temporally-safe negative sampling.

Usage:
    python scripts/04_train_retriever.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from jth_mr.data.preprocess import read_canonical_parquet  # noqa: E402
from jth_mr.retrieval.eligibility import JobEligibilityIndex  # noqa: E402
from jth_mr.retrieval.logistic import LogisticRetriever  # noqa: E402
from jth_mr.utils.config import find_project_root, load_config  # noqa: E402
from jth_mr.utils.logging import get_logger  # noqa: E402
from jth_mr.utils.manifests import ManifestWriter, new_run_id  # noqa: E402
from jth_mr.utils.seeds import set_global_seed  # noqa: E402

logger = get_logger("scripts.04_train_retriever")


def evaluate_recall_at_k(retriever: LogisticRetriever, eval_df: pd.DataFrame, jobs: pd.DataFrame,
                          candidates: pd.DataFrame, k: int) -> dict:
    """Recall@K on a held-out split: fraction of (candidate, target_job, t) rows for
    which the target job appears in the retriever's Top-K among temporally eligible
    jobs. Negative candidates here are simply "all jobs with create_date <= t";
    this mirrors the eligibility rule used for the real candidate pools (Phase 9).
    """
    job_ids_set = set(jobs["job_id"])
    eligibility = JobEligibilityIndex(jobs)
    hits = 0
    n = 0
    for row in eval_df.itertuples(index=False):
        cid, jid, t = row.candidate_id, row.job_id, row.process_start_time
        if jid not in job_ids_set or pd.isna(t):
            continue
        eligible = eligibility.eligible_job_ids(t)
        if jid not in eligible:
            continue  # target itself not eligible at query time; not a fair test of the retriever
        top_k = retriever.top_k(cid, t, eligible.tolist(), candidates, jobs, k=k)
        hits += int(jid in top_k)
        n += 1
    return {"recall_at_k": hits / n if n else 0.0, "k": k, "n_evaluable": n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative-ratio", type=int, default=None,
                         help="Override configs/experiment.yaml: retriever.negative_ratio")
    args = parser.parse_args()

    root = find_project_root()
    paths_cfg = load_config("paths", root)
    exp_cfg = load_config("experiment", root)
    set_global_seed(exp_cfg["random_seed"])

    processed_dir = root / paths_cfg["processed_data_dir"]
    candidates = read_canonical_parquet(processed_dir / "candidates.parquet")
    jobs = read_canonical_parquet(processed_dir / "jobs.parquet")
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    validation_df = pd.read_parquet(processed_dir / "validation.parquet")

    negative_ratio = args.negative_ratio or exp_cfg["retriever"]["negative_ratio"]
    include_recency = exp_cfg["retriever"]["include_temporal_recency_feature"]

    run_id = new_run_id("retriever")
    mw = ManifestWriter(run_id, "train_retriever", root / paths_cfg["manifests_dir"], root, root / paths_cfg["vendor_jth_dir"])
    mw.mark_start()
    mw.set("negative_ratio", negative_ratio)
    mw.set("include_recency", include_recency)
    mw.set("random_seed", exp_cfg["random_seed"])

    logger.info("Training LogisticRetriever (negative_ratio=%d, include_recency=%s)...",
                negative_ratio, include_recency)
    retriever = LogisticRetriever(negative_ratio=negative_ratio, include_recency=include_recency,
                                   seed=exp_cfg["random_seed"])
    retriever.fit(train_df, candidates, jobs)

    k = exp_cfg["retriever"]["candidate_pool_size"]
    logger.info("Evaluating Recall@%d on validation split...", k)
    val_metrics = evaluate_recall_at_k(retriever, validation_df, jobs, candidates, k=k)
    logger.info("Validation Recall@%d = %.4f (n=%d)", k, val_metrics["recall_at_k"], val_metrics["n_evaluable"])
    mw.set("validation_metrics", val_metrics)

    models_dir = root / "artifacts" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "logistic_retriever.pkl"
    with model_path.open("wb") as fh:
        pickle.dump(retriever, fh)
    logger.info("Saved retriever to %s", model_path)
    mw.set("model_path", str(model_path))

    mw.mark_end()
    manifest_path = mw.write()
    logger.info("Manifest written to %s", manifest_path)


if __name__ == "__main__":
    main()
