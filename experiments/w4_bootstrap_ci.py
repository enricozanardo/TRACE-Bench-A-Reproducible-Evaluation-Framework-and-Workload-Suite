"""TRACE-Bench W4: paired bootstrap confidence intervals (archived per-case data).

Inputs (archived, unchanged):
  * w4_fair_k10_pool20_n50_qwen.json -- re-ranker, rerank_pool_k=20, eval_k=10;
  * w4_fair_k10_n50_qwen.json        -- rerank_pool_k=eval_k=10. Re-ranking
    within BM25@10 cannot change the retrieved set, so its per-case P/R/F1
    equal BM25@10 per-case scores; this is verified against the archived
    BM25 macro aggregates.

Outputs: macro F1 for both systems, the paired difference, percentile 95%
intervals from 10,000 paired resamples of the 50 queries, and the same
statistics restricted to queries with a non-empty LLM extraction.

Usage:  python w4_bootstrap_ci.py --output w4_bootstrap_ci.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np

B = 10_000
SEED = 20261211


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ci(x: np.ndarray, rng) -> dict:
    n = x.size
    idx = rng.integers(0, n, size=(B, n))
    boot = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(boot, 2.5)),
                                              float(np.percentile(boot, 97.5))], "n": int(n)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="w4_bootstrap_ci.json")
    a = p.parse_args()
    r20 = load("w4_fair_k10_pool20_n50_qwen.json")
    r10 = load("w4_fair_k10_n50_qwen.json")
    bm = {c["case_id"]: c for c in r10["per_case"]}
    rr = {c["case_id"]: c for c in r20["per_case"]}
    ids = sorted(set(bm) & set(rr))
    assert len(ids) == 50

    bm25_agg = next(x for x in r10["results"] if x["model"] == "BM25")
    f1_bm = np.array([bm[i]["f1"] for i in ids])
    assert abs(f1_bm.mean() - bm25_agg["f1"]) < 1e-12
    f1_rr = np.array([rr[i]["f1"] for i in ids])
    rr_agg = next(x for x in r20["results"] if x["model"].startswith("LIMEN"))
    assert abs(f1_rr.mean() - rr_agg["f1"]) < 1e-12

    rng = np.random.default_rng(SEED)
    diff = f1_rr - f1_bm
    nonempty = np.array([not rr[i]["extraction_empty"] for i in ids])
    out = {
        "protocol": {"eval_k": 10, "rerank_pool_k": 20, "n_queries": len(ids),
                     "bootstrap_resamples": B, "seed": SEED,
                     "bm25_per_case_source": "w4_fair_k10_n50_qwen.json (pool_k = eval_k: set equals BM25@10)"},
        "bm25_f1": ci(f1_bm, np.random.default_rng(SEED)),
        "reranker_f1": ci(f1_rr, np.random.default_rng(SEED)),
        "paired_difference_f1": ci(diff, rng),
        "queries_changed": int(np.sum(np.abs(diff) > 0)),
        "queries_better": int(np.sum(diff > 0)),
        "queries_worse": int(np.sum(diff < 0)),
        "extraction_empty_count": int((~nonempty).sum()),
        "nonempty_extraction": {
            "paired_difference_f1": ci(diff[nonempty], np.random.default_rng(SEED + 1)),
        },
        "failure_counts": {k: int(sum(rr[i]["failure"] == k for i in ids))
                           for k in sorted({rr[i]["failure"] for i in ids})},
    }
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
