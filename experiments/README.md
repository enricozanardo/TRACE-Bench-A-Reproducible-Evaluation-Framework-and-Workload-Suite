# TRACE-Bench companion experiments

Companion artefacts for the TRACE-Bench manuscript (double-anonymised review).

## Axis A: classical Boolean MLN baseline

```bash
python3 axis_a_mln_baseline.py --output reference_results.json
```

Dependencies: `numpy`, `scipy`. Wall-clock: a few seconds.

| Quantity | Protocol |
|---|---|
| Shared Horn KB | `n=6`, `m=10`, structure seed `20260426`, `weight_scale=0.5` (matches W1 archive) |
| Continuous Łukasiewicz IS | seeds `{20260426,42,43,44}`, `N=200000` samples |
| Classical Boolean MLN | exact \(\log Z\) via \(2^6\) enumeration; bit-flip Gibbs `N=20000` steps, burn-in `5000` |

Canonical output: `reference_results.json`.

Continuous and Boolean \(\log Z\) live on different domains (unit cube vs Boolean hypercube); the table is a protocol-compatibility demonstration, not an engine ranking.

## W4: retrieval-mismatch negative control (reviewed, fair @k)

| File | Protocol | LIMEN F1 | BM25 F1 | Notes |
|---|---|---:|---:|---|
| `w4_retrieval_mismatch_n50.json` | unfair: BM25@10 vs reranker pool 5 / return 3 | 0.159 | 0.163 | Legacy asymmetric run |
| `w4_fair_k10_n50_qwen.json` | fair: `eval_k=10`, `pool_k=10`, qwen2.5:1.5b | 0.163 | 0.163 | Set-F1 tie (same retrieved set) |
| `w4_fair_k10_pool20_n50_qwen.json` | fair: `eval_k=10`, `pool_k=20`, qwen2.5:1.5b | 0.160 | 0.163 | Wider pool; still below BM25 |
| `w4_failure_analysis.json` | per-query diagnostics | — | — | Failure-mode summary |

The legacy file `use_cases/benchmarks/results/comparison.json` (2026-01-02) omitted `n` and is **not** cited in the manuscript.

Reproduce fair @10 (project `.venv`):

```bash
cd use_cases/benchmarks
../../.venv/bin/python compare_baselines.py \
  --mode=case_law --limit=50 \
  --models=bm25,limen-reranker \
  --eval-k=10 --rerank-pool-k=10 \
  --per-case \
  --limen-model=ollama/qwen2.5:1.5b \
  --output=results/comparison_w4_n50_fair_k10_qwen
```

Harness flags: `--eval-k`, `--rerank-pool-k`, `--per-case`, `--limen-model`.

## Round-2 revision campaigns

All scripts are deterministic given the seeds they declare. Dependencies: `numpy`, `scipy`, `pandas`; `pslpython==2.4.1` with a Java runtime for the PSL script.

| Script | Output | Purpose | Runtime |
|---|---|---|---|
| `axis_a_mln_baseline.py` | `reference_results.json` | Boolean MLN baseline; now reports both `ESS_AR1` (lag-1) and Geyer `ESS_IPS` | seconds |
| `axis_c_locality.py` | `axis_c_locality.json` | Axis C: clamp each atom to 0.9 / 0.1, 10 seeds, W1 KB and 10-atom chain; trace-level and marginal locality by factor-graph distance | ~35 s |
| `w1_robustness.py` | `w1_robustness.json` | Reference log Z, Axis A pass condition, defective estimator, 10-seed mixing/Laplace, 10 extra KBs, ESS and variance vs n, saturation | ~3.5 min |
| `axis_a_psl_baseline.py` | `axis_a_psl_baseline.json` | PSL (linear hinges, ADMM MAP) vs SNIS on the same frozen KBs; exact LP MAP oracle; override locality; latency | ~10 s |
| `w4_bootstrap_ci.py` | `w4_bootstrap_ci.json` | Paired bootstrap 95% CI for W4 (pool_k=20, eval_k=10) from archived per-case JSON | <1 s |
| `trace_fig3.py` | `trace_fig3.json` | Regenerates the Axis B trace (Figure 4) from the compliance KB with the W3 protocol | ~2 s |

```bash
python axis_a_mln_baseline.py --output reference_results.json
python axis_c_locality.py --output axis_c_locality.json
python w1_robustness.py --output w1_robustness.json
python axis_a_psl_baseline.py --output axis_a_psl_baseline.json
python w4_bootstrap_ci.py --output w4_bootstrap_ci.json
python trace_fig3.py --accelerator /path/to/accelerator --output trace_fig3.json
```

`trace_fig3.py` needs the engine package and its accelerator bridge, which are withheld during double-anonymised review. Its JSON output is included so that every number in the regenerated trace can be checked by hand. PSL's ADMM MAP state is not unique on these KBs (all clauses satisfiable), so the PSL state values, but not the MAP energy, differ between runs; the JSON records the run reported in the paper together with the repeat spread.

## Integrity

All numeric claims transcribed into the paper from these JSON files are produced by the scripts above (or by the documented harness command). Do not invent scores for unfilled Path~E slots.
