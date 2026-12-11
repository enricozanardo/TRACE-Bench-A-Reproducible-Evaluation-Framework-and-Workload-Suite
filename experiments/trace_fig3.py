"""TRACE-Bench Axis B: regenerate the formatted explanation trace (Figure 3).

Reproduces the recorded compliance run of the W3 PYNQ-Z2 campaign
(score-guided proposal, temperature 0.05, N=100, seed 12345, 3 warm-up and
20 timed calls on one generator; the archived estimate is the last call) on
the host, and emits:

* the archived run-level trace (SNIS-weighted mean satisfaction per rule,
  query estimate, ESS);
* a world-level trace for the highest-weight sample of that same final draw,
  with every intermediate Lukasiewicz degree from atom values to energy;
* a uniform-proposal reference for the Gibbs-measure expectation of the query,
  because the engine weights samples by exp(E) without dividing by the
  proposal density, so the score-guided estimate targets q(I) exp(E(I)).

Usage
-----
    python trace_fig3.py --accelerator /path/to/limen-ai-accelerator \
        --output trace_fig3.json

Requires the limen-ai package (for KB construction) and the accelerator
bridge modules on the path. Integrity: every number written is computed here.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

SEED = 12345
N_SAMPLES = 100
WARMUP = 3
REPEATS = 20
TEMPERATURE = 0.05
N_REFERENCE = 2_000_000
REFERENCE_SEEDS = [20260426, 42, 43, 44]
QUERY = "breachLikely(AuthService)"


def luk_and(a: float, b: float) -> float:
    return max(0.0, a + b - 1.0)


def luk_not(a: float) -> float:
    return 1.0 - a


def luk_implies(a: float, b: float) -> float:
    return min(1.0, 1.0 - a + b)


def run(accelerator: str, output: str) -> dict:
    sys.path.insert(0, accelerator)
    from bridge import demo_kb
    from bridge.kbpack_format import compile_kb
    from bridge.runtime import AcceleratedImportanceSampler

    kb, assignment = demo_kb.build_compliance_kb()
    pack = compile_kb(kb, assignment, proposal_temperature=TEMPERATURE,
                      domain="cybersecurity")
    atoms = list(pack.atoms)

    sampler = AcceleratedImportanceSampler(pack, rng=np.random.default_rng(SEED))
    call_estimates = []
    for _ in range(WARMUP + REPEATS - 1):
        call_estimates.append(sampler.estimate_atom(QUERY, num_samples=N_SAMPLES).estimate)

    # Final call, replicated step by step so the draw itself is available.
    state = sampler.rng.bit_generator.state
    result = sampler.estimate_atom(QUERY, num_samples=N_SAMPLES)
    sampler.rng.bit_generator.state = state
    assignments, weights, satisfaction = sampler.draw(N_SAMPLES)
    q_idx = atoms.index(QUERY)
    estimate_check = float(np.sum(weights * assignments[:, q_idx]) / np.sum(weights))
    assert abs(estimate_check - result.estimate) < 1e-12
    call_estimates.append(result.estimate)
    calls = np.array(call_estimates)

    best = int(np.argmax(weights))
    x = {a: float(assignments[best, i]) for i, a in enumerate(atoms)}
    mfa = x["hasMFA(AuthService)"]
    mon = x["hasMonitoring(AuthService)"]
    mit = x["riskMitigated(AuthService)"]
    brc = x["breachLikely(AuthService)"]

    weights_by_name = {f.name: float(f.weight) for f in kb.formulas}
    w1 = weights_by_name["mfa_monitoring_mitigates"]
    w2 = weights_by_name["mitigation_reduces_breach"]
    body1 = luk_and(mfa, mon)
    act1 = luk_implies(body1, mit)
    not_b = luk_not(brc)
    act2 = luk_implies(mit, not_b)
    energy_world = w1 * act1 + w2 * act2

    # Engine-side recomputation of the same world for fidelity.
    eng_energy_vec = float(satisfaction[best] @ np.array([f.weight for f in pack.formulas]))

    from limen.explanations import summarize_rule_contributions
    from limen.core import TruthAssignment
    ta = TruthAssignment()
    atom_objs = {str(a): a for f in kb.formulas for a in _atoms_of(f.formula)}
    for name, val in x.items():
        ta.set(atom_objs[name], val)
    engine_rows = [
        {"rule": r.name, "weight": r.weight, "activation": float(r.activation),
         "contribution": float(r.contribution)}
        for r in summarize_rule_contributions(kb, ta)
    ]

    # Uniform-proposal reference: exp(E) weights are then correct SNIS weights
    # for the Gibbs measure on [0,1]^n.
    w_arr = np.array([f.weight for f in pack.formulas])
    refs = []
    for s in REFERENCE_SEEDS:
        rng = np.random.default_rng(s)
        u = rng.uniform(0.0, 1.0, size=(N_REFERENCE, len(atoms)))
        sat = _satisfaction(u, atoms)
        e = sat @ w_arr
        wt = np.exp(e - e.max())
        refs.append({
            "seed": s,
            "gibbs_query_expectation": float(np.sum(wt * u[:, q_idx]) / wt.sum()),
            "ess": float(wt.sum() ** 2 / np.sum(wt ** 2)),
        })
    ref_vals = np.array([r["gibbs_query_expectation"] for r in refs])

    out = {
        "protocol": {
            "kb": "compliance (bridge/demo_kb.build_compliance_kb)",
            "atoms": atoms,
            "proposal": "score-guided Gaussian, clipped to [0,1]",
            "proposal_centres": list(map(float, pack.centers)),
            "temperature": TEMPERATURE,
            "n_samples": N_SAMPLES,
            "seed": SEED,
            "warmup": WARMUP,
            "repeats": REPEATS,
            "weights": "exp(E - max E); proposal density not divided out",
        },
        "run_level_trace": {
            "query": QUERY,
            "estimate": float(result.estimate),
            "ess": float(result.effective_sample_size),
            "rule_mean_satisfaction": result.activations,
            "spread_over_calls": {
                "n_calls": int(calls.size),
                "mean": float(calls.mean()),
                "std": float(calls.std(ddof=1)),
                "min": float(calls.min()),
                "max": float(calls.max()),
            },
            "archived_pynq_ps": {"estimate": 0.3936398956774121,
                                 "ess": 98.61382746377035,
                                 "source": "ps_timing_pynqz2.json (on-device)"},
        },
        "world_level_trace": {
            "selection": "highest-weight sample of the final draw",
            "sample_index": best,
            "normalised_weight": float(weights[best] / weights.sum()),
            "atoms": x,
            "R1": {"weight": w1, "body_and": body1, "activation": act1,
                   "contribution": w1 * act1},
            "R2": {"weight": w2, "not_head": not_b, "activation": act2,
                   "contribution": w2 * act2},
            "energy": energy_world,
            "energy_engine_kernel": eng_energy_vec,
            "energy_engine_explanations": float(sum(r["contribution"] for r in engine_rows)),
            "engine_rows": engine_rows,
        },
        "uniform_reference": {
            "n_samples": N_REFERENCE,
            "per_seed": refs,
            "mean": float(ref_vals.mean()),
            "std": float(ref_vals.std(ddof=1)),
        },
    }
    with open(output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    return out


def _atoms_of(node):
    if getattr(node, "atom", None) is not None:
        yield node.atom
    for child in getattr(node, "children", ()) or ():
        yield from _atoms_of(child)


def _satisfaction(u: np.ndarray, atoms: list[str]) -> np.ndarray:
    i = {a: k for k, a in enumerate(atoms)}
    mfa = u[:, i["hasMFA(AuthService)"]]
    mon = u[:, i["hasMonitoring(AuthService)"]]
    mit = u[:, i["riskMitigated(AuthService)"]]
    brc = u[:, i["breachLikely(AuthService)"]]
    body = np.maximum(0.0, mfa + mon - 1.0)
    r1 = np.minimum(1.0, 1.0 - body + mit)
    r2 = np.minimum(1.0, 1.0 - mit + (1.0 - brc))
    return np.stack([r1, r2], axis=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--accelerator", required=True)
    p.add_argument("--output", default="trace_fig3.json")
    a = p.parse_args()
    out = run(a.accelerator, a.output)
    print(json.dumps({k: out[k] for k in ("run_level_trace", "world_level_trace")}, indent=2))
    print(json.dumps(out["uniform_reference"], indent=2))


if __name__ == "__main__":
    main()
