"""TRACE-Bench Path E side-by-side: Lukasiewicz SNIS engine vs PSL (pslpython).

Both systems receive the same frozen ground Horn KB (no extraction):
  * W1 reference KB (n=6, m=10, structure seed 20260426, weight_scale 0.5);
  * W3 ten-atom implication chain (weight 2.0).

PSL encoding. Each clause  w : b_1 & ... & b_k -> h  becomes the linear
(non-squared) hinge rule  w: Dmy(Z) & A('b_1') & ... & A('b_k') -> A('h'),
where Dmy is a single observed atom with truth 1.0 (PSL rules need a variable;
Lukasiewicz conjunction with 1.0 is the identity). Empty-body clauses become
w: Dmy(Z) -> A('h'). PSL's distance to satisfaction is then 1 - sigma_c, so its
MAP state maximises the same energy E(I) = sum_c w_c sigma_c(I).

Quantities reported side by side:
  * query error: SNIS Gibbs expectation of the query atom vs a 4 x 2e6 reference
    (LIMEN); PSL returns a MAP state, not an expectation, so its error is
    reported against the exact MAP energy E* from a linear programme;
  * trace recomputation: whether the energy recomputed from the emitted
    record equals the engine's energy;
  * override locality: clamp atom j to 0.9 (PSL: observed atom; SNIS: fixed
    coordinate), max |change| over non-incident atoms;
  * latency (median of 10 warm repeats) and ESS under a fixed budget.

Usage:  python axis_a_psl_baseline.py --output axis_a_psl_baseline.json
Integrity: every number written is computed in this script.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from axis_a_mln_baseline import HornKB, make_random_horn_kb, KB_SEED
from axis_c_locality import chain_kb, classify, graph_distance, snis_marginals

N_SNIS = 200_000
N_REF = 2_000_000
REF_SEEDS = [20260426, 42, 43, 44]
SEEDS = list(range(1, 11))
CLAMP = 0.9
REPEATS = 10


def exact_map(kb: HornKB, clamp=None) -> tuple[float, np.ndarray]:
    """max_I sum_c w_c t_c s.t. t_c <= 1, t_c <= 1 - b_c + h_c,
    b_c >= sum(body) - (k-1), b_c >= 0 (b_c = 1 for empty body)."""
    n, m = kb.n_atoms, len(kb.clauses)
    nv = n + 2 * m
    c = np.zeros(nv)
    A, b = [], []
    bounds = [(0, 1)] * n + [(None, 1)] * m + [(0, 1)] * m
    for k, (h, body, w) in enumerate(kb.clauses):
        t, bb = n + k, n + m + k
        c[t] = -w
        row = np.zeros(nv); row[t] = 1; row[bb] = 1; row[h] = -1
        A.append(row); b.append(1.0)
        if body:
            row = np.zeros(nv); row[bb] = -1
            for j in body:
                row[j] = 1
            A.append(row); b.append(len(body) - 1.0)
        else:
            bounds[bb] = (1, 1)
    if clamp is not None:
        bounds[clamp[0]] = (clamp[1], clamp[1])
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method="highs")
    return float(-res.fun), res.x[:n]


def build_psl(kb: HornKB, name: str, clamp: tuple[int, float] | None):
    from pslpython.model import Model
    from pslpython.partition import Partition
    from pslpython.predicate import Predicate
    from pslpython.rule import Rule

    model = Model(name)
    a = Predicate("A", size=1)
    d = Predicate("Dmy", size=1)
    model.add_predicate(a)
    model.add_predicate(d)
    for h, body, w in kb.clauses:
        lhs = " & ".join(["Dmy(Z)"] + [f"A('{j}')" for j in body])
        model.add_rule(Rule(f"{w:.12f}: {lhs} -> A('{h}')"))
    d.add_data(Partition.OBSERVATIONS, pd.DataFrame([["d", 1.0]]))
    targets = [[str(j)] for j in range(kb.n_atoms) if clamp is None or j != clamp[0]]
    a.add_data(Partition.TARGETS, pd.DataFrame(targets))
    if clamp is not None:
        a.add_data(Partition.OBSERVATIONS, pd.DataFrame([[str(clamp[0]), clamp[1]]]))
    return model, a


def psl_map(kb: HornKB, name: str, clamp=None) -> tuple[np.ndarray, float]:
    model, a = build_psl(kb, name, clamp)
    t0 = time.perf_counter()
    res = model.infer(psl_options={"log4j.threshold": "ERROR"})
    dt = (time.perf_counter() - t0) * 1000.0
    df = res[a]
    x = np.zeros(kb.n_atoms)
    for _, row in df.iterrows():
        x[int(row.iloc[0])] = float(row["truth"])
    if clamp is not None:
        x[clamp[0]] = clamp[1]
    return x, dt


def run_kb(name: str, kb: HornKB, query: int) -> dict:
    e_star, x_lp = exact_map(kb)

    # PSL MAP and latency
    x_psl, _ = psl_map(kb, f"{name}_warm")
    reps = [psl_map(kb, f"{name}_r{r}") for r in range(REPEATS)]
    psl_ms = [r[1] for r in reps]
    rep_states = np.array([r[0] for r in reps])
    rep_spread = float((rep_states.max(axis=0) - rep_states.min(axis=0)).max())
    rep_energies = kb.energy_continuous(rep_states)
    e_psl = float(kb.energy_continuous(x_psl[None, :])[0])
    contrib = kb.sigma_continuous(x_psl[None, :])[0] * np.array([w for *_, w in kb.clauses])

    # LIMEN-style SNIS (uniform proposal): query expectation, ESS, latency
    ref = [snis_marginals(kb, N_REF, np.random.default_rng(s), None)[0][query] for s in REF_SEEDS]
    q_ref = float(np.mean(ref))
    snis_q, snis_ess, snis_ms = [], [], []
    for s in SEEDS:
        t0 = time.perf_counter()
        mu, _, ess = snis_marginals(kb, N_SNIS, np.random.default_rng(s), None)
        snis_ms.append((time.perf_counter() - t0) * 1000.0)
        snis_q.append(float(mu[query]))
        snis_ess.append(ess)
    # SNIS world-level trace fidelity on the highest-weight sample of seed 1
    rng = np.random.default_rng(SEEDS[0])
    I = rng.uniform(0, 1, size=(N_SNIS, kb.n_atoms))
    e = kb.energy_continuous(I)
    best = int(np.argmax(e))
    tr = kb.sigma_continuous(I[best][None, :])[0] * np.array([w for *_, w in kb.clauses])
    snis_trace_gap = abs(float(tr.sum()) - float(e[best]))

    # Override locality (one clamp per atom)
    loc = []
    for j in range(kb.n_atoms):
        cls = classify(kb, j)
        dist = graph_distance(kb, j)
        x_c, _ = psl_map(kb, f"{name}_clamp{j}", (j, CLAMP))
        d_psl = np.abs(x_c - x_psl)
        e_star_c, _ = exact_map(kb, (j, CLAMP))
        e_psl_c = float(kb.energy_continuous(x_c[None, :])[0])
        # Is the unclamped PSL state already optimal for the clamped problem
        # once atom j is overwritten? If so, a minimal-change MAP exists.
        x_keep = x_psl.copy(); x_keep[j] = CLAMP
        e_keep = float(kb.energy_continuous(x_keep[None, :])[0])
        mu0, se0, _ = snis_marginals(kb, N_SNIS, np.random.default_rng([j, 0]), None)
        mu1, se1, _ = snis_marginals(kb, N_SNIS, np.random.default_rng([j, 1]), (j, CLAMP))
        d_snis = np.abs(mu1 - mu0)
        tau = 3.0 * np.sqrt(se0 ** 2 + se1 ** 2)
        non_inc = [k for k, v in cls.items() if v != "incident"]
        inc = [k for k, v in cls.items() if v == "incident"]
        loc.append({
            "clamped_atom": j,
            "exact_map_energy_clamped": e_star_c,
            "psl_map_energy_gap_clamped": e_star_c - e_psl_c,
            "energy_gap_if_only_j_overwritten": e_star_c - e_keep,
            "psl_max_change_incident": float(d_psl[inc].max()) if inc else None,
            "psl_max_change_non_incident": float(d_psl[non_inc].max()) if non_inc else None,
            "snis_max_change_incident": float(d_snis[inc].max()) if inc else None,
            "snis_max_change_non_incident": float(d_snis[non_inc].max()) if non_inc else None,
            "snis_tau": float(tau.max()),
            "psl_change_by_distance": {str(dd): float(d_psl[k]) for k, dd in dist.items() if dd > 0},
        })

    def mx(key):
        v = [r[key] for r in loc if r[key] is not None]
        return float(max(v)) if v else None

    return {
        "name": name, "n_atoms": kb.n_atoms, "n_clauses": len(kb.clauses), "W": kb.W,
        "query_atom": query,
        "exact_map_energy": e_star, "lp_map_state": x_lp.tolist(),
        "psl": {
            "map_state": x_psl.tolist(),
            "map_energy_recomputed": e_psl,
            "map_energy_gap": e_star - e_psl,
            "repeat_state_max_spread": rep_spread,
            "repeat_energy_gap_max": float(e_star - rep_energies.min()),
            "query_map_value": float(x_psl[query]),
            "emits_rule_trace": False,
            "external_trace_sum_minus_energy": float(abs(contrib.sum() - e_psl)),
            "latency_ms_median": float(np.median(psl_ms)),
            "latency_ms_iqr": [float(np.percentile(psl_ms, 25)), float(np.percentile(psl_ms, 75))],
            "ess": None,
            "locality_max_change_non_incident": mx("psl_max_change_non_incident"),
            "locality_max_change_incident": mx("psl_max_change_incident"),
        },
        "snis": {
            "n_samples": N_SNIS,
            "query_reference": q_ref,
            "query_mean": float(np.mean(snis_q)),
            "query_std": float(np.std(snis_q, ddof=1)),
            "query_abs_error_mean": float(np.mean(np.abs(np.array(snis_q) - q_ref))),
            "ess_mean": float(np.mean(snis_ess)),
            "trace_sum_minus_energy": snis_trace_gap,
            "latency_ms_median": float(np.median(snis_ms)),
            "latency_ms_iqr": [float(np.percentile(snis_ms, 25)), float(np.percentile(snis_ms, 75))],
            "locality_max_change_non_incident": mx("snis_max_change_non_incident"),
            "locality_max_change_incident": mx("snis_max_change_incident"),
            "locality_tau_max": float(max(r["snis_tau"] for r in loc)),
        },
        "locality_per_clamp": loc,
    }


def main() -> None:
    logging.getLogger("pslpython").setLevel(logging.ERROR)
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="axis_a_psl_baseline.json")
    a = p.parse_args()
    import pslpython
    import platform
    w1 = make_random_horn_kb(6, 10, np.random.default_rng(KB_SEED), weight_scale=0.5)
    out = {"environment": {"python": platform.python_version(), "numpy": np.__version__,
                           "machine": platform.machine(),
                           "pslpython": getattr(pslpython, "__version__", "2.4.1")},
           "protocol": {"path": "E (frozen KB, extraction disabled)", "clamp_target": CLAMP,
                        "snis_samples": N_SNIS, "snis_seeds": SEEDS,
                        "psl_rules": "linear hinge, unsquared", "latency_repeats": REPEATS},
           "kbs": [run_kb("W1_reference_horn", w1, 5), run_kb("W3_chain_10", chain_kb(), 9)]}
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    for k in out["kbs"]:
        print(k["name"], "E*", k["exact_map_energy"])
        print(" psl", json.dumps(k["psl"]))
        print(" snis", json.dumps(k["snis"]))


if __name__ == "__main__":
    main()
