"""TRACE-Bench Axis C: intervention locality on Path E.

An override clamps atom j to a target degree t. For every other atom k the
Gibbs marginal E[I_k] on [0,1]^n is estimated with and without the clamp by
self-normalised importance sampling under a uniform proposal (the clamped
coordinate is fixed, the remaining coordinates are uniform), and the absolute
change |Delta_k| is recorded.

Atoms are classified by the factor graph of the ground KB:
  * incident       -- shares at least one clause with j (Markov blanket);
  * non-incident, connected -- no shared clause, but in the same connected
                    component as j;
  * disconnected   -- in a different connected component.
The tolerance is tau_k = 3 * SE(Delta_k), with SE from the delta-method SNIS
standard errors of the two independent estimates. A seed passes on a class
when max_k (|Delta_k| - tau_k) <= 0 over that class.

A trace-level check is also reported: for a fixed world, clamping j changes
the contribution w_c * sigma_c of a clause c only if c is incident to j; the
maximum change over non-incident clauses must be exactly zero.

KBs: the W1 reference Horn KB (n=6, m=10, structure seed 20260426,
weight_scale 0.5) and the W3 ten-atom implication chain (weight 2.0).

Usage:  python axis_c_locality.py --output axis_c_locality.json
Integrity: every number written is computed in this script.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from axis_a_mln_baseline import HornKB, make_random_horn_kb, KB_SEED

SEEDS = list(range(1, 11))
N_SAMPLES = 200_000
TARGETS = (0.9, 0.1)


def chain_kb(n_atoms: int = 10, weight: float = 2.0) -> HornKB:
    return HornKB(n_atoms=n_atoms,
                  clauses=[(i + 1, (i,), weight) for i in range(n_atoms - 1)])


def classify(kb: HornKB, j: int) -> dict[int, str]:
    n = kb.n_atoms
    scopes = [set(body) | {h} for h, body, _ in kb.clauses]
    adj = {k: set() for k in range(n)}
    for s in scopes:
        for a in s:
            adj[a] |= s - {a}
    comp, stack = {j}, [j]
    while stack:
        a = stack.pop()
        for b in adj[a] - comp:
            comp.add(b)
            stack.append(b)
    out = {}
    for k in range(n):
        if k == j:
            continue
        if k in adj[j]:
            out[k] = "incident"
        elif k in comp:
            out[k] = "non_incident_connected"
        else:
            out[k] = "disconnected"
    return out


def graph_distance(kb: HornKB, j: int) -> dict[int, int]:
    scopes = [set(body) | {h} for h, body, _ in kb.clauses]
    adj = {k: set() for k in range(kb.n_atoms)}
    for s in scopes:
        for a in s:
            adj[a] |= s - {a}
    dist, frontier = {j: 0}, [j]
    while frontier:
        nxt = []
        for a in frontier:
            for b in adj[a]:
                if b not in dist:
                    dist[b] = dist[a] + 1
                    nxt.append(b)
        frontier = nxt
    return dist


def snis_marginals(kb: HornKB, n: int, rng, clamp: tuple[int, float] | None):
    I = rng.uniform(0.0, 1.0, size=(n, kb.n_atoms))
    if clamp is not None:
        I[:, clamp[0]] = clamp[1]
    e = kb.energy_continuous(I)
    w = np.exp(e - e.max())
    sw = w.sum()
    mu = (w[:, None] * I).sum(axis=0) / sw
    se = np.sqrt(((w[:, None] * (I - mu)) ** 2).sum(axis=0)) / sw
    ess = float(sw ** 2 / (w ** 2).sum())
    return mu, se, ess


def trace_level_check(kb: HornKB, j: int, target: float, rng) -> float:
    """Max change of non-incident clause contributions for 1000 random worlds."""
    I = rng.uniform(0.0, 1.0, size=(1000, kb.n_atoms))
    J = I.copy()
    J[:, j] = target
    w = np.array([c[2] for c in kb.clauses])
    d = np.abs(kb.sigma_continuous(J) - kb.sigma_continuous(I)) * w
    non_inc = [c for c, (h, body, _) in enumerate(kb.clauses) if j != h and j not in body]
    return float(d[:, non_inc].max()) if non_inc else 0.0


def run_kb(name: str, kb: HornKB) -> dict:
    rows = []
    for j in range(kb.n_atoms):
        cls = classify(kb, j)
        for t in TARGETS:
            per_seed = []
            for s in SEEDS:
                rng = np.random.default_rng([s, j, int(t * 100)])
                mu0, se0, _ = snis_marginals(kb, N_SAMPLES, rng, None)
                mu1, se1, ess1 = snis_marginals(kb, N_SAMPLES, rng, (j, t))
                delta = np.abs(mu1 - mu0)
                tau = 3.0 * np.sqrt(se0 ** 2 + se1 ** 2)
                by = {}
                for c in ("incident", "non_incident_connected", "disconnected"):
                    ks = [k for k, v in cls.items() if v == c]
                    if not ks:
                        continue
                    by[c] = {
                        "max_abs_change": float(delta[ks].max()),
                        "max_excess_over_tau": float((delta[ks] - tau[ks]).max()),
                        "pass": bool((delta[ks] - tau[ks]).max() <= 0.0),
                    }
                per_seed.append({"seed": s, "ess_clamped": ess1, "by_class": by,
                                 "max_tau": float(tau.max()),
                                 "delta": delta.tolist(), "tau": tau.tolist()})
            summary = {}
            for c in ("incident", "non_incident_connected", "disconnected"):
                vals = [p["by_class"][c]["max_abs_change"] for p in per_seed if c in p["by_class"]]
                if vals:
                    summary[c] = {
                        "n_atoms": sum(v == c for v in cls.values()),
                        "max_abs_change_mean": float(np.mean(vals)),
                        "max_abs_change_std": float(np.std(vals, ddof=1)),
                        "pass_rate": float(np.mean([p["by_class"][c]["pass"] for p in per_seed])),
                    }
            rows.append({
                "clamped_atom": j, "target": t, "classes": cls, "summary": summary,
                "distance": graph_distance(kb, j),
                "tau_mean": float(np.mean([p["max_tau"] for p in per_seed])),
                "trace_level_max_change_non_incident":
                    trace_level_check(kb, j, t, np.random.default_rng(j)),
                "per_seed": per_seed,
            })
    return {"name": name, "n_atoms": kb.n_atoms, "n_clauses": len(kb.clauses),
            "W": kb.W, "rows": rows}


def aggregate(res: dict) -> dict:
    agg = {}
    for c in ("incident", "non_incident_connected", "disconnected"):
        vals, passes, n_cases = [], [], 0
        for r in res["rows"]:
            if c in r["summary"]:
                n_cases += 1
                for p in r["per_seed"]:
                    vals.append(p["by_class"][c]["max_abs_change"])
                    passes.append(p["by_class"][c]["pass"])
        if vals:
            agg[c] = {"n_clamp_cases": n_cases, "n_runs": len(vals),
                      "median_max_abs_change": float(np.median(vals)),
                      "max_max_abs_change": float(np.max(vals)),
                      "pass_rate": float(np.mean(passes))}
    by_d: dict[int, list[float]] = {}
    exc_d: dict[int, list[bool]] = {}
    for r in res["rows"]:
        for k, d in r["distance"].items():
            if d == 0:
                continue
            for p in r["per_seed"]:
                by_d.setdefault(d, []).append(p["delta"][k])
                exc_d.setdefault(d, []).append(p["delta"][k] <= p["tau"][k])
    agg["by_graph_distance"] = {
        str(d): {"n": len(v), "median_abs_change": float(np.median(v)),
                 "max_abs_change": float(np.max(v)),
                 "within_tau_rate": float(np.mean(exc_d[d]))}
        for d, v in sorted(by_d.items())}
    agg["trace_level_max_change_non_incident"] = float(
        max(r["trace_level_max_change_non_incident"] for r in res["rows"]))
    agg["tau_median"] = float(np.median([r["tau_mean"] for r in res["rows"]]))
    return agg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="axis_c_locality.json")
    a = p.parse_args()
    w1 = make_random_horn_kb(6, 10, np.random.default_rng(KB_SEED), weight_scale=0.5)
    out = {"protocol": {"seeds": SEEDS, "n_samples": N_SAMPLES, "targets": list(TARGETS),
                        "tolerance": "tau = 3 * sqrt(SE0^2 + SE1^2), delta-method SNIS SE",
                        "proposal": "uniform on [0,1]^n with clamped coordinate fixed"},
           "kbs": []}
    for name, kb in (("W1_reference_horn", w1), ("W3_chain_10", chain_kb())):
        res = run_kb(name, kb)
        res["aggregate"] = aggregate(res)
        out["kbs"].append(res)
        print(name, json.dumps(res["aggregate"], indent=1))
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
