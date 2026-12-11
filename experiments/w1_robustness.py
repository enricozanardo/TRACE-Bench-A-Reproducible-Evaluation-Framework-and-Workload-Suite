"""TRACE-Bench W1 robustness study (Axis A pass condition, repetition, scaling).

Extends the single-reference W1 diagnostics with:

1. reference log Z for the W1 Horn KB (n=6, m=10, structure seed 20260426,
   weight_scale 0.5) from 4 x 2e6 uniform samples;
2. an Axis A pass condition  |log Z_hat - log Z_ref| <= 3 * SE  (SE from the
   delta method, SE = 1/sqrt(ESS)), checked for the uniform-proposal estimator
   and for a defective estimator that ought to miss: samples drawn from a
   score-guided clipped Gaussian proposal (centre 0.9, std 0.15) but weighted
   by exp(E) only, i.e. without dividing by the proposal density;
3. repetition of the mixing and Laplace diagnostics over 10 sampling seeds on
   the reference KB, and over 10 further random KBs of the same size;
4. ESS/N and the across-seed standard deviation of log Z_hat versus atom count
   n in {2,4,8,16,32,64} (m = ceil(0.5 n log n), weight_scale 1.0, 15 KBs per n,
   5 sampling seeds per KB, N = 2e5);
5. saturation: Gibbs-weighted fraction of atom coordinates within eps=0.05 of
   {0,1} (uniform baseline 2*eps = 0.10) and Gibbs-weighted fraction of clauses
   in the flat region sigma_c = 1 where the clause gradient vanishes, plus the
   same fractions on the final states of the reflected Langevin chains.

Usage:  python w1_robustness.py --output w1_robustness.json
Integrity: every number written is computed in this script.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.special import logsumexp

from axis_a_mln_baseline import HornKB, make_random_horn_kb, KB_SEED

N_IS = 200_000
N_REF = 2_000_000
REF_SEEDS = [20260426, 42, 43, 44]
SAMPLING_SEEDS = list(range(1, 11))
EXTRA_KB_SEEDS = list(range(101, 111))
BETAS = (1.0, 4.0, 16.0)
EPS_SAT = 0.05
N_GRID = [2, 4, 8, 16, 32, 64]


def log_z_uniform(kb: HornKB, n: int, rng) -> dict:
    I = rng.uniform(0.0, 1.0, size=(n, kb.n_atoms))
    e = kb.energy_continuous(I)
    w = np.exp(e - e.max())
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    return {"log_Z": float(logsumexp(e) - np.log(n)), "se": float(1.0 / np.sqrt(ess)),
            "ess": ess, "I": I, "w": w}


def log_z_defective(kb: HornKB, n: int, rng, centre=0.9, std=0.15) -> dict:
    I = np.clip(centre + std * rng.standard_normal(size=(n, kb.n_atoms)), 0.0, 1.0)
    e = kb.energy_continuous(I)
    w = np.exp(e - e.max())
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    return {"log_Z": float(logsumexp(e) - np.log(n)), "se": float(1.0 / np.sqrt(ess)),
            "ess": ess}


def grad_energy(kb: HornKB, I: np.ndarray, h: float = 1e-5) -> np.ndarray:
    g = np.zeros_like(I)
    for j in range(kb.n_atoms):
        e = np.zeros(kb.n_atoms)
        e[j] = h
        g[..., j] = (kb.energy_continuous(I + e) - kb.energy_continuous(I - e)) / (2 * h)
    return g


def langevin(kb: HornKB, rng, n_chains=120, n_steps=4000, step=5e-3):
    I = rng.uniform(0.0, 1.0, size=(n_chains, kb.n_atoms))
    means = np.empty((n_steps + 1, kb.n_atoms))
    means[0] = I.mean(axis=0)
    s2h = np.sqrt(2.0 * step)
    for t in range(n_steps):
        I = I + step * grad_energy(kb, I) + s2h * rng.standard_normal(I.shape)
        I = np.where(I < 0, -I, I)
        I = np.where(I > 1, 2.0 - I, I)
        I = np.clip(I, 0.0, 1.0)
        means[t + 1] = I.mean(axis=0)
    long_run = means[-(n_steps + 1) // 4:].mean(axis=0)
    dev = np.linalg.norm(means - long_run, axis=1)
    hit = np.where(dev < 0.05)[0]
    t_mix = int(hit[0]) if hit.size else n_steps
    return t_mix, I


def laplace(kb: HornKB, beta: float, rng) -> dict:
    wn = kb.W
    scaled = HornKB(kb.n_atoms, [(h, b, beta * w / wn) for h, b, w in kb.clauses])
    normed = HornKB(kb.n_atoms, [(h, b, w / wn) for h, b, w in kb.clauses])
    verts = np.array(np.unravel_index(np.arange(2 ** kb.n_atoms),
                                      (2,) * kb.n_atoms)).T.astype(float)
    e_max = float(normed.energy_continuous(verts).max())
    r = log_z_uniform(scaled, N_IS, rng)
    return {"beta": beta, "log_Z": r["log_Z"], "leading_order": beta * e_max}


def saturation(kb: HornKB, I: np.ndarray, w: np.ndarray | None) -> dict:
    near = ((I < EPS_SAT) | (I > 1 - EPS_SAT)).mean(axis=1)
    flat = (kb.sigma_continuous(I) >= 1.0 - 1e-12).mean(axis=1)
    if w is None:
        w = np.ones(I.shape[0])
    p = w / w.sum()
    return {"atoms_near_boundary": float(p @ near), "clauses_flat": float(p @ flat)}


def summarise(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max()), "n": int(a.size)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="w1_robustness.json")
    a = p.parse_args()

    kb = make_random_horn_kb(6, 10, np.random.default_rng(KB_SEED), weight_scale=0.5)
    W = kb.W

    # 1. reference
    ref = [log_z_uniform(kb, N_REF, np.random.default_rng(s)) for s in REF_SEEDS]
    ref_vals = np.array([r["log_Z"] for r in ref])
    log_z_ref = float(ref_vals.mean())
    se_ref = float(ref_vals.std(ddof=1) / np.sqrt(len(ref_vals)))

    # 2. pass condition: good vs defective estimator
    good, bad = [], []
    for s in SAMPLING_SEEDS:
        g = log_z_uniform(kb, N_IS, np.random.default_rng(s))
        d = log_z_defective(kb, N_IS, np.random.default_rng(s))
        for r, lst in ((g, good), (d, bad)):
            tol = 3.0 * np.sqrt(r["se"] ** 2 + se_ref ** 2)
            lst.append({"seed": s, "log_Z": r["log_Z"], "se": r["se"], "ess": r["ess"],
                        "abs_error": abs(r["log_Z"] - log_z_ref), "tolerance": float(tol),
                        "pass_accuracy": bool(abs(r["log_Z"] - log_z_ref) <= tol),
                        "inside_bound": bool(-W <= r["log_Z"] <= W)})

    def est_summary(lst):
        return {"log_Z": summarise([r["log_Z"] for r in lst]),
                "abs_error": summarise([r["abs_error"] for r in lst]),
                "ess": summarise([r["ess"] for r in lst]),
                "pass_rate_accuracy": float(np.mean([r["pass_accuracy"] for r in lst])),
                "pass_rate_bound": float(np.mean([r["inside_bound"] for r in lst])),
                "per_seed": lst}

    # 3. repetition of mixing and Laplace
    mix_ref, lap_ref, sat_lang = [], {b: [] for b in BETAS}, []
    for s in SAMPLING_SEEDS:
        rng = np.random.default_rng(1000 + s)
        t_mix, final = langevin(kb, rng)
        mix_ref.append(t_mix)
        sat_lang.append(saturation(kb, final, None))
        for b in BETAS:
            lap_ref[b].append(laplace(kb, b, np.random.default_rng(2000 + s))["log_Z"])

    extra = []
    for ks in EXTRA_KB_SEEDS:
        kbx = make_random_horn_kb(6, 10, np.random.default_rng(ks), weight_scale=0.5)
        t_mix, _ = langevin(kbx, np.random.default_rng(3000 + ks))
        lz = log_z_uniform(kbx, N_IS, np.random.default_rng(ks))
        t_thm = float(np.exp(2 * kbx.W) * np.log(1 / 0.05) / np.pi ** 2)
        extra.append({"kb_seed": ks, "W": kbx.W, "log_Z": lz["log_Z"], "ess": lz["ess"],
                      "inside_bound": bool(-kbx.W <= lz["log_Z"] <= kbx.W),
                      "mixing_steps": t_mix, "theoretical_bound": t_thm,
                      "laplace": [laplace(kbx, b, np.random.default_rng(4000 + ks))
                                  for b in BETAS]})

    # 4. scaling of ESS and estimator variance with n
    scaling = []
    struct = np.random.default_rng(20261211)
    for n in N_GRID:
        m = max(1, int(np.ceil(0.5 * n * np.log(max(n, 2)))))
        ess_frac, lz_std, Ws, sat_atoms, sat_flat = [], [], [], [], []
        for _ in range(15):
            kbn = make_random_horn_kb(n, m, struct, weight_scale=1.0)
            Ws.append(kbn.W)
            lzs = []
            for s in range(5):
                r = log_z_uniform(kbn, N_IS, np.random.default_rng([n, s, len(Ws)]))
                lzs.append(r["log_Z"])
                ess_frac.append(r["ess"] / N_IS)
                if s == 0:
                    sat = saturation(kbn, r["I"], r["w"])
                    sat_atoms.append(sat["atoms_near_boundary"])
                    sat_flat.append(sat["clauses_flat"])
            lz_std.append(float(np.std(lzs, ddof=1)))
        scaling.append({"n": n, "m": m, "W": summarise(Ws), "ess_over_N": summarise(ess_frac),
                        "log_Z_std_across_seeds": summarise(lz_std),
                        "saturation_atoms_near_boundary": summarise(sat_atoms),
                        "saturation_clauses_flat": summarise(sat_flat)})
        print("n", n, scaling[-1]["ess_over_N"]["mean"], scaling[-1]["log_Z_std_across_seeds"]["mean"])

    g0 = log_z_uniform(kb, N_IS, np.random.default_rng(SAMPLING_SEEDS[0]))
    out = {
        "kb": {"n_atoms": 6, "n_clauses": 10, "structure_seed": KB_SEED, "W": W},
        "reference": {"n_samples": N_REF, "seeds": REF_SEEDS, "log_Z": log_z_ref,
                      "se": se_ref, "per_seed": ref_vals.tolist()},
        "axis_a_pass_condition": "|log Z_hat - log Z_ref| <= 3*sqrt(SE^2 + SE_ref^2)",
        "estimator_uniform": est_summary(good),
        "estimator_defective": {"proposal": "clipped Gaussian centre 0.9 std 0.15, weights exp(E) only",
                                **est_summary(bad)},
        "mixing_reference_kb": {"steps": summarise(mix_ref), "per_seed": mix_ref,
                                "step_size": 5e-3,
                                "theoretical_bound": float(np.exp(2 * W) * np.log(20) / np.pi ** 2)},
        "laplace_reference_kb": {str(b): summarise(v) for b, v in lap_ref.items()},
        "extra_kbs": {"per_kb": extra,
                      "mixing_steps": summarise([e["mixing_steps"] for e in extra]),
                      "bound_hit_rate": float(np.mean([e["inside_bound"] for e in extra])),
                      "W": summarise([e["W"] for e in extra])},
        "saturation_reference_kb": {
            "eps": EPS_SAT, "uniform_baseline_atoms": 2 * EPS_SAT,
            "gibbs": saturation(kb, g0["I"], g0["w"]),
            "langevin_final_states": {
                "atoms_near_boundary": summarise([s["atoms_near_boundary"] for s in sat_lang]),
                "clauses_flat": summarise([s["clauses_flat"] for s in sat_lang])}},
        "scaling": scaling,
    }
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    brief = {k: out[k] for k in ("reference", "mixing_reference_kb", "laplace_reference_kb",
                                 "saturation_reference_kb")}
    brief["uniform"] = {k: v for k, v in out["estimator_uniform"].items() if k != "per_seed"}
    brief["defective"] = {k: v for k, v in out["estimator_defective"].items() if k != "per_seed"}
    brief["extra"] = {k: v for k, v in out["extra_kbs"].items() if k != "per_kb"}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
