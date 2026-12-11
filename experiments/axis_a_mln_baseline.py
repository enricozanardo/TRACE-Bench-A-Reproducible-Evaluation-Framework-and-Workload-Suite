"""TRACE-Bench Axis A: Łukasiewicz continuous IS vs classical Boolean MLN.

Shared Horn KB construction matches paper6 numerical_validation.py
(make_random_horn_kb with n=6, m=10, weight_scale=1.0, seed 20260426 for
the reference structure). Continuous log Z uses uniform importance sampling
on [0,1]^n (multi-seed). Classical MLN uses Boolean implication satisfaction
on {0,1}^n with exact partition (2^n enumeration) plus bit-flip Gibbs ESS.

Usage
-----
    python3 axis_a_mln_baseline.py [--output reference_results.json]

Dependencies: numpy >= 1.24, scipy >= 1.10. Runtime: a few seconds.
Integrity: every number written to JSON is computed in this script.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

KB_SEED = 20260426
IS_SEEDS = [20260426, 42, 43, 44]
N_ATOMS = 6
N_CLAUSES = 10
N_IS_SAMPLES = 200_000
GIBBS_STEPS = 20_000
GIBBS_BURNIN = 5_000


@dataclass
class HornKB:
    n_atoms: int
    clauses: list[tuple[int, tuple[int, ...], float]] = field(default_factory=list)

    @property
    def W(self) -> float:
        return float(sum(abs(w) for _, _, w in self.clauses))

    @staticmethod
    def _luk_and(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return np.ones(())
        return np.maximum(0.0, values.sum(axis=0) - (values.shape[0] - 1))

    def sigma_continuous(self, I: np.ndarray) -> np.ndarray:
        m = len(self.clauses)
        out = np.zeros(I.shape[:-1] + (m,))
        for k, (h, body, _) in enumerate(self.clauses):
            head = I[..., h]
            if body:
                body_vals = np.stack([I[..., j] for j in body], axis=0)
                body_truth = self._luk_and(body_vals)
            else:
                body_truth = np.ones_like(head)
            out[..., k] = np.minimum(1.0, 1.0 - body_truth + head)
        return out

    def energy_continuous(self, I: np.ndarray) -> np.ndarray:
        s = self.sigma_continuous(I)
        w = np.array([w for _, _, w in self.clauses])
        return s @ w

    def sigma_boolean(self, x: np.ndarray) -> np.ndarray:
        """Boolean Horn implication: body => head  iff  (not all body) or head."""
        m = len(self.clauses)
        out = np.zeros(m)
        for k, (h, body, _) in enumerate(self.clauses):
            if body:
                body_ok = bool(np.all(x[list(body)] >= 0.5))
            else:
                body_ok = True
            head_ok = bool(x[h] >= 0.5)
            out[k] = 1.0 if (not body_ok) or head_ok else 0.0
        return out

    def energy_boolean(self, x: np.ndarray) -> float:
        w = np.array([w for _, _, w in self.clauses])
        return float(self.sigma_boolean(x) @ w)


def make_random_horn_kb(n_atoms: int, n_clauses: int, rng: np.random.Generator,
                        max_body: int = 3, weight_scale: float = 1.0) -> HornKB:
    clauses = []
    for _ in range(n_clauses):
        body_cap = min(max_body, max(0, n_atoms - 1))
        body_len = int(rng.integers(0, body_cap + 1))
        body = tuple(rng.choice(n_atoms, size=body_len, replace=False).tolist())
        candidates = [j for j in range(n_atoms) if j not in body]
        head = int(rng.choice(candidates)) if candidates else 0
        w = float(weight_scale * rng.uniform(0.5, 1.5))
        clauses.append((head, body, w))
    return HornKB(n_atoms=n_atoms, clauses=clauses)


def estimate_log_Z_continuous(kb: HornKB, n_samples: int, rng: np.random.Generator):
    I = rng.uniform(0, 1, size=(n_samples, kb.n_atoms))
    e = kb.energy_continuous(I)
    log_Z = float(logsumexp(e) - np.log(n_samples))
    w = np.exp(e - e.max())
    ess = float((w.sum() ** 2) / (w ** 2).sum())
    se = float(1.0 / np.sqrt(ess))
    return log_Z, se, ess


def exact_log_Z_boolean(kb: HornKB) -> float:
    n = kb.n_atoms
    energies = []
    for mask in range(1 << n):
        x = np.array([(mask >> j) & 1 for j in range(n)], dtype=float)
        energies.append(kb.energy_boolean(x))
    return float(logsumexp(np.asarray(energies, dtype=float)))


def gibbs_bitflip(kb: HornKB, n_steps: int, burnin: int, rng: np.random.Generator):
    """Bit-flip Metropolis targeting exp(E) on {0,1}^n; returns ESS of energies."""
    n = kb.n_atoms
    x = rng.integers(0, 2, size=n).astype(float)
    e = kb.energy_boolean(x)
    samples = []
    for t in range(n_steps):
        j = int(rng.integers(0, n))
        x_prop = x.copy()
        x_prop[j] = 1.0 - x[j]
        e_prop = kb.energy_boolean(x_prop)
        if rng.random() < min(1.0, np.exp(e_prop - e)):
            x, e = x_prop, e_prop
        if t >= burnin:
            samples.append(e)
    samples = np.asarray(samples, dtype=float)
    # ESS_AR1: lag-1 autoregressive approximation, N (1 - rho_1) / (1 + rho_1),
    # of the energy trace (the definition behind the round-1 figure).
    mean = samples.mean()
    centered = samples - mean
    var = float(np.mean(centered ** 2))
    if var < 1e-18:
        ess = float(len(samples))
    else:
        # lag-1 autocorrelation ESS approximation
        ac1 = float(np.mean(centered[1:] * centered[:-1]) / var)
        ac1 = max(min(ac1, 0.99), -0.99)
        ess = float(len(samples) * (1 - ac1) / (1 + ac1))
    return {
        "mean_energy": float(mean),
        "ess_energy": ess,
        "ess_energy_geyer": geyer_ess(samples),
        "n_post_burnin": int(len(samples)),
    }


def geyer_ess(x: np.ndarray) -> float:
    """Initial positive sequence ESS (Geyer 1992): N / (1 + 2 sum_k rho_k),
    summing consecutive autocorrelation pairs Gamma_m = rho_{2m} + rho_{2m+1}
    while Gamma_m > 0."""
    n = len(x)
    c = x - x.mean()
    var = float(np.dot(c, c) / n)
    if var < 1e-18:
        return float(n)
    f = np.fft.rfft(c, 2 * n)
    acov = np.fft.irfft(f * np.conj(f))[:n] / n
    rho = acov / var
    tau = -1.0
    m = 0
    while 2 * m + 1 < n:
        g = rho[2 * m] + rho[2 * m + 1]
        if g <= 0:
            break
        tau += 2.0 * g
        m += 1
    return float(n / max(tau, 1e-12))


def run(output_path: str) -> dict:
    struct_rng = np.random.default_rng(KB_SEED)
    # weight_scale=0.5 matches paper6 W1 reference construction (W ≈ 4.72)
    kb = make_random_horn_kb(N_ATOMS, N_CLAUSES, struct_rng, weight_scale=0.5)
    W = kb.W

    continuous = []
    for seed in IS_SEEDS:
        rng = np.random.default_rng(seed)
        log_Z, se, ess = estimate_log_Z_continuous(kb, N_IS_SAMPLES, rng)
        continuous.append({
            "seed": seed,
            "log_Z": log_Z,
            "se": se,
            "ess": ess,
            "bound_hit": (-W) <= log_Z <= W,
        })

    log_Z_bool = exact_log_Z_boolean(kb)
    gibbs = []
    for seed in IS_SEEDS:
        rng = np.random.default_rng(seed)
        gibbs.append({"seed": seed, **gibbs_bitflip(kb, GIBBS_STEPS, GIBBS_BURNIN, rng)})

    cont_logs = np.array([r["log_Z"] for r in continuous])
    result = {
        "kb": {
            "n_atoms": N_ATOMS,
            "n_clauses": N_CLAUSES,
            "structure_seed": KB_SEED,
            "W": W,
            "log_Z_bound": [-W, W],
            "clauses": [
                {"head": h, "body": list(body), "weight": w}
                for h, body, w in kb.clauses
            ],
        },
        "continuous_lukasiewicz_is": {
            "n_samples": N_IS_SAMPLES,
            "seeds": IS_SEEDS,
            "per_seed": continuous,
            "log_Z_mean": float(cont_logs.mean()),
            "log_Z_std": float(cont_logs.std(ddof=1)),
        },
        "classical_boolean_mln": {
            "log_Z_exact": log_Z_bool,
            "gibbs_steps": GIBBS_STEPS,
            "burnin": GIBBS_BURNIN,
            "per_seed": gibbs,
            "ess_energy_mean": float(np.mean([g["ess_energy"] for g in gibbs])),
            "ess_energy_std": float(np.std([g["ess_energy"] for g in gibbs], ddof=1)),
            "ess_definition": "ESS_AR1 = N(1-rho_1)/(1+rho_1) on the post-burn-in energy trace",
            "ess_energy_geyer_mean": float(np.mean([g["ess_energy_geyer"] for g in gibbs])),
            "ess_energy_geyer_std": float(np.std([g["ess_energy_geyer"] for g in gibbs], ddof=1)),
            "ess_geyer_definition": "Geyer initial positive sequence on the same trace",
            "sampler": "single-site bit-flip Metropolis targeting exp(E) on {0,1}^n",
        },
        "note": (
            "Continuous log Z is an IS estimate on [0,1]^n (consistent with "
            "O(1/N) Jensen bias on log). Boolean log Z is exact via 2^n "
            "enumeration. Domains differ (cube vs hypercube vertices); the "
            "comparison exercises TRACE-Bench Axis A slots, not identity of Z."
        ),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reference_results.json")
    args = parser.parse_args()
    out = run(args.output)
    print(json.dumps({
        "W": out["kb"]["W"],
        "continuous_log_Z_mean": out["continuous_lukasiewicz_is"]["log_Z_mean"],
        "continuous_log_Z_std": out["continuous_lukasiewicz_is"]["log_Z_std"],
        "boolean_log_Z_exact": out["classical_boolean_mln"]["log_Z_exact"],
        "gibbs_ess_mean": out["classical_boolean_mln"]["ess_energy_mean"],
    }, indent=2))


if __name__ == "__main__":
    main()
