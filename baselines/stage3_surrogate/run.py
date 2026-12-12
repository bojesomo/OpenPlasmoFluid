"""Surrogate-solver track: replace stage 3 (adding-doubling transport) with a learned map.

The 1-D slab has no coupling between wavelengths: at each wavelength, (T_hem, R) depend
only on the optical thickness tau, the single-scattering albedo omega, the asymmetry g and
the slab index. A "neural operator" over spectra therefore reduces to a pointwise network
(log tau, omega, g, n) -> (T_hem, R), applied at every wavelength. This script

  1. collects (tau, omega, g, n) points from the bulk optics of training designs (the
     distribution the solver actually sees) plus uniform random points for coverage,
  2. labels them with adding-doubling (iadpython),
  3. fits a NumPy MLP that predicts T_hem / exp(-tau) and R (the ballistic part is exact),
  4. reports, on test designs: spectrum MAE of T_hem and R against adding-doubling,
     error in T_ePAR and absorbed power, and wall-clock speedup of stage 3.

  python -m baselines.stage3_surrogate.run --family F1 --train "data/F1/train_*.npz" \
      --test "data/F1/test_*.npz" --n-designs 300 --out runs/stage3_F1.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from baselines.common.nn import MLP, fit
from loaders import load_split
from openplasmofluid import design_space
from openplasmofluid.ensemble import Species, bulk_optics
from openplasmofluid.grid import WAVELENGTH_NM
from openplasmofluid.metrics import compute_metrics
from openplasmofluid.transport import SlabSpectra
from openplasmofluid.transport.adding_doubling import transmit


def optics_of(spec, raw, n_nodes):
    d = spec.to_design(raw)
    o = bulk_optics([Species(**s) for s in d.get("species", [])], WAVELENGTH_NM, d.get("base_fluid", "water"), n_nodes)
    L = d["L_mm"]
    kext = o.kappa_a + o.kappa_s
    tau = kext * L * 1e-3
    om = np.divide(o.kappa_s, kext, out=np.zeros_like(kext), where=kext > 0)
    return o, L, tau, om


def features(tau, om, g, n):
    lt = np.log10(np.clip(tau, 1e-6, 1e4))
    return np.column_stack([(lt + 2) / 6, om, g, (np.broadcast_to(n, np.shape(tau)) - 1.33) * 10])


class TransportSurrogate:
    def __init__(self, hidden=(128, 128, 128), seed=0):
        self.net = MLP([4, *hidden, 2], seed=seed)

    def fit(self, tau, om, g, n, T, R, epochs, seed):
        ball = np.exp(-np.clip(tau, 0, 50))
        Y = np.column_stack([T - ball, R])          # diffuse transmittance + reflectance
        fit(self.net, features(tau, om, g, n), Y, epochs=epochs, seed=seed, patience=20)
        return self

    def __call__(self, tau, om, g, n):
        Y = self.net(features(tau, om, g, n))
        T = np.clip(np.exp(-np.clip(tau, 0, 50)) + Y[:, 0], 0, 1)
        R = np.clip(Y[:, 1], 0, 1)
        return T, np.minimum(R, 1 - T)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--n-designs", type=int, default=300, help="training designs whose optics are sampled")
    ap.add_argument("--n-uniform", type=int, default=20000, help="extra uniform (tau, omega, g) points")
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--n-nodes", type=int, default=None, help="default: from the data files' meta")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    spec = design_space.get(a.family)
    tr, te = load_split(a.train), load_split(a.test)
    n_nodes = a.n_nodes or int(tr["meta"].get("n_nodes", 9))

    # 1-2. collect and label points
    pts = []
    for i in rng.choice(len(tr["design_raw"]), min(a.n_designs, len(tr["design_raw"])), replace=False):
        o, L, tau, om = optics_of(spec, tr["design_raw"][i], n_nodes)
        pts.append(np.column_stack([tau, om, o.g, np.full_like(tau, np.mean(o.n_fluid)), np.full_like(tau, L)]))
    P = np.vstack(pts)
    U = np.column_stack([10 ** rng.uniform(-2, 4, a.n_uniform), rng.random(a.n_uniform), rng.uniform(-0.2, 0.95, a.n_uniform),
                         rng.uniform(1.30, 1.34, a.n_uniform), rng.choice(P[:, 4], a.n_uniform)])
    P = np.vstack([P, U])
    t0 = time.perf_counter()
    T, R = [], []
    for c in np.array_split(np.arange(len(P)), max(1, len(P) // 4000)):
        # iadpython takes one slab index and thickness per call: group by (n, L) within the chunk
        key = np.round(P[c, 3], 3) * 1e4 + np.round(P[c, 4], 3)
        for kv in np.unique(key):
            j = c[key == kv]
            t, r = transmit(P[j, 0], P[j, 1], P[j, 2], n_slab=float(np.round(P[j[0], 3], 3)), L_mm=float(P[j[0], 4]))
            T.append((j, t)), R.append((j, r))
    Tl, Rl = np.zeros(len(P)), np.zeros(len(P))
    for (j, t), (_, r) in zip(T, R):
        Tl[j], Rl[j] = t, r
    label_s = time.perf_counter() - t0

    # 3. fit
    sur = TransportSurrogate(seed=a.seed).fit(P[:, 0], P[:, 1], P[:, 2], P[:, 3], Tl, Rl, a.epochs, a.seed)

    # 4. evaluate on test designs
    errT, errR, dE, dW, t_ad, t_nn = [], [], [], [], 0.0, 0.0
    for i in rng.choice(len(te["design_raw"]), min(a.n_test, len(te["design_raw"])), replace=False):
        o, L, tau, om = optics_of(spec, te["design_raw"][i], n_nodes)
        n = float(np.mean(o.n_fluid))
        s = time.perf_counter(); Ta, Ra = transmit(tau, om, o.g, n_slab=n, L_mm=L); t_ad += time.perf_counter() - s
        s = time.perf_counter(); Tn, Rn = sur(tau, om, o.g, n); t_nn += time.perf_counter() - s
        errT.append(np.mean(np.abs(Tn - Ta))), errR.append(np.mean(np.abs(Rn - Ra)))
        share = np.divide(o.kappa_a_particles, o.kappa_a, out=np.zeros_like(tau), where=o.kappa_a > 0)
        ms = []
        for Tx, Rx in ((Ta, Ra), (Tn, Rn)):
            A = np.clip(1 - Tx - Rx, 0, 1)
            ms.append(compute_metrics(SlabSpectra(WAVELENGTH_NM, Tx, np.exp(-tau), Rx, A, A * share, "x")))
        dE.append(abs(ms[1]["T_ePAR"] - ms[0]["T_ePAR"]))
        dW.append(abs(ms[1]["absorbed_particles_W"] - ms[0]["absorbed_particles_W"]))
    res = {"family": a.family, "train_points": int(len(P)), "labelling_s": round(label_s, 1),
           "test_designs": len(errT), "MAE_T_hem": float(np.mean(errT)), "MAE_R": float(np.mean(errR)),
           "MAE_T_ePAR": float(np.mean(dE)), "MAE_absorbed_W": float(np.mean(dW)),
           "max_abs_err_T_ePAR": float(np.max(dE)),
           "stage3_seconds_per_design": {"adding_doubling": t_ad / len(errT), "surrogate": t_nn / len(errT)},
           "speedup": t_ad / max(t_nn, 1e-12)}
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
