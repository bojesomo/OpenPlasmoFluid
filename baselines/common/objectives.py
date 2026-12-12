"""Task instances as objectives on predicted outputs (higher is better), with gradients.

Each instance maps a batch of predicted spectra T (n, 221) and metrics M (n, n_metrics,
raw units, columns in metric_keys order) to a value v (n,), and on request dv/dT and dv/dM,
so surrogate-gradient baselines can search through them. The same functions score stored
or re-simulated outputs, so warm starts and final ranking use one definition.

T1: v = -MAE(T, target)
T2, T2X: v = signed margin to (T_ePAR >= c0, absorbed_particles_W >= c1) as in tasks.pareto
T3: v = profile score - PENALTY * normalised constraint violations
T4: v = alpha * T_ePAR + (1 - alpha) * absorbed_particles_W / 1000, for a weight alpha;
    the loading budget is enforced by the decoder (repair) and by a penalty in search.
"""
from __future__ import annotations

import json

import numpy as np

from openplasmofluid import crops
from tasks.pareto import ABS_FLOOR_W

PENALTY = 10.0
from openplasmofluid.crops import _MIN  # noqa: E402  (single definition, includes T_UVA_min in v0.7)
_MAX = {"R_FR_max": "R_FR", "T_UVA_max": "T_UVA"}


class Instance:
    def __init__(self, task, i, payload, keys, budget=None):
        self.task, self.i, self.p, self.keys, self.budget = task, i, payload, keys, budget
        self.ie = keys.index("T_ePAR")
        self.iw = keys.index("absorbed_particles_W")

    # condition vector for conditional generative / inverse models
    def condition(self, kind):
        if kind == "spectrum":
            return np.asarray(self.p, float)
        raise ValueError(kind)

    def value(self, T, M, alpha=0.5, grad=False):
        n = len(M)
        dT = np.zeros_like(T) if grad else None
        dM = np.zeros_like(M) if grad else None
        if self.task == "T1":
            d = T - self.p
            v = -np.mean(np.abs(d), axis=1)
            if grad:
                dT[:] = -np.sign(d) / T.shape[1]
        elif self.task in ("T2", "T2X", "T2R"):
            c0, c1 = self.p
            s = max(c1, ABS_FLOOR_W)
            a, b = M[:, self.ie] - c0, (M[:, self.iw] - c1) / s
            v = np.minimum(a, b)
            if grad:
                dM[:, self.ie] = (a <= b)
                dM[:, self.iw] = (a > b) / s
        elif self.task == "T3":
            prof = self.p
            cols = {k: M[:, j] for j, k in enumerate(self.keys)}
            v = crops.score_array(cols, prof).astype(float)
            if grad:
                for k, wt in (prof.get("score_weights") or {}).items():
                    dM[:, self.keys.index(k)] += wt * crops._SCALE.get(k, 1.0)
            cons = prof.get("constraints") or {}
            for key, m in list(_MIN.items()) + list(_MAX.items()):
                c = cons.get(key)
                if c is None:
                    continue
                j = self.keys.index(m)
                scale = max(abs(c), 1e-3)
                viol = (c - M[:, j]) / scale if key in _MIN else (M[:, j] - c) / scale
                v = v - PENALTY * np.maximum(viol, 0)
                if grad:
                    dM[:, j] += PENALTY * (viol > 0) * (1 if key in _MIN else -1) / scale
        elif self.task == "T4":
            v = alpha * M[:, self.ie] + (1 - alpha) * M[:, self.iw] / 1000.0
            if grad:
                dM[:, self.ie] = alpha
                dM[:, self.iw] = (1 - alpha) / 1000.0
        else:
            raise NotImplementedError(self.task)
        return (v, dT, dM) if grad else v

    def objective_pair_target(self, data_e, data_w, rng, n):
        """Conditions (T_ePAR, absorbed kW) to ask an objective-conditioned generator for."""
        if self.task in ("T2", "T2X", "T2R"):
            c0, c1 = self.p
            base = np.array([c0 + 0.01, c1 * 1.05 / 1000.0])
            return base + rng.normal(0, [0.01, 0.01 * max(base[1], 0.01)], (n, 2))
        # T3, T4: the data's best trade-offs, pushed slightly outward
        from tasks.pareto import front_mask
        m = front_mask(data_e, data_w)
        pts = np.stack([data_e[m], data_w[m] / 1000.0], 1)
        pick = pts[rng.integers(len(pts), size=n)]
        return pick * rng.uniform(1.0, 1.05, (n, 2))


def load_task(path):
    t = np.load(path)
    meta = json.loads(str(t["meta"]))
    arr = {k: t[k] for k in t.files if k != "meta"}
    return meta, arr


def instances(meta, arr, metric_keys):
    task = meta["task"]
    if task == "T1":
        return [Instance(task, i, y, metric_keys) for i, y in enumerate(arr["target_T_hem"])]
    if task in ("T2", "T2X", "T2R"):
        return [Instance(task, i, c, metric_keys) for i, c in enumerate(arr["constraints"])]
    if task == "T3":
        return [Instance(task, i, p, metric_keys) for i, p in enumerate(meta["profiles"])]
    if task == "T4":
        return [Instance(task, i, None, metric_keys, budget=float(b)) for i, b in enumerate(arr["budgets"])]
    raise NotImplementedError(task)
