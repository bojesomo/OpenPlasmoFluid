"""Helpers for baselines that query the exact forward model (BO, physics_fd)."""
from __future__ import annotations

import numpy as np

from baselines.common.core import exact_eval


class Evaluated:
    """Designs evaluated (or known from data) for one instance, with their true outputs."""

    def __init__(self, ctx):
        self.ctx, self.raw, self.T, self.M = ctx, [], [], []
        self._seen = set()
        self.calls = 0          # exact forward calls made through this object

    def _key(self, r):
        return tuple(np.round(self.ctx.spec.normalise(r)[0], 6))

    def add_known(self, raw, T, M):
        for r, t, m in zip(raw, T, M):
            k = self._key(r)
            if k not in self._seen:
                self._seen.add(k)
                self.raw.append(r), self.T.append(t), self.M.append(m)

    def evaluate(self, raw):
        """Exact outputs for raw designs; reuses earlier evaluations of identical designs."""
        out_T, out_M = [], []
        for r in np.atleast_2d(raw):
            k = self._key(r)
            if k in self._seen:
                i = [self._key(x) for x in self.raw].index(k)
                out_T.append(self.T[i]), out_M.append(self.M[i])
                continue
            T, M = exact_eval(self.ctx, r)
            self.calls += 1
            self._seen.add(k)
            self.raw.append(r), self.T.append(T[0]), self.M.append(M[0])
            out_T.append(T[0]), out_M.append(M[0])
        return np.array(out_T), np.array(out_M)

    def arrays(self):
        return np.array(self.raw), np.array(self.T), np.array(self.M)


def final_selection(ctx, inst, ev, M):
    """Best M distinct evaluated designs by TRUE value (T4: best per trade-off weight)."""
    raw, T, Mx = ev.arrays()
    if inst.budget is not None:
        from tasks.pareto import total_fv_array
        ok = total_fv_array(ctx.spec, raw) <= inst.budget * (1 + 1e-9)
        raw, T, Mx = raw[ok], T[ok], Mx[ok]
    N = ctx.spec.normalise(raw)
    if inst.task == "T4":
        pick = []
        for al in ctx.alphas(M):
            order = np.argsort(-inst.value(T, Mx, al))
            pick.append(next((j for j in order if j not in pick), order[0]))
        return raw[pick]
    pick = []
    for j in np.argsort(-inst.value(T, Mx)):
        if all(np.linalg.norm(N[j] - N[k]) > 1e-3 for k in pick):
            pick.append(j)
        if len(pick) == M:
            break
    while len(pick) < M:
        pick.append(pick[-1])
    return raw[pick]


def warm_start(ctx, inst, ev, k, alpha=0.5):
    """Seed with the k best training designs for this instance: their outputs are already
    known from the data, so they cost no forward calls."""
    idx = ctx.data_best(inst, k, alpha)
    ev.add_known(ctx.D[idx], ctx.T[idx], ctx.Mx[idx])
    return idx
