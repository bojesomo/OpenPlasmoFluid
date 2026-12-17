"""Gradient-boosted trees + random search.

Forward surrogate: one HistGradientBoostingRegressor per output, predicting the
spectrum's first principal components and every stage-4 metric. Search: score random
designs from the family's sampler plus mutations of the best training designs for each
instance; keep the M best by the surrogate's prediction. Supports T1-T4 on all families.

  python -m baselines.gbt_search.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --out runs/gbt_F1_T1.npz
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from baselines.common.core import Context, base_parser, decode_valid, select


class GBTSurrogate:
    def __init__(self, ctx, n_pc=16, max_iter=300, seed=0, learning_rate=0.08, max_leaf_nodes=31):
        self.mean = ctx.T.mean(0)
        _, _, Vt = np.linalg.svd(ctx.T - self.mean, full_matrices=False)
        self.V = Vt[:n_pc].T
        Y = np.hstack([(ctx.T - self.mean) @ self.V, ctx.Mx])
        self.models = [HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=learning_rate,
                                                     max_leaf_nodes=max_leaf_nodes,
                                                     random_state=seed).fit(ctx.X, Y[:, j])
                       for j in range(Y.shape[1])]
        self.npc = n_pc

    def predict(self, X):
        Y = np.stack([m.predict(X) for m in self.models], 1)
        return self.mean + Y[:, :self.npc] @ self.V.T, Y[:, self.npc:]


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--n-random", type=int, default=5000)
    ap.add_argument("--n-mutations", type=int, default=1000)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--learning-rate", type=float, default=0.08)
    ap.add_argument("--max-leaf-nodes", type=int, default=31)
    a = ap.parse_args(argv)
    ctx = Context(a)
    sur = GBTSurrogate(ctx, max_iter=a.max_iter, seed=a.seed, learning_rate=a.learning_rate,
                       max_leaf_nodes=a.max_leaf_nodes)
    ctx.mark_trained()
    rand = np.array([ctx.spec.sample(ctx.rng) for _ in range(a.n_random)])
    # Per-target work is many small calls alternating NumPy BLAS and scikit-learn OpenMP.
    # With one thread per core in each pool they fight (measured on 20 cores: 2.2 s per
    # target by default, 0.013 s with BLAS 1 + OpenMP 4). Results do not depend on this.
    from threadpoolctl import threadpool_limits
    limits = [threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=4, user_api="openmp")]
    # the random pool is shared by all instances: predict it once (identical results; this
    # was ~95% of the run time with 500 targets)
    Xr = ctx.enc.encode(rand)
    Tr, Mr = sur.predict(Xr)

    def predict(X):
        n = len(Xr)
        if len(X) >= n and np.array_equal(X[:n], Xr):
            if len(X) == n:
                return Tr, Mr
            T2, M2 = sur.predict(X[n:])
            return np.vstack([Tr, T2]), np.vstack([Mr, M2])
        return sur.predict(X)
    props = []
    for inst in ctx.inst:
        best = ctx.enc.encode(ctx.D[ctx.data_best(inst, 20)])
        mut = np.clip(best[ctx.rng.integers(len(best), size=a.n_mutations)]
                      + ctx.rng.normal(0, 0.08, (a.n_mutations, ctx.enc.dim)), 0, 1)
        cand = np.vstack([rand, decode_valid(ctx, mut, inst.budget), ctx.D[ctx.data_best(inst, 20)]])
        if inst.budget is not None:
            cand = decode_valid(ctx, ctx.enc.encode(cand), inst.budget)
        props.append(select(ctx, predict, inst, cand, a.M))
    for lim in limits:
        lim.restore_original_limits()
    ctx.save(props)


if __name__ == "__main__":
    main()
