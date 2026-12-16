"""MLP surrogate + gradient inversion (the "neural-adjoint" style baseline).

A NumPy MLP learns encoded design -> [spectrum, metrics]. For each instance, Adam ascends
the task objective through the frozen surrogate from several starts (best training designs
and random designs), with categorical choices relaxed by softmax and continuous ones by
sigmoid, plus a penalty on total loading. Final designs are decoded, repaired and ranked by
the surrogate. For T4 one search runs per trade-off weight alpha. Supports T1-T4, all families.

  python -m baselines.mlp_surrogate.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --out runs/mlp_F1_T1.npz
"""
from __future__ import annotations

import numpy as np

from baselines.common.core import Context, base_parser, make_surrogate, decode_valid, gradient_search, select


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--starts", type=int, default=16)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--search-lr", type=float, default=0.05, help="Adam step size of the gradient search")
    a = ap.parse_args(argv)
    ctx = Context(a)
    sur = make_surrogate(ctx, epochs=a.epochs, seed=a.seed)
    ctx.mark_trained()
    props = []
    for inst in ctx.inst:
        alphas = ctx.alphas(a.M) if inst.task == "T4" else [0.5]
        cands = [ctx.D[ctx.data_best(inst, a.starts)]]
        for al in alphas:
            X0 = np.vstack([ctx.X[ctx.data_best(inst, a.starts // 2, al)],
                            ctx.rng.random((a.starts - a.starts // 2, ctx.enc.dim))])
            X = gradient_search(ctx, sur.value_and_grad, X0, inst, al, steps=a.steps, lr=a.search_lr)
            cands.append(decode_valid(ctx, X, inst.budget))
        cand = np.vstack(cands)
        if inst.budget is not None:
            cand = decode_valid(ctx, ctx.enc.encode(cand), inst.budget)
        props.append(select(ctx, sur.predict, inst, cand, a.M))
    ctx.save(props)


if __name__ == "__main__":
    main()
