"""Tandem network (Liu et al., ACS Photonics 2018).

1. Train a forward MLP surrogate (encoded design -> outputs).
2. Train an inverse MLP from a condition to relaxed design logits THROUGH the frozen
   surrogate, so the loss is on the predicted outputs, not on the (non-unique) designs.
   Condition: the spectrum's principal components (T1), or the objective pair
   (T_ePAR, absorbed kW/m2) for T2, T2X, T3 and T4.
3. For each instance, feed jittered conditions, decode and repair the designs, rank them
   with the surrogate and keep M.

  python -m baselines.tandem.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --out runs/tandem_F1_T1.npz
"""
from __future__ import annotations

import numpy as np

from baselines.common.core import (Conditions, Context, anneal, make_surrogate, base_parser, decode_valid,
                                   relaxed, relaxed_backward, select)
from baselines.common.nn import MLP, Adam, flat_grads


def train_tandem(ctx, sur, cond, epochs=150, batch=None, lr=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    C = cond.train
    batch = batch or int(np.clip(len(C) // 200, 64, 1024))
    G = MLP([C.shape[1], 256, 256, ctx.enc.dim], seed=seed + 1)
    opt = Adam(G.params(), lr=lr)
    # targets in the surrogate's standardised output space
    if cond.kind == "spectrum":
        tgt = (ctx.T - sur.mu[:sur.nT]) / sur.sd[:sur.nT]
        cols = np.arange(sur.nT)
    else:
        ie, iw = sur.nT + ctx.keys.index("T_ePAR"), sur.nT + ctx.keys.index("absorbed_particles_W")
        tgt = (np.stack([ctx.e, ctx.w], 1) - sur.mu[[ie, iw]]) / sur.sd[[ie, iw]]
        cols = np.array([ie, iw])
    steps = epochs * max(1, len(C) // batch)
    it = 0
    for _ in range(epochs):
        for s in range(0, len(C), batch):
            j = rng.permutation(len(C))[:batch]
            temp = anneal(it, steps, 1.0, 0.05)
            it += 1
            Z, gc = G.forward(C[j])
            X = relaxed(ctx.enc, Z, temp)
            Y, sc = sur.net.forward(X)
            d = Y[:, cols] - tgt[j]
            dY = np.zeros_like(Y)
            dY[:, cols] = 2 * d / d.size
            _, dX = sur.net.backward(sc, dY, need_params=False)
            grads, _ = G.backward(gc, relaxed_backward(ctx.enc, Z, X, dX, temp))
            opt.step(flat_grads(grads))
    return G


def train_tandem_torch(ctx, sur, cond, epochs=150, batch=None, lr=1e-3, seed=0, hidden=(256, 256)):
    """PyTorch version of train_tandem (same loss and annealing); returns a NumPy-callable G."""
    import torch
    from baselines.common.torch_nn import mlp, relaxed_torch, t
    dev = ctx.device
    torch.manual_seed(seed + 1)
    C = t(cond.train, dev)
    batch = batch or int(np.clip(len(C) // 200, 64, 1024))
    G = mlp([C.shape[1], *hidden, ctx.enc.dim]).to(dev)
    opt = torch.optim.Adam(G.parameters(), lr=lr)
    if cond.kind == "spectrum":
        cols = np.arange(sur.nT)
        tgt = (ctx.T - sur.mu[:sur.nT]) / sur.sd[:sur.nT]
    else:
        cols = np.array([sur.nT + ctx.keys.index("T_ePAR"), sur.nT + ctx.keys.index("absorbed_particles_W")])
        tgt = (np.stack([ctx.e, ctx.w], 1) - sur.mu[cols]) / sur.sd[cols]
    tgt, cols_t = t(tgt, dev), torch.as_tensor(cols, device=dev)
    steps = epochs * max(1, len(C) // batch)
    gen = torch.Generator().manual_seed(seed)
    it = 0
    for _ in range(epochs):
        for _ in range(0, len(C), batch):
            j = torch.randperm(len(C), generator=gen)[:batch].to(dev)
            temp = anneal(it, steps, 1.0, 0.05)
            it += 1
            Y = sur.std_out(relaxed_torch(ctx.enc, G(C[j]), temp))
            loss = ((Y[:, cols_t] - tgt[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    G.eval()

    def apply(c):
        with torch.no_grad():
            return G(t(c, dev)).double().cpu().numpy()
    return apply


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--tandem-epochs", type=int, default=150)
    ap.add_argument("--samples", type=int, default=256, help="jittered conditions per instance")
    ap.add_argument("--inv-width", type=int, default=256, help="hidden width of the inverse network")
    ap.add_argument("--inv-depth", type=int, default=2)
    ap.add_argument("--inv-lr", type=float, default=1e-3)
    a = ap.parse_args(argv)
    ctx = Context(a)
    sur = make_surrogate(ctx, epochs=a.epochs, seed=a.seed)
    cond = Conditions(ctx)
    train = train_tandem_torch if ctx.backend == "torch" else train_tandem
    G = train(ctx, sur, cond, epochs=a.tandem_epochs, seed=a.seed, lr=a.inv_lr,
              hidden=(a.inv_width,) * a.inv_depth) if ctx.backend == "torch" else \
        train(ctx, sur, cond, epochs=a.tandem_epochs, seed=a.seed, lr=a.inv_lr)
    ctx.mark_trained()
    props = []
    for inst in ctx.inst:
        X = relaxed(ctx.enc, G(cond.for_instance(ctx, inst, a.samples)), 0.05)
        cand = decode_valid(ctx, X, inst.budget)
        props.append(select(ctx, sur.predict, inst, cand, a.M))
    ctx.save(props)


if __name__ == "__main__":
    main()
