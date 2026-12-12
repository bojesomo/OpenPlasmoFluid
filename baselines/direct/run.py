"""Direct regression (v0.7): an MLP maps the condition straight to the encoded design.

No forward surrogate, no search and no simulator: the network is trained by mean-squared error on the encoded
training designs (one-hot categorical blocks and normalised continuous parameters), so it learns the average of
all designs that share a condition. This is the naive inverse that the tandem, generative and physics-based
methods are designed to improve on. Conditions: the spectrum's principal components (T1-type tasks) or the
objective pair (T2X, T2R, T3, T4). The M proposals are the prediction for the instance's condition and for
M-1 jittered copies of it.

  python -m baselines.direct.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --out runs/direct_F1_T1.npz
"""
from __future__ import annotations

import time

import numpy as np
import torch

from baselines.common.core import Conditions, Context, base_parser


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--jitter", type=float, default=0.05, help="std of the condition jitter (standardised units)")
    a = ap.parse_args(argv)
    ctx = Context(a)
    torch.manual_seed(a.seed)
    t0 = time.time()
    cond = Conditions(ctx)
    C = torch.tensor(cond.train, dtype=torch.float32)
    Y = torch.tensor(ctx.X, dtype=torch.float32)
    layers, w_in = [], C.shape[1]
    for _ in range(a.depth):
        layers += [torch.nn.Linear(w_in, a.width), torch.nn.SiLU()]
        w_in = a.width
    net = torch.nn.Sequential(*layers, torch.nn.Linear(w_in, Y.shape[1]), torch.nn.Sigmoid())
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    n, bs = len(C), int(np.clip(len(C) // 200, 64, 1024))
    for _ in range(a.epochs):
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            j = perm[s:s + bs]
            loss = ((net(C[j]) - Y[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    train_seconds = time.time() - t0
    props = []
    rng = np.random.default_rng(a.seed)
    for inst in ctx.inst:
        c = cond.for_instance(ctx, inst, 1)[0]
        cc = np.vstack([c, c + a.jitter * rng.standard_normal((a.M * 4 - 1, len(c)))])
        with torch.no_grad():
            X = net(torch.tensor(cc, dtype=torch.float32)).numpy()
        raw, ok = ctx.enc.decode(X, budget=inst.budget)
        raw = raw[ok] if ok.any() else raw[:1]
        keep = [raw[0]]
        for r in raw[1:]:
            if len(keep) == a.M:
                break
            if all(np.linalg.norm(ctx.spec.normalise(r)[0] - ctx.spec.normalise(k)[0]) > 1e-3 for k in keep):
                keep.append(r)
        while len(keep) < a.M:
            keep.append(keep[-1])
        props.append(np.array(keep))
    ctx.save(props, {"train_seconds": train_seconds})


if __name__ == "__main__":
    main()
