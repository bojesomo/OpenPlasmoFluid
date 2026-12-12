"""Conditional variational autoencoder (Sohn et al. 2015): encoder q(z | design, condition),
decoder p(design | z, condition), trained with reconstruction + KL. At inference, z ~ N(0, I)
gives diverse designs for one condition. Sample, decode, rank with a surrogate.

  python -m baselines.cvae.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --out runs/cvae_F1_T1.npz
"""
from __future__ import annotations

import numpy as np

from baselines.common.generative import run
from baselines.common.nn import MLP, Adam, flat_grads


class CVAE:
    def __init__(self, ctx, cond, a, zdim=8, beta=0.05):
        C, X = cond.train, ctx.X
        self.zdim, self.d = zdim, ctx.enc.dim
        self.E = MLP([self.d + C.shape[1], 256, 256, 2 * zdim], seed=a.seed + 3)
        self.D = MLP([zdim + C.shape[1], 256, 256, self.d], seed=a.seed + 4)
        opt = Adam(self.E.params() + self.D.params(), lr=1e-3)
        rng = np.random.default_rng(a.seed)
        batch = int(np.clip(len(C) // 200, 64, 1024))
        for ep in range(a.gen_epochs):
            b = beta * min(1.0, (ep + 1) / 20)                         # KL warm-up
            perm = rng.permutation(len(C))
            for s in range(0, len(C), batch):
                j = perm[s:s + batch]
                n = len(j)
                h, ec = self.E.forward(np.hstack([X[j], C[j]]))
                mu, lv = h[:, :zdim], np.clip(h[:, zdim:], -8, 8)
                eps = rng.normal(size=mu.shape)
                z = mu + np.exp(0.5 * lv) * eps
                xh, dc = self.D.forward(np.hstack([z, C[j]]))
                dxh = 2 * (xh - X[j]) / n                              # MSE summed over dims, mean over batch
                gD, dzc = self.D.backward(dc, dxh)
                dz = dzc[:, :zdim]
                dmu = dz + b * mu / n
                dlv = dz * eps * 0.5 * np.exp(0.5 * lv) + b * 0.5 * (np.exp(lv) - 1) / n
                gE, _ = self.E.backward(ec, np.hstack([dmu, dlv]))
                opt.step(flat_grads(gE) + flat_grads(gD))

    def sample(self, C, rng):
        z = rng.normal(size=(len(C), self.zdim))
        return self.D(np.hstack([z, C]))


if __name__ == "__main__":
    run(CVAE, __doc__, extra_args=[(("--zdim",), dict(type=int, default=8, help="latent dimension")),
                    (("--beta",), dict(type=float, default=0.05, help="KL weight"))], torch_cls="baselines.cvae.model_torch:CVAETorch")
