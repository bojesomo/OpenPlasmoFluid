"""Mixture density network (Bishop 1994): p(encoded design | condition) as a mixture of
K diagonal Gaussians. Captures several distinct designs for one target, which a single
regression (or a tandem network) averages away. Sample, decode, rank with a surrogate.

  python -m baselines.mdn.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --out runs/mdn_F1_T1.npz
"""
from __future__ import annotations

import numpy as np

from baselines.common.generative import run
from baselines.common.nn import MLP, Adam, flat_grads


class MDN:
    def __init__(self, ctx, cond, a, K=8):
        self.K, self.d = K, ctx.enc.dim
        C, X = cond.train, ctx.X
        self.net = MLP([C.shape[1], 256, 256, K * (1 + 2 * self.d)], seed=a.seed + 2)
        opt = Adam(self.net.params(), lr=1e-3)
        rng = np.random.default_rng(a.seed)
        batch = int(np.clip(len(C) // 200, 64, 1024))
        for _ in range(a.gen_epochs):
            perm = rng.permutation(len(C))
            for s in range(0, len(C), batch):
                j = perm[s:s + batch]
                out, cache = self.net.forward(C[j])
                _, d = self._nll(out, X[j])
                grads, _ = self.net.backward(cache, d)
                opt.step(flat_grads(grads))

    def _split(self, out):
        K, d = self.K, self.d
        logit = out[:, :K]
        mu = out[:, K:K + K * d].reshape(-1, K, d)
        ls = np.clip(out[:, K + K * d:].reshape(-1, K, d), -7, 2)     # log sigma
        return logit, mu, ls

    def _nll(self, out, x):
        logit, mu, ls = self._split(out)
        n = len(x)
        z = (x[:, None, :] - mu) / np.exp(ls)
        logp_k = -0.5 * (z ** 2).sum(2) - ls.sum(2)                     # (n, K), up to a constant
        lw = logit - logit.max(1, keepdims=True)
        lw = lw - np.log(np.exp(lw).sum(1, keepdims=True))
        a = lw + logp_k
        amax = a.max(1, keepdims=True)
        lse = amax[:, 0] + np.log(np.exp(a - amax).sum(1))
        r = np.exp(a - lse[:, None])                                   # responsibilities
        w = np.exp(lw)
        dlogit = (w - r) / n
        dmu = -(r[:, :, None] * z / np.exp(ls)) / n
        dls = -(r[:, :, None] * (z ** 2 - 1)) / n
        raw_ls = out[:, self.K + self.K * self.d:].reshape(-1, self.K, self.d)
        dls = dls * ((raw_ls > -7) & (raw_ls < 2))
        return float(-lse.mean()), np.hstack([dlogit, dmu.reshape(n, -1), dls.reshape(n, -1)])

    def sample(self, C, rng):
        logit, mu, ls = self._split(self.net(C))
        p = np.exp(logit - logit.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        k = np.array([rng.choice(self.K, p=pi) for pi in p])
        idx = np.arange(len(C))
        return mu[idx, k] + np.exp(ls[idx, k]) * rng.normal(size=(len(C), self.d))


if __name__ == "__main__":
    run(MDN, __doc__, extra_args=[(("--components",), dict(type=int, default=8, help="mixture components K"))], torch_cls="baselines.mdn.model_torch:MDNTorch")
