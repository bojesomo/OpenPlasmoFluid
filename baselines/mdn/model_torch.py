"""PyTorch mixture density network (same model as the NumPy version in run.py)."""
from __future__ import annotations

import numpy as np
import torch

from baselines.common.torch_nn import fit_torch, mlp, t


class MDNTorch:
    def __init__(self, ctx, cond, a, K=None):
        K = K or getattr(a, "components", 8)
        w, depth = getattr(a, "gen_width", 256), getattr(a, "gen_depth", None) or 2
        self.K, self.d, self.dev = K, ctx.enc.dim, ctx.device
        self.net = mlp([cond.train.shape[1], *([w] * depth), K * (1 + 2 * self.d)])
        fit_torch(self.net, cond.train, ctx.X, self.dev, loss_fn=lambda m, c, x: self._nll(m(c), x),
                  epochs=a.gen_epochs, seed=a.seed, patience=30, lr=getattr(a, "gen_lr", 1e-3))

    def _split(self, out):
        K, d = self.K, self.d
        return (out[:, :K], out[:, K:K + K * d].reshape(-1, K, d),
                out[:, K + K * d:].reshape(-1, K, d).clamp(-7, 2))

    def _nll(self, out, x):
        logit, mu, ls = self._split(out)
        z = (x[:, None, :] - mu) / ls.exp()
        logp = -0.5 * (z ** 2).sum(2) - ls.sum(2) + torch.log_softmax(logit, 1)
        return -torch.logsumexp(logp, 1).mean()

    @torch.no_grad()
    def sample(self, C, rng):
        logit, mu, ls = self._split(self.net(t(C, self.dev)))
        g = torch.Generator(device=self.dev).manual_seed(int(rng.integers(2**31)))
        k = torch.multinomial(torch.softmax(logit, 1), 1, generator=g)[:, 0]
        i = torch.arange(len(C), device=self.dev)
        x = mu[i, k] + ls[i, k].exp() * torch.randn(mu[i, k].shape, generator=g, device=self.dev)
        return x.double().cpu().numpy()
