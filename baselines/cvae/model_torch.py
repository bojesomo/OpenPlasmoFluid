"""PyTorch conditional VAE (same model as the NumPy version in run.py)."""
from __future__ import annotations

import numpy as np
import torch

from baselines.common.torch_nn import mlp, t


class CVAETorch:
    def __init__(self, ctx, cond, a, zdim=None, beta=None):
        zdim = zdim or getattr(a, "zdim", 8)
        beta = getattr(a, "beta", 0.05) if beta is None else beta
        hid = [getattr(a, "gen_width", 256)] * (getattr(a, "gen_depth", None) or 2)
        self.zdim, self.d, self.dev = zdim, ctx.enc.dim, ctx.device
        C, X = t(cond.train, self.dev), t(ctx.X, self.dev)
        self.E = mlp([self.d + C.shape[1], *hid, 2 * zdim]).to(self.dev)
        self.D = mlp([zdim + C.shape[1], *hid, self.d]).to(self.dev)
        opt = torch.optim.Adam(list(self.E.parameters()) + list(self.D.parameters()), lr=getattr(a, "gen_lr", 1e-3))
        g = torch.Generator().manual_seed(a.seed)
        n = len(C)
        batch = int(np.clip(n // 200, 64, 1024))
        for ep in range(a.gen_epochs):
            b = beta * min(1.0, (ep + 1) / 20)                       # KL warm-up
            perm = torch.randperm(n, generator=g).to(self.dev)
            for s in range(0, n, batch):
                j = perm[s:s + batch]
                h = self.E(torch.cat([X[j], C[j]], 1))
                mu, lv = h[:, :zdim], h[:, zdim:].clamp(-8, 8)
                z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
                xh = self.D(torch.cat([z, C[j]], 1))
                rec = ((xh - X[j]) ** 2).sum(1).mean()
                kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(1).mean()
                opt.zero_grad()
                (rec + b * kl).backward()
                opt.step()
        self.E.eval(), self.D.eval()

    @torch.no_grad()
    def sample(self, C, rng):
        g = torch.Generator(device=self.dev).manual_seed(int(rng.integers(2**31)))
        Ct = t(C, self.dev)
        z = torch.randn((len(C), self.zdim), generator=g, device=self.dev)
        return self.D(torch.cat([z, Ct], 1)).double().cpu().numpy()
