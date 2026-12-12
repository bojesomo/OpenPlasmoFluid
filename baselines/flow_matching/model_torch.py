"""PyTorch conditional flow matching (same model as the NumPy version in run.py).
Fresh (x0, t) pairs are drawn every batch, so the network sees new noise each epoch."""
from __future__ import annotations

import numpy as np
import torch

from baselines.common.torch_nn import mlp, t


class FlowMatchingTorch:
    def __init__(self, ctx, cond, a, steps=None):
        self.dev, self.steps = ctx.device, steps or getattr(a, "euler_steps", 32)
        C, X1 = t(cond.train, self.dev), t(ctx.X * 2 - 1, self.dev)
        self.d = X1.shape[1]
        hid = [getattr(a, "gen_width", 256)] * (getattr(a, "gen_depth", None) or 3)
        self.net = mlp([self.d + 1 + C.shape[1], *hid, self.d]).to(self.dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=getattr(a, "gen_lr", 1e-3))
        g = torch.Generator().manual_seed(a.seed)
        n = len(C)
        batch = int(np.clip(n // 100, 64, 1024))
        iters = a.gen_epochs * max(1, 20000 // n)          # match the NumPy version's sample count
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters * max(1, n // batch))
        for _ in range(iters):
            perm = torch.randperm(n, generator=g).to(self.dev)
            for s in range(0, n, batch):
                j = perm[s:s + batch]
                x0 = torch.randn_like(X1[j])
                tt = torch.rand((len(j), 1), device=self.dev)
                xt = (1 - tt) * x0 + tt * X1[j]
                loss = ((self.net(torch.cat([xt, tt, C[j]], 1)) - (X1[j] - x0)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        self.net.eval()

    @torch.no_grad()
    def sample(self, C, rng):
        g = torch.Generator(device=self.dev).manual_seed(int(rng.integers(2**31)))
        Ct = t(C, self.dev)
        x = torch.randn((len(C), self.d), generator=g, device=self.dev)
        dt = 1.0 / self.steps
        for i in range(self.steps):
            tt = torch.full((len(C), 1), i * dt, device=self.dev)
            x = x + dt * self.net(torch.cat([x, tt, Ct], 1))
        return ((x + 1) / 2).double().cpu().numpy()
