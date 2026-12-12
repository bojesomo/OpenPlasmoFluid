"""Conditional flow matching (Lipman et al. 2023), the diffusion-family baseline.

A velocity network v(x_t, t, c) learns to transport Gaussian noise x0 to designs x1 along
straight paths x_t = (1 - t) x0 + t x1 (target velocity x1 - x0). Sampling integrates
dx/dt = v from t = 0 to 1 with Euler steps. Sample, decode, rank with a surrogate.

  python -m baselines.flow_matching.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --out runs/fm_F1_T1.npz
"""
from __future__ import annotations

import numpy as np

from baselines.common.generative import run
from baselines.common.nn import MLP, fit


class FlowMatching:
    def __init__(self, ctx, cond, a, steps=32):
        C, X1 = cond.train, ctx.X * 2 - 1                              # designs scaled to [-1, 1]
        rng = np.random.default_rng(a.seed)
        reps = max(1, 20000 // len(C))                                 # several (t, x0) draws per design
        Cr, X1r = np.repeat(C, reps, 0), np.repeat(X1, reps, 0)
        X0 = rng.normal(size=X1r.shape)
        t = rng.random((len(X1r), 1))
        Xt = (1 - t) * X0 + t * X1r
        self.net = MLP([X1.shape[1] + 1 + C.shape[1], 256, 256, 256, X1.shape[1]], seed=a.seed + 5)
        fit(self.net, np.hstack([Xt, t, Cr]), X1r - X0, epochs=a.gen_epochs, seed=a.seed, patience=15)
        self.steps = steps

    def sample(self, C, rng):
        x = rng.normal(size=(len(C), self.net.sizes[-1]))
        dt = 1.0 / self.steps
        for i in range(self.steps):
            t = np.full((len(C), 1), i * dt)
            x = x + dt * self.net(np.hstack([x, t, C]))
        return (x + 1) / 2


if __name__ == "__main__":
    run(FlowMatching, __doc__, extra_args=[(("--euler-steps",), dict(type=int, default=32, help="Euler steps when sampling"))], torch_cls="baselines.flow_matching.model_torch:FlowMatchingTorch")
