"""A small NumPy multilayer perceptron with Adam, parameter gradients and input gradients.

Enough for the benchmark's learned baselines (surrogates, tandem, MDN, cVAE,
flow matching) without a deep-learning framework. Activation: SiLU.
"""
from __future__ import annotations

import numpy as np


def _silu(x):
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))
    return x * s, s


class MLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.sizes = list(sizes)

    # ------------------------------------------------------------- forward
    def forward(self, X):
        cache = []
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            last = i == len(self.W) - 1
            if last:
                cache.append((h, z, None))
                h = z
            else:
                a, s = _silu(z)
                cache.append((h, z, s))
                h = a
        return h, cache

    def __call__(self, X):
        return self.forward(X)[0]

    # ------------------------------------------------------------ backward
    def backward(self, cache, dout, need_params=True):
        """Returns (param grads [(dW, db), ...], d input)."""
        grads = []
        g = dout
        for i in reversed(range(len(self.W))):
            h, z, s = cache[i]
            if s is not None:                      # SiLU derivative
                g = g * (s + z * s * (1 - s))
            if need_params:
                grads.append((h.T @ g, g.sum(0)))
            g = g @ self.W[i].T
        return grads[::-1], g

    def params(self):
        return [p for wb in zip(self.W, self.b) for p in wb]

    def state(self):
        return {"sizes": self.sizes, "W": [w.copy() for w in self.W], "b": [b.copy() for b in self.b]}

    def load(self, st):
        self.W = [w.copy() for w in st["W"]]
        self.b = [b.copy() for b in st["b"]]


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.p = params
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.lr, self.b1, self.b2, self.eps, self.wd, self.t = lr, b1, b2, eps, wd, 0

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.p, grads)):
            if self.wd and p.ndim == 2:
                g = g + self.wd * p
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


def flat_grads(grads):
    return [g for wb in grads for g in wb]


def fit(model, X, Y, loss_grad=None, epochs=300, batch=None, lr=1e-3, wd=0.0, val_frac=0.1,
        seed=0, patience=30, verbose=False):
    """Train model on (X, Y) with mean-squared error (or a custom loss_grad(pred, Y) -> (loss, dpred)).
    Keeps the weights with the best validation loss."""
    rng = np.random.default_rng(seed)
    n = len(X)
    if batch is None:                      # small batches for small data, ~200 steps/epoch for large
        batch = int(np.clip(n // 200, 64, 1024))
    idx = rng.permutation(n)
    nv = max(1, int(n * val_frac)) if n > 20 else 0
    va, tr = idx[:nv], idx[nv:]
    opt = Adam(model.params(), lr=lr, wd=wd)
    if loss_grad is None:
        def loss_grad(p, y):
            d = p - y
            return float(np.mean(d * d)), 2 * d / d.size
    best, best_state, bad = np.inf, model.state(), 0
    for ep in range(epochs):
        perm = rng.permutation(tr)
        for s in range(0, len(perm), batch):
            j = perm[s:s + batch]
            out, cache = model.forward(X[j])
            _, d = loss_grad(out, Y[j])
            grads, _ = model.backward(cache, d)
            opt.step(flat_grads(grads))
        if nv:
            vl = loss_grad(model(X[va]), Y[va])[0]
            if verbose:
                print(f"epoch {ep}: val {vl:.5f}")
            if vl < best - 1e-7:
                best, best_state, bad = vl, model.state(), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if nv:
        model.load(best_state)
    return best
