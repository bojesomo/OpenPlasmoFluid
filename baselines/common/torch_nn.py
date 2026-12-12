"""PyTorch backend for the learned baselines (selected with --backend torch, the default
when PyTorch is installed). Same models and interfaces as the NumPy fallback in nn.py and
core.py, so a baseline's logic does not depend on the backend; training runs on GPU when
one is available (--device auto|cpu|cuda|mps).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

DTYPE = torch.float32


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def t(x, device, dtype=DTYPE):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def mlp(sizes):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


def fit_torch(model, X, Y, device, loss_fn=None, epochs=300, batch=None, lr=1e-3, wd=0.0, val_frac=0.1,
              seed=0, patience=30):
    """Mini-batch Adam with early stopping on a validation split; keeps the best weights.
    X, Y: NumPy arrays or tensors. loss_fn(model, xb, yb) -> scalar (default: MSE)."""
    g = torch.Generator().manual_seed(seed)
    X, Y = t(X, device), t(Y, device)
    n = len(X)
    batch = batch or int(np.clip(n // 200, 64, 1024))
    idx = torch.randperm(n, generator=g).to(device)
    nv = max(1, int(n * val_frac)) if n > 20 else 0
    va, tr = idx[:nv], idx[nv:]
    if loss_fn is None:
        def loss_fn(m, xb, yb):
            return torch.mean((m(xb) - yb) ** 2)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = float("inf"), {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
    for _ in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=g).to(device)]
        for s in range(0, len(perm), batch):
            j = perm[s:s + batch]
            opt.zero_grad()
            loss_fn(model, X[j], Y[j]).backward()
            opt.step()
        if nv:
            model.eval()
            with torch.no_grad():
                vl = float(loss_fn(model, X[va], Y[va]))
            if vl < best - 1e-7:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if nv:
        model.load_state_dict(best_state)
    model.eval()
    return best


class TorchSurrogate:
    """Encoded design -> [T_hem, metrics] (standardised); NumPy in/out, torch inside."""

    def __init__(self, ctx, hidden=(256, 256, 256), epochs=300, seed=0, lr=1e-3, wd=0.0):
        self.dev = ctx.device
        Y = np.hstack([ctx.T, ctx.Mx])
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-8
        self.nT = ctx.T.shape[1]
        torch.manual_seed(seed)
        self.net = mlp([ctx.enc.dim, *hidden, Y.shape[1]])
        self.val_loss = fit_torch(self.net, ctx.X, (Y - self.mu) / self.sd, self.dev, epochs=epochs, seed=seed,
                                  lr=lr, wd=wd)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self._mu, self._sd = t(self.mu, self.dev), t(self.sd, self.dev)

    def std_out(self, Xt):
        """Standardised outputs for a tensor input (differentiable)."""
        return self.net(Xt)

    def predict(self, X):
        with torch.no_grad():
            Y = (self.net(t(np.atleast_2d(X), self.dev)) * self._sd + self._mu).double().cpu().numpy()
        return Y[:, :self.nT], Y[:, self.nT:]

    def value_and_grad(self, X, inst, alpha=0.5):
        Xt = t(X, self.dev).requires_grad_(True)
        Y = self.net(Xt) * self._sd + self._mu
        Yn = Y.detach().double().cpu().numpy()
        v, dT, dM = inst.value(Yn[:, :self.nT], Yn[:, self.nT:], alpha, grad=True)
        Y.backward(t(np.hstack([dT, dM]), self.dev))
        return v, Xt.grad.double().cpu().numpy()


def relaxed_torch(enc, Z, temp=1.0):
    """Unconstrained Z -> soft encoded X (softmax per categorical block, sigmoid for continuous)."""
    parts = torch.empty_like(Z)
    for s, k in enc.block_slices():
        parts[:, s:s + k] = torch.softmax(Z[:, s:s + k] / temp, dim=1)
    cp = torch.as_tensor(enc.cont_positions(), device=Z.device, dtype=torch.long)
    parts[:, cp] = torch.sigmoid(Z[:, cp])
    return parts
