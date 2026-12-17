"""Shared pieces for the learned baselines: data, the forward surrogate, gradient search,
candidate ranking and the proposals file.

Pipeline every learned baseline follows:
  1. load the task and the training shards (optionally a --max-train subset)
  2. fit its model(s) on encoded designs and their stored outputs
  3. produce candidate designs per task instance (search or sampling)
  4. decode + repair them into valid raw designs, rank them with a predictor, keep M
  5. write design_raw (n_instances, M, d), train_size and forward_calls
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from loaders import load_split
from openplasmofluid import design_space as ds

from .encoding import Encoder
from .nn import MLP, Adam, fit
from .objectives import instances, load_task


# --------------------------------------------------------------------- CLI
def base_parser(doc: str):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--train", required=True, help="glob of training shards")
    ap.add_argument("--M", type=int, default=5, help="proposals per task instance")
    ap.add_argument("--max-train", type=int, default=None, help="random subset of training designs")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["auto", "torch", "numpy"], default="auto",
                    help="neural-network backend: torch (GPU if available) or the NumPy fallback; "
                         "auto = torch when installed")
    ap.add_argument("--device", default="auto", help="torch device: auto, cpu, cuda, cuda:1, mps")
    g = ap.add_argument_group("forward surrogate f_theta (used by surrogate-based methods)")
    g.add_argument("--sur-width", type=int, default=256)
    g.add_argument("--sur-depth", type=int, default=3)
    g.add_argument("--sur-lr", type=float, default=1e-3)
    g.add_argument("--sur-wd", type=float, default=0.0, help="weight decay")
    return ap


def resolve_backend(name):
    if name in ("auto", "torch"):
        try:
            import torch  # noqa: F401
            return "torch"
        except ImportError:
            if name == "torch":
                raise SystemExit("--backend torch requested but PyTorch is not installed")
    return "numpy"


class Context:
    """Everything a baseline needs about the task and its training data."""

    def __init__(self, a):
        self.a = a
        self.meta, self.arr = load_task(a.task)
        tr = load_split(a.train)
        if tr["meta"]["family"] != self.meta["family"]:
            raise ValueError("train shards and task are from different families")
        keep = np.arange(len(tr["design_raw"]))
        if a.max_train is not None and a.max_train < len(keep):
            keep = np.sort(np.random.default_rng(a.train_seed).choice(keep, a.max_train, replace=False))
        self.D = tr["design_raw"][keep]
        self.T = tr["T_hem"][keep].astype(float)
        self.Mx = tr["metrics"][keep].astype(float)
        self.keys = tr["meta"]["metric_keys"]
        self.spec = ds.get(self.meta["family"])
        self.enc = Encoder(self.spec)
        self.X = self.enc.encode(self.D)
        self.inst = instances(self.meta, self.arr, self.keys)
        self.rng = np.random.default_rng(a.seed)
        self.forward_calls = 0
        self.t0 = time.time()
        self.backend = resolve_backend(getattr(a, "backend", "numpy"))
        self.device = None
        if self.backend == "torch":
            from .torch_nn import get_device, seed_all
            self.device = get_device(getattr(a, "device", "auto"))
            seed_all(a.seed)
        self.e = self.Mx[:, self.keys.index("T_ePAR")]
        self.w = self.Mx[:, self.keys.index("absorbed_particles_W")]

    def alphas(self, M):
        return np.linspace(0.0, 1.0, M) if M > 1 else np.array([0.5])

    def data_best(self, inst, k, alpha=0.5):
        """Indices of the k training designs that score best on this instance (warm starts)."""
        ok = np.ones(len(self.D), bool)
        if inst.budget is not None:
            from tasks.pareto import total_fv_array
            ok = total_fv_array(self.spec, self.D) <= inst.budget
        v = inst.value(self.T, self.Mx, alpha)
        v = np.where(ok, v, -np.inf)
        return np.argsort(-v)[:k]

    def structure_key(self, raw):
        """Categorical part of the encoded design (materials, shapes, active species), v0.7."""
        X = self.enc.encode(raw)[0]
        cat = np.ones(len(X), bool)
        cat[self.enc.cont_positions()] = False
        return tuple(np.round(X[cat], 3))

    def data_best_structures(self, inst, k, alpha=0.5, pool=20000):
        """Best training design of each of the k best categorical structures (one start per structure)."""
        out, seen = [], set()
        for j in self.data_best(inst, min(pool, len(self.D)), alpha):
            key = self.structure_key(self.D[j])
            if key not in seen:
                seen.add(key)
                out.append(j)
            if len(out) == k:
                break
        return np.array(out, int)

    def mark_trained(self):
        """Record the time from the start of the run to the end of training (v0.7.1 cost reporting): what
        follows is search. Learned baselines call this once, after fitting their models."""
        self.train_seconds = time.time() - self.t0

    def save(self, props, extra=None):
        out = Path(self.a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        backend = self.backend + (f":{self.device}" if self.device is not None else "")
        extra = dict(extra or {})
        extra.setdefault("wall_seconds", time.time() - self.t0)          # v0.7: cost reporting
        if getattr(self, "train_seconds", None) is not None:
            extra.setdefault("train_seconds", self.train_seconds)
            extra.setdefault("search_seconds", extra["wall_seconds"] - self.train_seconds)
        np.savez_compressed(out, design_raw=np.stack(props), train_size=len(self.D),
                            forward_calls=int(self.forward_calls), backend=backend, **extra)
        print(f"{Path(out).name}: proposals {np.stack(props).shape} from {len(self.D)} training designs, "
              f"{self.forward_calls} forward calls, backend {backend}, {time.time() - self.t0:.0f} s")


# --------------------------------------------------------------- surrogate
class Surrogate:
    """MLP from encoded design to [T_hem (221), metrics] (standardised)."""

    def __init__(self, ctx, hidden=(256, 256, 256), epochs=300, seed=0):
        Y = np.hstack([ctx.T, ctx.Mx])
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-8
        self.nT = ctx.T.shape[1]
        self.net = MLP([ctx.enc.dim, *hidden, Y.shape[1]], seed=seed)
        self.val_loss = fit(self.net, ctx.X, (Y - self.mu) / self.sd, epochs=epochs, seed=seed)

    def predict(self, X):
        Y = self.net(np.atleast_2d(X)) * self.sd + self.mu
        return Y[:, :self.nT], Y[:, self.nT:]

    def value_and_grad(self, X, inst, alpha=0.5):
        out, cache = self.net.forward(X)
        Y = out * self.sd + self.mu
        v, dT, dM = inst.value(Y[:, :self.nT], Y[:, self.nT:], alpha, grad=True)
        dY = np.hstack([dT, dM]) * self.sd
        _, dX = self.net.backward(cache, dY, need_params=False)
        return v, dX


def make_surrogate(ctx, epochs=300, seed=0, hidden=None):
    """Forward surrogate on the selected backend (same interface either way). Width, depth,
    learning rate and weight decay come from the --sur-* options (defaults 256, 3, 1e-3, 0)."""
    a = ctx.a
    if hidden is None:
        hidden = (getattr(a, "sur_width", 256),) * getattr(a, "sur_depth", 3)
    if ctx.backend == "torch":
        from .torch_nn import TorchSurrogate
        return TorchSurrogate(ctx, hidden=hidden, epochs=epochs, seed=seed,
                              lr=getattr(a, "sur_lr", 1e-3), wd=getattr(a, "sur_wd", 0.0))
    return Surrogate(ctx, hidden=hidden, epochs=epochs, seed=seed)


# ----------------------------------------------------------- relaxed search
def relaxed(enc, Z, temp=1.0):
    """Unconstrained parameters Z -> soft encoded X (softmax blocks, sigmoid continuous)."""
    X = np.empty_like(Z)
    for s, k in enc.block_slices():
        z = Z[:, s:s + k] / temp
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        X[:, s:s + k] = p / p.sum(1, keepdims=True)
    for p in enc.cont_positions():
        X[:, p] = 1 / (1 + np.exp(-Z[:, p]))
    return X


def relaxed_backward(enc, Z, X, dX, temp=1.0):
    dZ = np.empty_like(Z)
    for s, k in enc.block_slices():
        P, G = X[:, s:s + k], dX[:, s:s + k]
        dZ[:, s:s + k] = P * (G - (P * G).sum(1, keepdims=True)) / temp
    for p in enc.cont_positions():
        dZ[:, p] = dX[:, p] * X[:, p] * (1 - X[:, p])
    return dZ


def to_logits(enc, X, sharp=4.0):
    Z = np.empty_like(X)
    for s, k in enc.block_slices():
        Z[:, s:s + k] = sharp * X[:, s:s + k]
    for p in enc.cont_positions():
        x = np.clip(X[:, p], 1e-3, 1 - 1e-3)
        Z[:, p] = np.log(x / (1 - x))
    return Z


def anneal(step, steps, t0=1.0, t1=0.1):
    """Softmax temperature schedule: soft early (explore), nearly one-hot late (so the
    surrogate is queried where it was trained: on one-hot categorical inputs)."""
    return t0 * (t1 / t0) ** (step / max(steps - 1, 1))


def gradient_search(ctx, value_and_grad, X0, inst, alpha=0.5, steps=200, lr=0.05):
    """Maximise value(X) - loading penalty by Adam on relaxed parameters, from starts X0,
    annealing the categorical relaxation toward one-hot."""
    enc = ctx.enc
    Z = to_logits(enc, X0)
    opt = Adam([Z], lr=lr)
    cap = inst.budget if inst.budget is not None else ctx.spec.max_total_fv
    for it in range(steps):
        temp = anneal(it, steps)
        X = relaxed(enc, Z, temp)
        v, dX = value_and_grad(X, inst, alpha)
        fv, dfv = enc.total_fv_and_grad(X)
        over = fv > cap
        dX = dX - 10.0 * (over[:, None] * dfv) / cap
        opt.step([-relaxed_backward(enc, Z, X, dX, temp)])    # Adam minimises
    return relaxed(enc, Z, 0.1)


# -------------------------------------------------------- rank and select
def select(ctx, predict, inst, cand_raw, M, alpha=None):
    """Rank valid candidate designs by the predictor and keep the best M distinct ones.
    For T4 (alpha None) keep the best design for each of M weights alpha."""
    if len(cand_raw) == 0:
        return np.repeat(ctx.D[ctx.data_best(inst, 1)], M, axis=0)
    X = ctx.enc.encode(cand_raw)
    T, Mx = predict(X)
    N = ctx.spec.normalise(cand_raw)
    if inst.task == "T4":
        pick = []
        for al in ctx.alphas(M):
            v = inst.value(T, Mx, al)
            order = np.argsort(-v)
            j = next((j for j in order if j not in pick), order[0])
            pick.append(j)
        return cand_raw[pick]
    v = inst.value(T, Mx, alpha if alpha is not None else 0.5)
    pick = []
    for j in np.argsort(-v):
        if all(np.linalg.norm(N[j] - N[k]) > 1e-3 for k in pick):
            pick.append(j)
        if len(pick) == M:
            break
    while len(pick) < M:
        pick.append(pick[-1])
    return cand_raw[pick]


def decode_valid(ctx, Xsoft, budget=None):
    raw, ok = ctx.enc.decode(Xsoft, budget=budget)
    return raw[ok]


# ------------------------------------------------------- exact evaluation
def exact_eval(ctx, raw):
    """Run the reference forward model on raw designs; returns (T, M) and counts forward calls.
    Uses the fast engine (same results to ~1e-7, ~10x faster per call) when PyTorch is installed."""
    from openplasmofluid.fast import resolve_engine, simulate_many
    raw = np.atleast_2d(raw)
    outs = simulate_many([ctx.spec.to_design(r) for r in raw], tier=ctx.meta["tier"], solar=ctx.meta["solar"],
                         n_nodes=int(ctx.meta.get("n_nodes", 9)), engine=resolve_engine("auto", ctx.meta["tier"]),
                         workers=1)
    ctx.forward_calls += len(raw)
    return np.array([o["spectra"].T_hem for o in outs]), np.array([[o["metrics"][k] for k in ctx.keys] for o in outs])


# ------------------------------------------------------ condition vectors
class Conditions:
    """Condition vectors for inverse / generative models.
    'spectrum': T_hem compressed to n_pc principal components, standardised (T1).
    'objectives': (T_ePAR, absorbed kW/m2), standardised (T2, T2X, T3, T4)."""

    def __init__(self, ctx, n_pc=16):
        self.kind = "spectrum" if ctx.meta["task"] == "T1" else "objectives"
        if self.kind == "spectrum":
            self.mean = ctx.T.mean(0)
            _, _, Vt = np.linalg.svd(ctx.T - self.mean, full_matrices=False)
            self.V = Vt[:n_pc].T
            C = (ctx.T - self.mean) @ self.V
        else:
            C = np.stack([ctx.e, ctx.w / 1000.0], 1)
        self.mu, self.sd = C.mean(0), C.std(0) + 1e-8
        self.train = (C - self.mu) / self.sd

    def for_instance(self, ctx, inst, n):
        if self.kind == "spectrum":
            c = ((inst.p - self.mean) @ self.V - self.mu) / self.sd
            return np.repeat(c[None], n, 0) + ctx.rng.normal(0, 0.05, (n, len(c)))
        pts = inst.objective_pair_target(ctx.e, ctx.w, ctx.rng, n)
        return (pts - self.mu) / self.sd
