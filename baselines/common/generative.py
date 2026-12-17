"""Shared driver for conditional generative baselines (MDN, cVAE, flow matching).

Each model learns p(encoded design | condition) from the training data. For every task
instance it samples many designs under that instance's conditions, decodes and repairs
them, then a forward MLP surrogate ranks them and the best M are kept ("generate, then
filter"). Conditions: spectrum principal components (T1) or the objective pair
(T_ePAR, absorbed kW/m2) for T2, T2X, T3 and T4.
"""
from __future__ import annotations

from baselines.common.core import Conditions, Context, base_parser, decode_valid, make_surrogate, select


def run(model_cls, doc, argv=None, extra_args=None, torch_cls=None):
    """model_cls: NumPy model; torch_cls: '<module>:<Class>' of the PyTorch model, used when
    the backend is torch (imported lazily so the NumPy path never needs PyTorch)."""
    ap = base_parser(doc)
    ap.add_argument("--epochs", type=int, default=300, help="surrogate epochs")
    ap.add_argument("--gen-epochs", type=int, default=200, help="generative model epochs")
    ap.add_argument("--samples", type=int, default=512, help="designs sampled per instance")
    ap.add_argument("--gen-width", type=int, default=256, help="hidden width of the generative networks")
    ap.add_argument("--gen-depth", type=int, default=None, help="hidden layers (default: the model's own)")
    ap.add_argument("--gen-lr", type=float, default=1e-3)
    for args, kw in (extra_args or []):
        ap.add_argument(*args, **kw)
    a = ap.parse_args(argv)
    ctx = Context(a)
    sur = make_surrogate(ctx, epochs=a.epochs, seed=a.seed)
    cond = Conditions(ctx)
    if ctx.backend == "torch" and torch_cls:
        import importlib
        mod, name = torch_cls.split(":")
        model_cls = getattr(importlib.import_module(mod), name)
    model = model_cls(ctx, cond, a)
    ctx.mark_trained()
    props = []
    for inst in ctx.inst:
        X = model.sample(cond.for_instance(ctx, inst, a.samples), ctx.rng)
        cand = decode_valid(ctx, X, inst.budget)
        props.append(select(ctx, sur.predict, inst, cand, a.M))
    ctx.save(props)
