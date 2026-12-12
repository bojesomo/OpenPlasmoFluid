"""Physics-in-the-loop local optimisation with finite-difference gradients.

The benchmark's "differentiable physics" baseline, without an autodiff framework:
L-BFGS-B (SciPy) climbs the task objective computed by the EXACT forward model, with
gradients by finite differences over the design's continuous parameters (normalised to
[0, 1]); categorical choices (material, shell, shape, number of species) stay fixed at
those of the start design. Starts: the best training designs for each instance (and, for
T4, for each trade-off weight). Every model evaluation counts as a forward call.

An autodiff version (Mie + slab transport in JAX or PyTorch) would replace the finite
differences with exact gradients at roughly one forward-call cost; it needs one of those
frameworks installed.

  python -m baselines.physics_fd.run --task tasks/F1_T2X.npz --train "data/F1/train_*.npz" --budget 40 --out runs/pfd_F1_T2X.npz
"""
from __future__ import annotations

from openplasmofluid.parallel import safe_pool
import numpy as np
from scipy.optimize import minimize

from baselines.common.core import Context, base_parser
from baselines.common.physics_loop import Evaluated, final_selection, warm_start


class _Budget(Exception):
    pass


def optimise_from(ctx, inst, ev, x0, alpha, cap):
    """L-BFGS-B from x0 until the instance has used `cap` exact forward calls in total."""
    cont = np.array(ctx.enc.cont_positions())

    def f(u):
        if ev.calls >= cap:
            raise _Budget
        x = x0.copy()
        x[cont] = u
        raw, ok = ctx.enc.decode(x[None], budget=inst.budget)
        if not ok[0]:
            return 1e3
        T, M = ev.evaluate(raw[0])
        return -float(inst.value(T, M, alpha)[0])

    try:
        minimize(f, x0[cont], method="L-BFGS-B", bounds=[(0, 1)] * len(cont), options={"eps": 2e-3})
    except _Budget:
        pass


_G = {}


def _setup(a):
    from openplasmofluid.parallel import limit_threads
    limit_threads(1)
    ctx = Context(a)
    _G.update(ctx=ctx, a=a)
    return ctx


def solve_instance(i):
    """Deterministic (no random numbers): identical results for any number of workers."""
    ctx, a = _G["ctx"], _G["a"]
    inst = ctx.inst[i]
    calls0 = ctx.forward_calls
    ev = Evaluated(ctx)
    alphas = ctx.alphas(a.M) if inst.task == "T4" else [0.5]
    runs = [(al, s) for al in alphas for s in range(a.starts if inst.task != "T4" else 1)]
    per = max(1, a.budget // len(runs))
    for r, (al, s) in enumerate(runs):
        idx = warm_start(ctx, inst, ev, a.starts, al)
        x0 = ctx.X[idx[min(s, len(idx) - 1)]].copy()
        optimise_from(ctx, inst, ev, x0, al, a.budget if r == len(runs) - 1 else per * (r + 1))
    return final_selection(ctx, inst, ev, a.M), ctx.forward_calls - calls0


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--budget", type=int, default=40, help="exact forward calls per instance (hard cap)")
    ap.add_argument("--starts", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1,
                    help="processes optimising instances in parallel, one thread each (0 = all cores)")
    a = ap.parse_args(argv)
    from openplasmofluid.parallel import default_workers, single_thread_env
    workers = default_workers() if a.workers == 0 else a.workers
    ctx = _setup(a)
    n = len(ctx.inst)
    if workers > 1 and n > 1:
        with single_thread_env(), safe_pool("spawn", min(workers, n), initializer=_setup, initargs=(a,)) as p:
            res = p.map(solve_instance, range(n), chunksize=1)
    else:
        res = [solve_instance(i) for i in range(n)]
    ctx.forward_calls = sum(r[1] for r in res)
    ctx.save([r[0] for r in res])


if __name__ == "__main__":
    main()
