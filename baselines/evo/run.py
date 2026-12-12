"""Global search with the exact simulator in the loop (v0.7).

Population-based optimisers over the full encoded design vector X in [0, 1]^d (one-hot categorical blocks and
continuous parameters); every candidate is decoded and repaired into a valid design and evaluated with the EXACT
forward model, so categorical choices (materials, shapes, number of species) are searched too.

  --algo de      differential evolution, DE/rand/1/bin (scalar tasks T1, T1N/T1P/T1H, T2X, T2R, T3)
  --algo cmaes   CMA-ES with box constraints (pycma), restarted from the next best data design when it stalls
  --algo nsga2   NSGA-II (pymoo) for T4: maximise (T_ePAR, particle-absorbed power) under the loading budget;
                 the M proposals are the greedy-hypervolume subset of everything evaluated

Initial populations contain the encodings of the best training designs for the instance (these cost no forward
calls, as for the other exact-simulator baselines) plus uniform random vectors. --budget is a hard cap on exact
forward calls per instance. With a large budget this baseline is the global-search reference used to classify
T2X targets as reached or unresolved (experiments/reachability.py).

  python -m baselines.evo.run --algo de --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --budget 500 --out runs/de_F1_T1.npz
"""
from __future__ import annotations

from openplasmofluid.parallel import safe_pool
import time

import numpy as np

from baselines.common.core import Context, base_parser, exact_eval
from baselines.common.physics_loop import Evaluated, final_selection, warm_start

_G = {}


def _evaluate_batch(ctx, inst, ev, X, cap, alpha=0.5):
    """Decode X, evaluate new designs exactly (batched), return values (higher is better) and raw designs.
    Stops adding new evaluations once ev.calls reaches cap (those candidates get -inf)."""
    raw, ok = ctx.enc.decode(X, budget=inst.budget)
    vals = np.full(len(X), -np.inf)
    new, new_idx = [], []
    for i, (r, o) in enumerate(zip(raw, ok)):
        if not o:
            continue
        k = ev._key(r)
        if k in ev._seen:
            index = getattr(ev, "_key_index", None)
            if index is None or len(index) != len(ev.raw):        # key -> row of ev.raw, rebuilt only on growth
                index = {}
                for jj, x in enumerate(ev.raw):
                    index.setdefault(ev._key(x), jj)
                ev._key_index = index
            j = index[k]
            vals[i] = float(inst.value(np.array([ev.T[j]]), np.array([ev.M[j]]), alpha)[0]) \
                if inst.task != "T4" else 0.0
        elif ev.calls + len(new) < cap:
            new.append(r)
            new_idx.append(i)
    if new:
        T, M = exact_eval(ctx, np.array(new))
        ev.calls += len(new)
        ev.add_known(np.array(new), T, M)
        if inst.task != "T4":
            v = inst.value(T, M, alpha)
            v = v[0] if isinstance(v, tuple) else v
            vals[new_idx] = v
    return vals, raw


STALL_GENERATIONS = 50     # generations without a new design before DE stops as converged


def run_de(ctx, inst, ev, a, rng):
    d = ctx.enc.dim
    P = a.pop
    idx = warm_start(ctx, inst, ev, min(P // 2, a.starts))
    X = np.vstack([ctx.X[idx], rng.random((P - len(idx), d))])
    f, _ = _evaluate_batch(ctx, inst, ev, X, a.budget)
    stall = 0
    while ev.calls < a.budget:
        calls0 = ev.calls
        trial = np.empty_like(X)
        for i in range(P):
            r1, r2, r3 = rng.choice([j for j in range(P) if j != i], 3, replace=False)
            mutant = np.clip(X[r1] + a.F * (X[r2] - X[r3]), 0, 1)
            cross = rng.random(d) < a.CR
            cross[rng.integers(d)] = True
            trial[i] = np.where(cross, mutant, X[i])
        ft, _ = _evaluate_batch(ctx, inst, ev, trial, a.budget)
        better = ft >= f
        X[better], f[better] = trial[better], ft[better]
        if not np.isfinite(ft).any():
            break
        # A converged population proposes only designs evaluated before (they decode to the same repaired
        # design), which use no budget; without this check the loop would never end.
        stall = stall + 1 if ev.calls == calls0 else 0
        if stall >= STALL_GENERATIONS:
            break


def run_cmaes(ctx, inst, ev, a, rng):
    import cma
    d = ctx.enc.dim
    idx = warm_start(ctx, inst, ev, a.starts)
    k = 0
    while ev.calls < a.budget and k < len(idx):
        es = cma.CMAEvolutionStrategy(ctx.X[idx[k]].copy(), a.sigma0,
                                      {"bounds": [0, 1], "popsize": a.pop, "seed": int(rng.integers(1, 2**31 - 1)),
                                       "verbose": -9})
        stall = 0
        best = -np.inf
        while ev.calls < a.budget and not es.stop():
            X = np.clip(np.array(es.ask()), 0, 1)
            f, _ = _evaluate_batch(ctx, inst, ev, X, a.budget)
            fin = np.where(np.isfinite(f), f, np.nanmin(np.where(np.isfinite(f), f, np.nan)) - 1.0
                           if np.isfinite(f).any() else -1e3)
            es.tell(list(X), list(-fin))
            stall = stall + 1 if fin.max() <= best + 1e-9 else 0
            best = max(best, fin.max())
            if stall >= 15:
                break
        k += 1                                              # restart from the next best data design


def run_nsga2(ctx, inst, ev, a, rng):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination
    d = ctx.enc.dim
    idx = warm_start(ctx, inst, ev, a.starts)
    ie, iw = ctx.keys.index("T_ePAR"), ctx.keys.index("absorbed_particles_W")

    class P(Problem):
        def __init__(self):
            super().__init__(n_var=d, n_obj=2, xl=0.0, xu=1.0)

        def _evaluate(self, X, out, *args, **kw):
            _evaluate_batch(ctx, inst, ev, X, a.budget)
            raw, ok = ctx.enc.decode(X, budget=inst.budget)
            F = np.zeros((len(X), 2))
            keys = [ev._key(x) for x in ev.raw]
            for i, (r, o) in enumerate(zip(raw, ok)):
                k = ev._key(r)
                if o and k in ev._seen:
                    j = keys.index(k)
                    F[i] = [-ev.M[j][ie], -ev.M[j][iw] / 1000.0]
            out["F"] = F

    X0 = np.vstack([ctx.X[idx], rng.random((max(0, a.pop - len(idx)), d))])[:a.pop]
    minimize(P(), NSGA2(pop_size=a.pop, sampling=X0), get_termination("n_eval", a.budget),
             seed=int(rng.integers(1, 2**31 - 1)), verbose=False)


def select_t4(ctx, inst, ev, M):
    from tasks.build import greedy_hv_subset
    from tasks.pareto import total_fv_array
    raw, T, Mx = ev.arrays()
    ok = total_fv_array(ctx.spec, raw) <= inst.budget * (1 + 1e-9)
    raw, Mx = raw[ok], Mx[ok]
    e, w = Mx[:, ctx.keys.index("T_ePAR")], Mx[:, ctx.keys.index("absorbed_particles_W")]
    idx, _ = greedy_hv_subset(e, w, M)
    pick = list(idx) + [int(np.argmax(e))] * (M - len(idx))
    return raw[pick]


def _setup(a):
    from openplasmofluid.parallel import limit_threads
    limit_threads(1)
    ctx = Context(a)
    _G.update(ctx=ctx, a=a)
    return ctx


def solve_instance(i):
    ctx, a = _G["ctx"], _G["a"]
    inst = ctx.inst[i]
    rng = np.random.default_rng([a.seed, i, 7])
    calls0 = ctx.forward_calls
    ev = Evaluated(ctx)
    if inst.task == "T4" or a.algo == "nsga2":
        if inst.task != "T4":
            raise SystemExit("nsga2 is for T4; use de or cmaes for scalar tasks")
        run_nsga2(ctx, inst, ev, a, rng)
        return select_t4(ctx, inst, ev, a.M), ctx.forward_calls - calls0
    {"de": run_de, "cmaes": run_cmaes}[a.algo](ctx, inst, ev, a, rng)
    return final_selection(ctx, inst, ev, a.M), ctx.forward_calls - calls0


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--algo", choices=["de", "cmaes", "nsga2"], default="de")
    ap.add_argument("--budget", type=int, default=200, help="exact forward calls per instance (hard cap)")
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--starts", type=int, default=10, help="best training designs seeded into the population")
    ap.add_argument("--F", type=float, default=0.7)
    ap.add_argument("--CR", type=float, default=0.9)
    ap.add_argument("--sigma0", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=1, help="processes solving instances in parallel (0 = all cores)")
    a = ap.parse_args(argv)
    from openplasmofluid.parallel import default_workers, single_thread_env
    workers = default_workers() if a.workers == 0 else a.workers
    t0 = time.time()
    ctx = _setup(a)
    n = len(ctx.inst)
    if workers > 1 and n > 1:
        with single_thread_env(), safe_pool("spawn", min(workers, n), initializer=_setup, initargs=(a,)) as p:
            res = p.map(solve_instance, range(n), chunksize=1)
    else:
        res = [solve_instance(i) for i in range(n)]
    ctx.forward_calls = sum(r[1] for r in res)
    ctx.save([r[0] for r in res], {"search_seconds": time.time() - t0})


if __name__ == "__main__":
    main()
