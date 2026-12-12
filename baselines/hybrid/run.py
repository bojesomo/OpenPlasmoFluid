"""Hybrid inverse design: generative proposals + differentiable-physics refinement.

Differentiable physics (baselines.physics_torch) refines only continuous parameters; its
categorical choices (materials, shapes, which species are present) come from the training
designs it starts from. The generative models learn categorical choices but cannot refine
them precisely. This baseline combines the two:

  1. a conditional flow-matching model (baselines.flow_matching) samples --samples designs
     for each instance under the instance's condition; they are decoded and repaired;
  2. the candidate pool is these samples plus the --data-starts best training designs;
     every candidate is scored by the differentiable twin (no exact simulations);
  3. the --starts best candidates are kept, preferring distinct categorical structures
     (at most one start per structure before any structure is used twice);
  4. each start is refined by --steps Adam steps through the twin with projection, exactly
     as in physics_torch, and the best visited designs are proposed.

With the defaults the refinement budget (5 starts x 50 steps) equals that of physics_torch;
the extra cost is training the flow model and scoring the pool with the twin.
--data-starts 0 gives the generative-only variant used in the ablation.

  python -m baselines.hybrid.run --task tasks/F4_T1.npz --train "data/F4/train_*.npz" --out runs/hybrid_F4_T1.npz
"""
from __future__ import annotations

from openplasmofluid.parallel import safe_pool
import time

import numpy as np
import torch

from baselines.common.core import Conditions, Context, base_parser, decode_valid
from baselines.physics_torch.run import climb, pick, project
from openplasmofluid.diff import DiffForward, train_transport_net

_G = {}


def _structure(ctx, raw):
    """Categorical part of the encoded design (materials, shapes, active species)."""
    X = ctx.enc.encode(raw)[0]
    cat = np.ones(len(X), bool)
    cat[ctx.enc.cont_positions()] = False
    return tuple(np.round(X[cat], 3))


def _twin_value(ctx, f, inst, raw, alpha):
    with torch.no_grad():
        u = torch.tensor(f.u_of(raw), dtype=torch.float64)
        T, M, _ = f(raw, u)
    v = inst.value(T.numpy()[None], M.numpy()[None], alpha)
    v = v[0] if isinstance(v, tuple) else v
    v = float(np.ravel(v)[0])
    return v if np.isfinite(v) else -np.inf


def choose_starts(ctx, f, inst, pool, alpha, k):
    """Best k candidates by twin value, one per categorical structure first."""
    scored = sorted(((_twin_value(ctx, f, inst, r, alpha), j) for j, r in enumerate(pool)), reverse=True)
    chosen, seen = [], set()
    for v, j in scored:                                   # pass 1: distinct structures
        s = _structure(ctx, pool[j])
        if s not in seen and np.isfinite(v):
            chosen.append(j)
            seen.add(s)
        if len(chosen) == k:
            return [pool[j] for j in chosen], len(scored)
    for v, j in scored:                                   # pass 2: fill with the next best
        if j not in chosen and np.isfinite(v):
            chosen.append(j)
        if len(chosen) == k:
            break
    return [pool[j] for j in chosen], len(scored)


def _setup(a, gen, threads):
    from openplasmofluid.parallel import limit_threads
    limit_threads(threads)
    ctx = Context(a)
    f = DiffForward(ctx.spec, ctx.keys, n_nodes=int(ctx.meta.get("n_nodes", 9)), solar=ctx.meta["solar"],
                    transport=a.transport, transport_net=None if a.transport == "ad" else train_transport_net())
    _G.update(ctx=ctx, f=f, a=a, gen=gen)
    return ctx, f


def solve_instance(i):
    ctx, f, a, gen = _G["ctx"], _G["f"], _G["a"], _G["gen"]
    inst = ctx.inst[i]
    cap = min(inst.budget, ctx.spec.max_total_fv) if inst.budget is not None else ctx.spec.max_total_fv
    alphas = ctx.alphas(a.M) if inst.task == "T4" else [0.5]
    visited, evals = [], 0
    for al in alphas:
        pool = [ctx.D[j] for j in ctx.data_best(inst, a.data_starts, al)] if a.data_starts else []
        pool += list(gen[i])
        pool = [project(ctx, r, ctx.enc.encode(r)[0, ctx.enc.cont_positions()], inst.budget)[0] for r in pool]
        starts, n_scored = choose_starts(ctx, f, inst, pool, al, a.starts)
        evals += n_scored
        for raw in starts:
            for v, r in climb(ctx, f, inst, raw, al, a.steps, a.lr, cap):
                visited.append((al, v, r))
                evals += 1
    a.verify = 0
    return pick(ctx, inst, visited, alphas, a), evals


def _winit(a, gen):
    _setup(a, gen, 1)


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--samples", type=int, default=256, help="generated candidates per instance")
    ap.add_argument("--data-starts", type=int, default=4, help="best training designs added to the pool")
    ap.add_argument("--starts", type=int, default=5, help="refined starts per instance (per weight in T4)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--transport", choices=["net", "ad"], default="net")
    ap.add_argument("--gen-epochs", type=int, default=200)
    ap.add_argument("--gen-width", type=int, default=256)
    ap.add_argument("--gen-depth", type=int, default=None)
    ap.add_argument("--gen-lr", type=float, default=1e-3)
    ap.add_argument("--euler-steps", type=int, default=32)
    ap.add_argument("--workers", type=int, default=1, help="processes refining instances in parallel (0 = all cores)")
    ap.add_argument("--start-source", choices=["flow", "random", "knn", "structures"], default="flow",
                    help="v0.7 ablation with matched candidate counts: where the --samples candidates come from "
                         "(flow matching, uniform random designs, the next best training designs, or the best "
                         "training design of each of the best structures); twin prescreening is identical")
    a = ap.parse_args(argv)
    from openplasmofluid.parallel import default_workers
    workers = default_workers() if a.workers == 0 else a.workers

    # 1. candidate pool (main process, all threads)
    ctx = Context(a)
    if ctx.backend != "torch":
        raise SystemExit("the hybrid baseline needs PyTorch")
    torch.manual_seed(a.seed)
    t_gen = time.time()
    gen = []
    if a.start_source == "flow":
        from baselines.flow_matching.model_torch import FlowMatchingTorch
        cond = Conditions(ctx)
        model = FlowMatchingTorch(ctx, cond, a)
        for inst in ctx.inst:
            X = model.sample(cond.for_instance(ctx, inst, a.samples), ctx.rng)
            gen.append(decode_valid(ctx, X, inst.budget))
        del model
    else:
        for i, inst in enumerate(ctx.inst):
            rng = np.random.default_rng([a.seed, i, 99])
            if a.start_source == "random":
                cand = np.array([ctx.spec.sample(rng) for _ in range(a.samples)])
            elif a.start_source == "knn":                 # the next best training designs after the data starts
                idx = ctx.data_best(inst, a.data_starts + a.samples)[a.data_starts:]
                cand = ctx.D[idx]
            else:                                         # best design of each of the best structures
                cand = ctx.D[ctx.data_best_structures(inst, a.samples)]
            if inst.budget is not None:
                from tasks.pareto import total_fv_array
                cand = cand[total_fv_array(ctx.spec, cand) <= inst.budget * (1 + 1e-9)]
            gen.append(cand)
    gen_seconds = time.time() - t_gen
    print(f"candidates ({a.start_source}): {sum(len(g) for g in gen)} valid for {len(gen)} instances")

    # 2.-4. twin scoring and refinement (one thread per process)
    ctx, f = _setup(a, gen, 1)
    n = len(ctx.inst)
    if workers > 1 and n > 1:
        from openplasmofluid.parallel import single_thread_env
        train_transport_net()
        with single_thread_env(), safe_pool("spawn", min(workers, n), initializer=_winit,
                                                           initargs=(a, gen)) as p:
            res = p.map(solve_instance, range(n), chunksize=1)
    else:
        res = [solve_instance(i) for i in range(n)]
    print(f"differentiable-model evaluations: {sum(r[1] for r in res)} ({workers} workers)")
    ctx.save([r[0] for r in res], {"twin_evals": int(sum(r[1] for r in res)), "train_seconds": gen_seconds})


if __name__ == "__main__":
    main()
