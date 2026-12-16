"""Differentiable-physics inverse design (PyTorch autodiff through the forward model).

Gradient ascent on the task objective computed by openplasmofluid.diff.DiffForward:
exact, differentiable stages 1, 2 and 4 (Mie / BHCOAT / Kuwata spheroids, Drude and size-dependent
damping, log-normal quadrature, AM1.5G band integrals) and a learned pointwise stage 3
(TransportNet, trained once on adding-doubling labels and cached; spectrum error ~5e-4).

Per instance: starts from the best training designs (per trade-off weight for T4) plus
random designs; categorical choices stay fixed per start, continuous parameters move by
Adam on autodiff gradients; after every step the design is projected back onto the
valid set (the decoder's repair: bounds, carrier-density ranges, plate thickness,
loading cap or task budget). All visited designs are ranked by the differentiable model.
--verify K re-ranks the top K with the exact reference model (K forward calls each).

  python -m baselines.physics_torch.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --out runs/phys_F1_T1.npz
"""
from __future__ import annotations

from openplasmofluid.parallel import safe_pool
import numpy as np
import torch

from baselines.common.core import Context, base_parser, exact_eval
from openplasmofluid.diff import DiffForward, train_transport_net

F64 = torch.float64


def project(ctx, raw, u, budget):
    """Clip u to [0, 1], write it into the design, repair; returns (raw, u) of a valid design."""
    X = ctx.enc.encode(raw)
    X[0, ctx.enc.cont_positions()] = np.clip(u, 0.0, 1.0)
    r, ok = ctx.enc.decode(X, budget=budget)
    return (r[0], ctx.enc.encode(r)[0, ctx.enc.cont_positions()]) if ok[0] else (raw, None)


def climb(ctx, f, inst, raw, alpha, steps, lr, cap):
    """Adam ascent from one start; returns [(value, raw)] for every visited valid design."""
    u = torch.tensor(f.u_of(raw), dtype=F64, requires_grad=True)
    opt = torch.optim.Adam([u], lr=lr)
    seen = []
    if steps == 0:                                          # ablation: score the start only
        with torch.no_grad():
            T, M, fv = f(raw, u)
        v = inst.value(T.numpy()[None], M.numpy()[None], alpha)
        v = v[0] if isinstance(v, tuple) else v
        return [(float(np.ravel(v)[0]), raw.copy())]
    for _ in range(steps):
        T, M, fv = f(raw, u)
        Tn, Mn = T.detach().numpy()[None], M.detach().numpy()[None]
        v, dT, dM = inst.value(Tn, Mn, alpha, grad=True)
        seen.append((float(v[0]), raw.copy()))
        if not np.all(np.isfinite(dT)) or not np.all(np.isfinite(dM)):
            break
        opt.zero_grad()
        # ascend v: backprop -dv/dT and -dv/dM, plus a penalty above the loading cap
        surrogate_loss = -(torch.as_tensor(dT[0]) * T).sum() - (torch.as_tensor(dM[0]) * M).sum() \
            + 10.0 * torch.relu(fv / cap - 1.0)
        surrogate_loss.backward()
        if u.grad is None or not torch.isfinite(u.grad).all():
            break
        opt.step()
        new_raw, new_u = project(ctx, raw, u.detach().numpy(), inst.budget)
        if new_u is None:
            break
        raw = new_raw
        with torch.no_grad():
            u.copy_(torch.as_tensor(new_u))
    return seen


_G = {}


def _setup(a, threads):
    from openplasmofluid.parallel import limit_threads
    limit_threads(threads)
    ctx = Context(a)
    f = DiffForward(ctx.spec, ctx.keys, n_nodes=int(ctx.meta.get("n_nodes", 9)), solar=ctx.meta["solar"],
                    transport=a.transport, transport_net=None if a.transport == "ad" else train_transport_net())
    _G.update(ctx=ctx, f=f, a=a)
    return ctx, f


def solve_instance(i):
    """Proposals for instance i. Random starts use their own RNG stream (seed, i), so the
    result does not depend on how instances are spread over workers."""
    ctx, f, a = _G["ctx"], _G["f"], _G["a"]
    inst = ctx.inst[i]
    rng = np.random.default_rng([a.seed, i])
    calls0 = ctx.forward_calls
    cap = min(inst.budget, ctx.spec.max_total_fv) if inst.budget is not None else ctx.spec.max_total_fv
    alphas = ctx.alphas(a.M) if inst.task == "T4" else [0.5]
    visited, evals = [], 0                                  # (alpha, value, raw)
    for al in alphas:
        if a.start_mode == "structures":           # v0.7: one start per distinct categorical structure
            starts = [ctx.D[j] for j in ctx.data_best_structures(inst, a.starts, al)]
        else:
            starts = [ctx.D[j] for j in ctx.data_best(inst, a.starts, al)]
        starts += [ctx.spec.sample(rng) for _ in range(a.random_starts)]
        for raw in starts:
            raw, _ = project(ctx, raw, ctx.enc.encode(raw)[0, ctx.enc.cont_positions()], inst.budget)
            for v, r in climb(ctx, f, inst, raw, al, a.steps, a.lr, cap):
                visited.append((al, v, r))
                evals += 1
    return pick(ctx, inst, visited, alphas, a), evals, ctx.forward_calls - calls0


def _winit(a):
    _setup(a, 1)


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--starts", type=int, default=4, help="data-best starts per instance (per weight in T4)")
    ap.add_argument("--random-starts", type=int, default=1)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--transport", choices=["net", "ad"], default="net",
                    help="stage 3 of the twin: TransportNet (default) or exact differentiable adding-doubling")
    ap.add_argument("--verify", type=int, default=0, help="re-rank the top K with the exact model")
    ap.add_argument("--start-mode", choices=["data", "structures"], default="data",
                    help="data: the best training designs; structures: the best design of each of the --starts best "
                         "categorical structures (multistart over enumerated structures, v0.7)")
    ap.add_argument("--workers", type=int, default=1,
                    help="processes solving instances in parallel, one thread each (0 = all cores)")
    a = ap.parse_args(argv)
    from openplasmofluid.parallel import default_workers
    workers = default_workers() if a.workers == 0 else a.workers
    # one design's autodiff graph is made of small tensors: one thread per process is fastest
    ctx, f = _setup(a, 1)
    n = len(ctx.inst)
    if workers > 1 and n > 1:
        from openplasmofluid.parallel import single_thread_env
        train_transport_net()                                    # make sure the cache exists before spawning
        with single_thread_env(), safe_pool("spawn", min(workers, n), initializer=_winit, initargs=(a,)) as p:
            res = p.map(solve_instance, range(n), chunksize=1)
    else:
        res = [solve_instance(i) for i in range(n)]
    props = [r[0] for r in res]
    ctx.forward_calls += sum(r[2] for r in res)
    print(f"differentiable-model evaluations: {sum(r[1] for r in res)} ({workers} workers)")
    ctx.save(props, {"twin_evals": int(sum(r[1] for r in res))})


def pick(ctx, inst, visited, alphas, a):
    M = a.M
    out = []
    for al in (alphas if inst.task == "T4" else [None]):
        pool = [(v, r) for (b, v, r) in visited if al is None or b == al]
        pool.sort(key=lambda x: -x[0])
        if a.verify:
            top = [r for _, r in pool[:a.verify]]
            T, Mx = exact_eval(ctx, np.array(top))
            vv = inst.value(T, Mx, al if al is not None else 0.5)
            pool = [(vv[i], top[i]) for i in np.argsort(-vv)] + pool[a.verify:]
        chosen = []
        for v, r in pool:
            n = ctx.spec.normalise(r)[0]
            if all(np.linalg.norm(n - ctx.spec.normalise(c)[0]) > 1e-3 for c in chosen):
                chosen.append(r)
            if len(chosen) == (1 if al is not None else M):
                break
        while len(chosen) < (1 if al is not None else M):
            chosen.append(chosen[-1])
        out.extend(chosen)
    return np.array(out)


if __name__ == "__main__":
    main()
