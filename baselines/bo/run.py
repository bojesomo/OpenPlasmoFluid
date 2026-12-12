"""Bayesian optimisation on the exact forward model.

Per instance: a Gaussian process (Matern 5/2 with ARD, scikit-learn) on encoded designs,
expected improvement as acquisition, maximised over a pool of random designs plus
mutations of the incumbents (decoded and repaired, so every query is a valid design).
Warm start: the best training designs for the instance, which cost no forward calls.
T4 uses ParEGO: each iteration scalarises the two objectives with a random weight
(augmented Chebyshev). Every query is one exact forward call; forward_calls records them.

With BoTorch installed (--gp auto|botorch, the default when available): a SingleTaskGP
(Matern-5/2 ARD, standardised outputs) with analytic LogEI for T1-T3, and for T4 a two-output GP
(T_ePAR, absorbed power) with qLogEHVI (equivalent to the spec's qLogNEHVI for noise-free
simulations and one query at a time), so no scalarisation is needed. --gp sklearn keeps the scikit-learn GP-EI/ParEGO path.

Supports T1-T4 on all families. Default budget: 20 forward calls per instance.

  python -m baselines.bo.run --task tasks/F1_T2X.npz --train "data/F1/train_*.npz" --budget 20 --out runs/bo_F1_T2X.npz
"""
from __future__ import annotations

from openplasmofluid.parallel import safe_pool
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from baselines.common.core import Context, base_parser, decode_valid
from baselines.common.physics_loop import Evaluated, final_selection, warm_start


def scalar(ctx, inst, T, M, alpha, norm_e, norm_w):
    if inst.task != "T4":
        return inst.value(T, M)
    e = M[:, inst.ie] / norm_e
    w = M[:, inst.iw] / norm_w
    return np.minimum(alpha * e, (1 - alpha) * w) + 0.05 * (alpha * e + (1 - alpha) * w)


def expected_improvement(gp, X, best, xi=0.01):
    mu, sd = gp.predict(X, return_std=True)
    sd = np.maximum(sd, 1e-9)
    z = (mu - best - xi) / sd
    return (mu - best - xi) * norm.cdf(z) + sd * norm.pdf(z)


def candidate_pool(ctx, inst, ev, rand_pool, n, scalar_fn):
    """Half random valid designs, half mutations of the five best evaluated so far."""
    raw, T, M = ev.arrays()
    if inst.task == "T4":   # incumbents: the evaluated designs on the current Pareto front
        from tasks.pareto import front_mask
        top = ctx.enc.encode(raw[front_mask(M[:, inst.ie], M[:, inst.iw])])
    else:
        top = ctx.enc.encode(raw[np.argsort(-scalar_fn(T, M))[:5]])
    mut = np.clip(top[ctx.rng.integers(len(top), size=n)] + ctx.rng.normal(0, 0.05, (n, ctx.enc.dim)), 0, 1)
    return np.vstack([rand_pool[ctx.rng.permutation(len(rand_pool))[:n // 2]], decode_valid(ctx, mut, inst.budget)])


def _gp(X, Y, state, refit_every):
    """SingleTaskGP; kernel and noise hyperparameters are refitted every refit_every calls
    and reused in between (fitting dominates the cost of one BO step)."""
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood
    gp = SingleTaskGP(X, Y, outcome_transform=Standardize(m=Y.shape[1]))
    n = state.get("n", 0)
    if n % refit_every == 0 or "covar" not in state:
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        state["covar"] = {k: v.clone() for k, v in gp.covar_module.state_dict().items()}
        state["lik"] = {k: v.clone() for k, v in gp.likelihood.state_dict().items()}
    else:
        gp.covar_module.load_state_dict(state["covar"])
        gp.likelihood.load_state_dict(state["lik"])
    state["n"] = n + 1
    gp.eval()
    return gp


def botorch_pick(ctx, inst, ev, cand, norm_e, norm_w, seed=0, state=None, refit_every=5):
    """Index of the candidate maximising LogEI (T1-T3) or qLogEHVI (T4)."""
    import torch
    torch.manual_seed(seed)
    state = {} if state is None else state
    raw, T, M = ev.arrays()
    X = torch.tensor(ctx.enc.encode(raw), dtype=torch.float64)
    C = torch.tensor(ctx.enc.encode(cand), dtype=torch.float64)[:, None, :]
    if inst.task == "T4":
        # q = 1 candidates from a discrete pool and noise-free simulations: qLogEHVI over the
        # observed front is the same criterion as qLogNEHVI here and much cheaper to evaluate
        from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
        from botorch.sampling import SobolQMCNormalSampler
        from botorch.utils.multi_objective.box_decompositions import FastNondominatedPartitioning
        Y = torch.tensor(np.stack([M[:, inst.ie] / norm_e, M[:, inst.iw] / norm_w], 1), dtype=torch.float64)
        gp = _gp(X, Y, state, refit_every)
        ref = torch.zeros(2, dtype=torch.float64)
        acq = qLogExpectedHypervolumeImprovement(gp, ref_point=ref, partitioning=FastNondominatedPartitioning(ref, Y),
                                                 sampler=SobolQMCNormalSampler(torch.Size([64])))
    else:
        from botorch.acquisition.analytic import LogExpectedImprovement   # exact for one query at a time
        Y = torch.tensor(inst.value(T, M), dtype=torch.float64)[:, None]
        gp = _gp(X, Y, state, refit_every)
        acq = LogExpectedImprovement(gp, best_f=Y.max())
    with torch.no_grad():
        vals = torch.cat([acq(C[s:s + 512]) for s in range(0, len(C), 512)])
    return int(torch.argmax(vals))


_G = {}


def _setup(a):
    from openplasmofluid.parallel import limit_threads
    limit_threads(1)
    ctx = Context(a)
    use_botorch = a.gp == "botorch"
    if a.gp == "auto":
        try:
            import botorch  # noqa: F401
            use_botorch = True
        except ImportError:
            use_botorch = False
    ctx.backend = "botorch" if use_botorch else "sklearn"
    ctx.device = None
    warnings.filterwarnings("ignore")
    _G.update(ctx=ctx, a=a, use_botorch=use_botorch,
              norm_e=max(ctx.e.max(), 1e-6), norm_w=max(ctx.w.max(), 1e-6))
    return ctx


def solve_instance(i):
    """BO for instance i with its own RNG stream (seed, i): results do not depend on how
    instances are spread over worker processes. Returns (proposals, exact calls)."""
    ctx, a, use_botorch = _G["ctx"], _G["a"], _G["use_botorch"]
    norm_e, norm_w = _G["norm_e"], _G["norm_w"]
    ctx.rng = np.random.default_rng([a.seed, i])
    calls0 = ctx.forward_calls
    inst = ctx.inst[i]
    ev = Evaluated(ctx)
    warm_start(ctx, inst, ev, a.n_init)
    if inst.task == "T4":
        for al in (0.0, 1.0):
            warm_start(ctx, inst, ev, 2, al)
    rand_pool = decode_valid(ctx, ctx.enc.encode(np.array([ctx.spec.sample(ctx.rng) for _ in range(a.pool)])),
                             inst.budget)
    gp_state = {}
    for it in range(a.budget):
        if use_botorch:
            cand = candidate_pool(ctx, inst, ev, rand_pool, a.pool, scalar_fn=lambda T, M: inst.value(T, M))
            ev.evaluate(cand[botorch_pick(ctx, inst, ev, cand, norm_e, norm_w, seed=a.seed + it,
                                          state=gp_state, refit_every=a.refit_every)])
            continue
        alpha = ctx.rng.random() if inst.task == "T4" else 0.5
        raw, T, M = ev.arrays()
        y = scalar(ctx, inst, T, M, alpha, norm_e, norm_w)
        X = ctx.enc.encode(raw)
        kern = ConstantKernel(1.0) * Matern(np.ones(ctx.enc.dim), (1e-2, 1e2), nu=2.5) + WhiteKernel(1e-4, (1e-8, 1e-1))
        gp = GaussianProcessRegressor(kern, normalize_y=True, random_state=it).fit(X, y)
        top = X[np.argsort(-y)[:5]]
        mut = np.clip(top[ctx.rng.integers(len(top), size=a.pool)]
                      + ctx.rng.normal(0, 0.05, (a.pool, ctx.enc.dim)), 0, 1)
        cand = np.vstack([rand_pool[ctx.rng.permutation(len(rand_pool))[:a.pool // 2]],
                          decode_valid(ctx, mut, inst.budget)])
        ei = expected_improvement(gp, ctx.enc.encode(cand), y.max())
        ev.evaluate(cand[int(np.argmax(ei))])
    return final_selection(ctx, inst, ev, a.M), ctx.forward_calls - calls0


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--budget", type=int, default=20, help="exact forward calls per instance")
    ap.add_argument("--n-init", type=int, default=8, help="warm-start designs from the data")
    ap.add_argument("--pool", type=int, default=1500, help="acquisition candidates per iteration")
    ap.add_argument("--gp", choices=["auto", "botorch", "sklearn"], default="auto")
    ap.add_argument("--refit-every", type=int, default=5, help="BoTorch: refit GP hyperparameters every k steps")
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
