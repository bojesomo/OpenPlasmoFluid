"""Paired significance tests between the best and the second-best method of a table.

For T1-type tasks (T1, T1N, T1P) the paired quantity is the best-of-M re-simulation MAE of each
target; for T2X it is the best signed margin of each target. Each method's per-target score is
averaged over the seeds both methods ran, and the two methods are compared with a two-sided
Wilcoxon signed-rank test over targets. p-values are Holm-adjusted over all comparisons in the
report; a 95% bootstrap interval (over targets) is given for the median paired difference.

Per-target scores come from runs/<run_id>.inst.npz, written by the experiment runner since
v0.6.2. For runs from earlier versions the file is created here, once, by re-scoring the saved
proposals (only the runs that enter a comparison are re-scored).
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np

T1_LIKE = ("T1", "T1N", "T1P")
WORST_MAE = 1.0          # spectra lie in [0, 1]: an invalid proposal set scores the worst possible MAE


def per_instance(out, rid, family, task, workers=4):
    out = Path(out)
    f = out / "runs" / f"{rid}.inst.npz"
    if not f.exists():
        prop = out / "runs" / f"{rid}.npz"
        tpath = out / "tasks" / f"{family}_{task}.npz"
        if not (prop.exists() and tpath.exists()):
            return None
        from evaluate.run import main as evaluate
        tmp = out / "runs" / f"{rid}.stats_tmp.json"
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate(["--task", str(tpath), "--proposals", str(prop), "--workers", str(workers),
                      "--leaderboard", str(tmp), "--per-instance", str(f)])
        tmp.unlink(missing_ok=True)
    return np.load(f)["score"].astype(float)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def compare(out, rows, family, task, winner, runner_up, workers=4, n_boot=10_000):
    """Paired test of two methods on one (family, task). Returns a dict or None."""
    seeds = sorted({r["seed"] for r in rows if r["family"] == family and r["task"] == task and r["method"] == winner}
                   & {r["seed"] for r in rows if r["family"] == family and r["task"] == task
                      and r["method"] == runner_up})
    if not seeds:
        return None
    rid = {(r["method"], r["seed"]): r["run_id"] for r in rows
           if r["family"] == family and r["task"] == task and "run_id" in r}
    sc = {}
    for m in (winner, runner_up):
        xs = [per_instance(out, rid[(m, s)], family, task, workers) for s in seeds if (m, s) in rid]
        if not xs or any(x is None for x in xs):
            return None
        X = np.stack(xs)
        if task in T1_LIKE:
            X = np.where(np.isfinite(X), np.minimum(X, WORST_MAE), WORST_MAE)
        sc[m] = X
    if task not in T1_LIKE:                      # margins: -inf (no valid proposal) -> worst finite margin
        lo = min(np.min(x[np.isfinite(x)]) for x in sc.values() if np.isfinite(x).any())
        sc = {m: np.where(np.isfinite(x), x, lo) for m, x in sc.items()}
    a, b = sc[winner].mean(0), sc[runner_up].mean(0)
    sign = -1.0 if task in T1_LIKE else 1.0      # positive difference = winner better
    diff = sign * (a - b)
    from scipy.stats import wilcoxon
    p = 1.0 if np.allclose(diff, 0) else float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
    rng = np.random.default_rng(0)
    boot = np.median(diff[rng.integers(0, len(diff), (n_boot, len(diff)))], axis=1)
    return dict(family=family, task=task, winner=winner, runner_up=runner_up, seeds=seeds, n=int(len(diff)),
                median_diff=float(np.median(diff)), ci_lo=float(np.quantile(boot, 0.025)),
                ci_hi=float(np.quantile(boot, 0.975)), share_better=float(np.mean(diff > 0)), p=p)


def run_tests(out, rows, plan, workers=4, alpha=0.05):
    """plan: list of (family, task, winner, runner_up). Returns results with Holm-adjusted p."""
    res = [r for r in (compare(out, rows, *x, workers=workers) for x in plan) if r is not None]
    if res:
        for r, q in zip(res, holm([r["p"] for r in res])):
            r["p_holm"] = float(q)
            r["significant"] = bool(q < alpha)
    return res
