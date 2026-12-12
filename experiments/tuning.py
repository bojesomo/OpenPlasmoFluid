"""Hyperparameter tuning study: the same budget for every tunable method, selected on validation
targets that never enter the test tasks, then scored on the test tasks next to the defaults.

Protocol (per family listed under `tuning:` in the experiment configuration):
  1. a validation shard is generated with its own seed (split "val"), and validation T1/T2X
     tasks are built from it, with the family's training shards as the data for T2X;
  2. for each method, `configs` configurations are evaluated on the validation tasks: the
     default first, the rest drawn without replacement from the method's search space (SPACES);
  3. the configuration with the best mean rank over the validation tasks is selected
     (T1: re-simulation MAE of the best of M; T2X: median best margin);
  4. the selected configuration is run on the test tasks (method name "<method>@tuned") with
     the test seeds; if the default wins, the default rows are reused.
Methods without hyperparameters (k-NN) and the simulation-budgeted methods (BO, FD L-BFGS-B,
whose budget is part of the task definition) are not tuned.

Outputs, under <out>/tuning/: configs.json, leaderboard.jsonl (validation scores), best.json;
test-task rows go to the main leaderboard with grid "tuning".
"""
from __future__ import annotations

import itertools
import json

import numpy as np

# Search spaces. Every value list contains the default (marked by DEFAULTS below).
SPACES = {
    "gbt_search": {"--learning-rate": [0.03, 0.05, 0.08, 0.15], "--max-iter": [150, 300, 600],
                   "--max-leaf-nodes": [15, 31, 63]},
    "mlp_surrogate": {"--sur-width": [128, 256, 512], "--sur-depth": [2, 3, 4], "--sur-lr": [3e-4, 1e-3, 3e-3],
                      "--sur-wd": [0.0, 1e-5, 1e-4], "--search-lr": [0.02, 0.05, 0.1], "--steps": [100, 200, 400]},
    "tandem": {"--sur-width": [128, 256, 512], "--sur-depth": [2, 3, 4], "--sur-lr": [3e-4, 1e-3, 3e-3],
               "--inv-width": [128, 256, 512], "--inv-depth": [2, 3], "--inv-lr": [3e-4, 1e-3, 3e-3],
               "--tandem-epochs": [100, 150, 300]},
    "mdn": {"--gen-width": [128, 256, 512], "--gen-depth": [2, 3], "--gen-lr": [3e-4, 1e-3, 3e-3],
            "--components": [4, 8, 16], "--gen-epochs": [100, 200, 400]},
    "cvae": {"--gen-width": [128, 256, 512], "--gen-depth": [2, 3], "--gen-lr": [3e-4, 1e-3, 3e-3],
             "--zdim": [4, 8, 16], "--beta": [0.01, 0.05, 0.2], "--gen-epochs": [100, 200, 400]},
    "flow_matching": {"--gen-width": [128, 256, 512], "--gen-depth": [2, 3, 4], "--gen-lr": [3e-4, 1e-3, 3e-3],
                      "--euler-steps": [16, 32, 64], "--gen-epochs": [100, 200, 400]},
    "physics_torch": {"--lr": [0.005, 0.01, 0.02, 0.05, 0.1], "--starts": [3, 4, 5]},
    # v0.7: the hybrid is tuned too
    "hybrid": {"--lr": [0.01, 0.02, 0.05], "--samples": [128, 256, 512], "--starts": [4, 5, 8],
               "--steps": [50, 100]},
}
DEFAULTS = {
    "gbt_search": {"--learning-rate": 0.08, "--max-iter": 300, "--max-leaf-nodes": 31},
    "mlp_surrogate": {"--sur-width": 256, "--sur-depth": 3, "--sur-lr": 1e-3, "--sur-wd": 0.0, "--search-lr": 0.05,
                      "--steps": 200},
    "tandem": {"--sur-width": 256, "--sur-depth": 3, "--sur-lr": 1e-3, "--inv-width": 256, "--inv-depth": 2,
               "--inv-lr": 1e-3, "--tandem-epochs": 150},
    "mdn": {"--gen-width": 256, "--gen-depth": 2, "--gen-lr": 1e-3, "--components": 8, "--gen-epochs": 200},
    "cvae": {"--gen-width": 256, "--gen-depth": 2, "--gen-lr": 1e-3, "--zdim": 8, "--beta": 0.05, "--gen-epochs": 200},
    "flow_matching": {"--gen-width": 256, "--gen-depth": 3, "--gen-lr": 1e-3, "--euler-steps": 32, "--gen-epochs": 200},
    "physics_torch": {"--lr": 0.02, "--starts": 4},
    "hybrid": {"--lr": 0.02, "--samples": 256, "--starts": 5, "--steps": 50},
}
KEYS = {"T1": ("resim_MAE_bestM", False), "T2X": ("best_margin_median", True)}


def sample_configs(method, k, seed):
    """Default first, then k-1 distinct random configurations from the search space."""
    space, default = SPACES[method], DEFAULTS[method]
    for f, v in default.items():
        assert v in space[f], (method, f)
    names = list(space)
    grid = list(itertools.product(*(space[f] for f in names)))
    rng = np.random.default_rng([seed, sum(map(ord, method))])
    dflt = tuple(default[f] for f in names)
    others = [c for c in grid if c != dflt]
    pick = [others[i] for i in rng.permutation(len(others))[:max(0, k - 1)]]
    return [dict(zip(names, c)) for c in [dflt, *pick]]


def flags(cfg):
    return [str(x) for kv in cfg.items() for x in kv]


def select(rows, configs):
    """Mean rank over validation tasks; ties go to the lower configuration index (the default)."""
    tasks = sorted({r["task"] for r in rows})
    ranks = np.zeros(len(configs))
    for T in tasks:
        key, higher = KEYS[T]
        v = np.full(len(configs), np.nan)
        for r in rows:
            if r["task"] == T:
                x = r.get(key)
                v[r["config"]] = x if x is not None and np.isfinite(x) else np.nan
        worst = -np.inf if higher else np.inf
        v = np.where(np.isfinite(v), v, worst)
        order = np.argsort(-v if higher else v, kind="stable")
        r_ = np.empty(len(configs))
        r_[order] = np.arange(len(configs))
        ranks += r_
    return int(np.argmin(ranks)), (ranks / max(1, len(tasks))).tolist()


def selection_stability(root, F, m, n_cfg, tasks, B=1000, seed=0):
    """v0.7: how often each configuration would be selected when the validation targets
    are resampled with replacement (bootstrap of the per-target scores). Returns selection frequencies."""
    per = {}
    for T in tasks:
        arrs = []
        for i in range(n_cfg):
            f = root / "runs" / f"{F}_{T}_{m}_c{i}.inst.npz"
            if not f.exists():
                return None
            arrs.append(np.load(f)["score"])
        per[T] = np.array(arrs)                         # (n_cfg, n_targets)
    rng = np.random.default_rng(seed)
    counts = np.zeros(n_cfg)
    for _ in range(B):
        ranks = np.zeros(n_cfg)
        for T, A in per.items():
            idx = rng.integers(0, A.shape[1], A.shape[1])
            key, higher = KEYS[T]
            v = np.nanmedian(A[:, idx], 1) if higher else np.nanmean(A[:, idx], 1)
            v = np.where(np.isfinite(v), v, -np.inf if higher else np.inf)
            order = np.argsort(-v if higher else v, kind="stable")
            r_ = np.empty(n_cfg)
            r_[order] = np.arange(n_cfg)
            ranks += r_
        counts[int(np.argmin(ranks))] += 1
    return (counts / B).tolist()


def run_tuning(e, dry=False):
    """e: experiments.run.Exp."""
    from experiments.run import sh
    tc = e.cfg.get("tuning")
    if not tc:
        e.say("no tuning section in the configuration")
        return
    root = e.out / "tuning"
    (root / "runs").mkdir(parents=True, exist_ok=True)
    (root / "tasks").mkdir(parents=True, exist_ok=True)
    k, seed = int(tc.get("configs", 6)), int(tc.get("seed", 0))
    methods = [m for m in tc["methods"] if m in SPACES]
    cfgs = {m: sample_configs(m, k, seed) for m in methods}
    (root / "configs.json").write_text(json.dumps(cfgs, indent=1))
    lb = root / "leaderboard.jsonl"
    done = {json.loads(x)["run_id"] for x in lb.read_text().splitlines() if x.strip()} if lb.exists() else set()

    for F in tc["families"]:
        # 1. validation shard and tasks
        v = tc["val"]
        vp = e.out / "data" / F / f"val_{v['seed']:03d}.npz"
        if not vp.exists() and not dry:
            dt, _ = sh("generate.run", "--config", f"generate/configs/{F}.yaml", "--split", "val", "--seed", v["seed"],
                       "--n", v["n"], "--workers", e.w, "--out", vp, log=e.log)
            e.say(f"tuning: validation data {F}: {v['n']} designs, {dt:.0f} s")
        for T, t in tc["tasks"].items():
            p = root / "tasks" / f"{F}_{T}.npz"
            if not p.exists() and not dry:
                sh("tasks.build", "--task", T, "--test", vp, "--train", e.train_glob(F), "--n", t["n"],
                   "--name", T, "--out", p, log=e.log)
                e.say(f"tuning: validation task {F} {T}")
        # 2. validation runs
        todo = [(T, m, i) for m in methods for i in range(len(cfgs[m])) for T in tc["tasks"]
                if f"{F}_{T}_{m}_c{i}" not in done]
        e.say(f"tuning {F}: {len(todo)} validation runs to do")
        if dry:
            continue
        for j, (T, m, i) in enumerate(todo):
            rid = f"{F}_{T}_{m}_c{i}"
            prop, task = root / "runs" / f"{rid}.npz", root / "tasks" / f"{F}_{T}.npz"
            base = e.cfg["methods"].get(m, [])
            base = base.get("args", []) if isinstance(base, dict) else base
            M = tc["tasks"][T].get("M", e.cfg["tasks"][T]["M"])
            try:
                t_run, _ = sh(f"baselines.{m}.run", "--task", task, "--train", e.train_glob(F), "--M", M,
                              "--seed", seed, "--out", prop, *base, *flags(cfgs[m][i]), log=e.log)
                tmp = root / "runs" / f"{rid}.lb.json"
                t_eval, _ = sh("evaluate.run", "--task", task, "--proposals", prop, "--name", m, "--workers", e.w,
                               "--leaderboard", tmp, "--per-instance", root / "runs" / f"{rid}.inst.npz", log=e.log)
            except RuntimeError:
                e.say(f"tuning [{j + 1}/{len(todo)}] {rid}: FAILED (see run.log)")
                continue
            row = json.loads(tmp.read_text())[-1]
            tmp.unlink()
            row.update(run_id=rid, family=F, task=T, method=m, config=i, method_seconds=round(t_run, 1),
                       eval_seconds=round(t_eval, 1))
            with open(lb, "a") as f:
                f.write(json.dumps(row) + "\n")
            e.say(f"tuning [{j + 1}/{len(todo)}] {rid}: {t_run:.0f} s")

    if dry:
        return
    # 3. selection
    rows = [json.loads(x) for x in lb.read_text().splitlines() if x.strip()] if lb.exists() else []
    best = {}
    for F in tc["families"]:
        for m in methods:
            rr = [r for r in rows if r["family"] == F and r["method"] == m]
            if {(r["task"], r["config"]) for r in rr} != {(T, i) for T in tc["tasks"] for i in range(len(cfgs[m]))}:
                continue                                   # incomplete: select later
            i, mean_rank = select(rr, cfgs[m])
            best[f"{F}:{m}"] = dict(family=F, method=m, config=i, args=cfgs[m][i], mean_rank=mean_rank,
                                    selection_frequency=selection_stability(root, F, m, len(cfgs[m]), list(tc["tasks"])),
                                    tuning_seconds=float(sum(r.get("method_seconds", 0) + r.get("eval_seconds", 0)
                                                             for r in rr)))
    (root / "best.json").write_text(json.dumps(best, indent=1))

    # 4. tuned configurations on the test tasks
    done_main = e.done_ids()
    for b in best.values():
        if b["config"] == 0:
            continue                                       # the default won: its rows already exist
        F, m = b["family"], b["method"]
        for T, s in itertools.product(tc["tasks"], tc.get("test_seeds", [0])):
            name = f"{m}@tuned"
            rid = f"{F}_{T}_{name}_s{s}"
            if rid in done_main:
                continue
            prop = e.out / "runs" / f"{rid}.npz"
            base = e.cfg["methods"].get(m, [])
            base = base.get("args", []) if isinstance(base, dict) else base
            try:
                t_run, _ = sh(f"baselines.{m}.run", "--task", e.task_path(F, T), "--train", e.train_glob(F),
                              "--M", e.cfg["tasks"][T]["M"], "--seed", s, "--out", prop, *base, *flags(b["args"]),
                              log=e.log)
                tmp = e.out / "runs" / f"{rid}.lb.json"
                t_eval, _ = sh("evaluate.run", "--task", e.task_path(F, T), "--proposals", prop, "--name", name,
                               "--workers", e.w, "--leaderboard", tmp, "--per-instance",
                               e.out / "runs" / f"{rid}.inst.npz", log=e.log)
            except RuntimeError:
                e.say(f"tuning test {rid}: FAILED (see run.log)")
                continue
            row = json.loads(tmp.read_text())[-1]
            tmp.unlink()
            row.update(run_id=rid, grid="tuning", seed=s, method_seconds=round(t_run, 1), eval_seconds=round(t_eval, 1))
            with open(e.out / "leaderboard.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            e.say(f"tuning test {rid}: {t_run:.0f} s + eval {t_eval:.0f} s")
