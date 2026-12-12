"""Run a benchmark experiment configuration end to end, resumably.

  python -m experiments.run --config experiments/configs/benchmark.yaml            # everything
  python -m experiments.run --config ... --stage data|tasks|runs|validation|stats   # one stage
  python -m experiments.run --config ... --stage runs --grid main --dry-run          # list runs

Layout under the config's `out` directory:
  data/<F>/{train,test}_<seed>.npz        dataset shards
  tasks/<F>_<T>.npz                       task files
  runs/<F>_<T>_<method>_s<seed>[_n<size>].npz   proposals
  leaderboard.jsonl                       one scored row per run (with wall time)
  validation.json, stats.json             forward-model checks and dataset statistics

Every stage skips work that is already done, so an interrupted run continues where it
stopped. Tables and figures: python -m experiments.report --config ...
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

PY = sys.executable


SH_TIMEOUT_S = None          # set from the config (run_timeout_h); None = no limit
_CHILDREN = set()            # process groups of running steps, killed if the runner stops


def _die_with_parent():
    """In the child: ask Linux to kill this process when the runner dies, however it dies."""
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001  (not Linux)
        pass


def _kill_children(*_):
    import os
    import signal
    for pgid in list(_CHILDREN):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    _CHILDREN.clear()


def _install_cleanup():
    """When the runner is stopped (kill, Ctrl-C, pkill), stop the step it was running and that step's
    worker processes too; otherwise they keep computing as orphans and slow down every later run."""
    import atexit
    import signal
    atexit.register(_kill_children)

    def handler(sig, frame):
        _kill_children()
        raise SystemExit(128 + sig)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def sh(*args, log=None, timeout=None):
    """Run `python -m <args>` in its own process group. On timeout the whole group (the module and its
    worker processes) is killed and RuntimeError is raised, so one stuck step cannot stall a study."""
    import os
    import signal
    t0 = time.time()
    timeout = timeout if timeout is not None else SH_TIMEOUT_S
    p = subprocess.Popen([PY, "-m", *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True, preexec_fn=_die_with_parent)
    _CHILDREN.add(p.pid)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = p.communicate()
        err = (err or "") + f"\nTIMEOUT: killed after {timeout:.0f} s (run_timeout_h in the config)"
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)       # leftover workers of a finished step, if any
        except (ProcessLookupError, PermissionError):
            pass
        _CHILDREN.discard(p.pid)
    r = subprocess.CompletedProcess(p.args, p.returncode if p.returncode is not None else -9, out, err)
    if r.returncode != 0:
        msg = f"FAILED: {' '.join(map(str, args))}\n{r.stderr[-3000:]}"
        if log:
            log.write(msg + "\n")
            log.flush()
        raise RuntimeError(msg)
    return time.time() - t0, r.stdout


def grid_runs(cfg, only=None):
    for gname, g in cfg["grids"].items():
        if only and gname != only:
            continue
        for F, T, m, s, n in itertools.product(g["families"], g["tasks"], g["methods"], g["seeds"],
                                               g.get("train_sizes", [None])):
            yield dict(grid=gname, family=F, task=T, method=m, seed=s, train_size_req=n)


def grids_of_runs(cfg):
    """run_id -> list of every grid that contains the run."""
    out = {}
    for r in grid_runs(cfg):
        out.setdefault(Exp.run_id(r), []).append(r["grid"])
    return out


def unique_rows(rows, cfg):
    """Leaderboard rows with one row per run_id (the last one written) and r["grids"] = all grids that
    contain the run; earlier runners could run a run once per grid that listed it."""
    by_id = {}
    for r in rows:
        by_id[r["run_id"]] = r
    g = grids_of_runs(cfg)
    out = []
    for rid, r in by_id.items():
        r = dict(r)
        r["grids"] = g.get(rid, [r.get("grid")])
        out.append(r)
    return out


class Exp:
    def __init__(self, cfg_path):
        self.cfg = yaml.safe_load(Path(cfg_path).read_text())
        self.out = Path(self.cfg["out"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = open(self.out / "run.log", "a")
        self.w = str(self.cfg.get("workers", 2))
        global SH_TIMEOUT_S
        if self.cfg.get("run_timeout_h"):
            SH_TIMEOUT_S = float(self.cfg["run_timeout_h"]) * 3600

    def say(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.log.write(line + "\n")
        self.log.flush()

    # ------------------------------------------------------------- data
    def data(self):
        for F in self.cfg["families"]:
            for split in [x for x in ("train", "test", "holdout") if x in self.cfg["data"]]:
                d = self.cfg["data"][split]
                for s in d["seeds"]:
                    p = self.out / "data" / F / f"{split}_{s:03d}.npz"
                    if p.exists():
                        continue
                    p.parent.mkdir(parents=True, exist_ok=True)
                    dt, _ = sh("generate.run", "--config", f"generate/configs/{F}.yaml",
                               "--split", "test" if split == "holdout" else split,
                               "--seed", s, "--n", d["n"], "--workers", self.w, "--out", p, log=self.log)
                    self.say(f"data {F} {split} seed {s}: {d['n']} designs, {dt:.0f} s")

    def train_glob(self, F):
        return str(self.out / "data" / F / "train_*.npz")

    def test_glob(self, F):
        return str(self.out / "data" / F / "test_*.npz")

    # ------------------------------------------------------------ tasks
    def task_path(self, F, T):
        return self.out / "tasks" / f"{F}_{T}.npz"

    def tasks(self):
        for F, (T, tc) in itertools.product(self.cfg["families"], self.cfg["tasks"].items()):
            p = self.task_path(F, T)
            if p.exists():
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            test_glob = str(self.out / "data" / F / "holdout_*.npz") if tc.get("test_from") == "holdout" \
                else self.test_glob(F)                        # v0.7: T2R draws certificates from a hold-out pool
            args = ["tasks.build", "--task", tc.get("type", T), "--test", test_glob, "--train", self.train_glob(F),
                    "--name", T, "--out", p]
            for k in ("mismatch", "noise", "sigma_add"):
                if k in tc:
                    args += [f"--{k.replace('_', '-')}", tc[k]]
            if "n" in tc:
                args += ["--n", tc["n"]]
            if "profiles" in tc:
                args += ["--profiles", ",".join(tc["profiles"])]
            if "budgets" in tc:
                args += ["--budgets", ",".join(map(str, tc["budgets"]))]
            dt, _ = sh(*args, log=self.log)
            self.say(f"task {F} {T}: {dt:.0f} s")

    # ------------------------------------------------------------- runs
    def run_list(self, only=None):
        """Every run of the requested grids, once: a run that belongs to several grids (e.g. the default
        differentiable-physics run in main, ablation and hybrid_ablation) is listed under its first grid
        only. The reports find all grids of a run from the config (grids_of_runs)."""
        runs, seen = [], set()
        for r in grid_runs(self.cfg, only):
            rid = self.run_id(r)
            if rid not in seen:
                seen.add(rid)
                runs.append(r)
        return runs

    @staticmethod
    def run_id(r):
        return f"{r['family']}_{r['task']}_{r['method']}_s{r['seed']}" + (f"_n{r['train_size_req']}" if r["train_size_req"] else "")

    def done_ids(self):
        lb = self.out / "leaderboard.jsonl"
        if not lb.exists():
            return set()
        return {json.loads(line)["run_id"] for line in lb.read_text().splitlines() if line.strip()}

    def runs(self, only=None, dry=False):
        done = self.done_ids()
        todo = [r for r in self.run_list(only) if self.run_id(r) not in done]
        self.say(f"{len(todo)} runs to do ({len(done)} done)")
        if dry:
            for r in todo:
                print(self.run_id(r))
            return
        for i, r in enumerate(todo):
            rid = self.run_id(r)
            M = self.cfg["tasks"][r["task"]]["M"]
            prop = self.out / "runs" / f"{rid}.npz"
            prop.parent.mkdir(parents=True, exist_ok=True)
            spec = self.cfg["methods"].get(r["method"], [])
            module, extra = (spec.get("module", r["method"]), spec.get("args", [])) if isinstance(spec, dict) \
                else (r["method"], spec)
            if isinstance(spec, dict) and spec.get("tuned_from"):   # v0.7: reuse a tuned configuration
                best_p = self.out / "tuning" / "best.json"
                key = f"{r['family']}:{spec['tuned_from']}"
                best = json.loads(best_p.read_text()) if best_p.exists() else {}
                if key not in best:
                    self.say(f"{rid}: skipped, no tuned configuration {key} in {best_p} (run --stage tuning first)")
                    continue
                extra = list(extra) + [str(x) for kv in best[key]["args"].items() for x in kv]
            args = [f"baselines.{module}.run", "--task", self.task_path(r["family"], r["task"]),
                    "--train", self.train_glob(r["family"]), "--M", M, "--seed", r["seed"], "--out", prop, *extra]
            if r["train_size_req"]:
                args += ["--max-train", r["train_size_req"], "--train-seed", r["seed"]]
            try:
                self.log.write(f"[{time.strftime('%H:%M:%S')}] start {rid}\n")
                self.log.flush()
                t_run, _ = sh(*args, log=self.log)
                tmp = self.out / "runs" / f"{rid}.lb.json"
                t_eval, _ = sh("evaluate.run", "--task", self.task_path(r["family"], r["task"]), "--proposals", prop,
                               "--name", r["method"], "--workers", self.w, "--leaderboard", tmp,
                               "--per-instance", self.out / "runs" / f"{rid}.inst.npz", log=self.log)
            except RuntimeError:
                self.say(f"[{i + 1}/{len(todo)}] {rid}: FAILED (see run.log)")
                continue
            row = json.loads(tmp.read_text())[-1]
            tmp.unlink()
            row.update(run_id=rid, grid=r["grid"], seed=r["seed"], method_seconds=round(t_run, 1),
                       eval_seconds=round(t_eval, 1))
            with open(self.out / "leaderboard.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            self.say(f"[{i + 1}/{len(todo)}] {rid}: {t_run:.0f} s + eval {t_eval:.0f} s")

    # ------------------------------------------------- v0.7: out-of-distribution splits
    def ood(self, dry=False):
        oc = self.cfg.get("ood")
        if not oc:
            return
        done = self.done_ids()
        for F, rules in oc["rules"].items():
            for rule in rules:
                tag = rule.replace("=", "-")
                d = self.out / "ood" / f"{F}_{tag}"
                if not (d / "task_T1.npz").exists() and not dry:
                    sh("tasks.ood", "--family", F, "--rule", rule, "--train", self.train_glob(F), "--test",
                       self.test_glob(F), "--out-dir", d, "--n", oc.get("n", 200), log=self.log)
                    self.say(f"ood split {F} {rule}")
                for m, seed in itertools.product(oc["methods"], oc.get("seeds", [0])):
                    rid = f"{F}_T1-OOD-{tag}_{m}_s{seed}"
                    if rid in done or dry:
                        continue
                    spec = self.cfg["methods"].get(m, [])
                    module, extra = (spec.get("module", m), spec.get("args", [])) if isinstance(spec, dict) else (m, spec)
                    prop = self.out / "runs" / f"{rid}.npz"
                    try:
                        t_run, _ = sh(f"baselines.{module}.run", "--task", d / "task_T1.npz", "--train",
                                      str(d / "train_*.npz"), "--M", oc.get("M", 5), "--seed", seed, "--out", prop,
                                      *extra, log=self.log)
                        tmp = self.out / "runs" / f"{rid}.lb.json"
                        t_eval, _ = sh("evaluate.run", "--task", d / "task_T1.npz", "--proposals", prop, "--name", m,
                                       "--workers", self.w, "--leaderboard", tmp,
                                       "--per-instance", self.out / "runs" / f"{rid}.inst.npz", log=self.log)
                    except RuntimeError:
                        self.say(f"{rid}: FAILED (see run.log)")
                        continue
                    row = json.loads(tmp.read_text())[-1]
                    tmp.unlink()
                    row.update(run_id=rid, grid="ood", seed=seed, task=f"T1-OOD:{rule}", ood_rule=rule,
                               method_seconds=round(t_run, 1), eval_seconds=round(t_eval, 1))
                    with open(self.out / "leaderboard.jsonl", "a") as f:
                        f.write(json.dumps(row) + "\n")
                    self.say(f"{rid}: {t_run:.0f} s")

    # ------------------------------------------------- v0.7: verification and manifest
    def verify(self):
        from experiments.verify import tmatrix_available
        p = self.out / "verify.json"
        tm = ["--tmatrix"] if tmatrix_available() else []
        if not tm:
            self.say("pytmatrix not importable: the spheroid T-matrix comparison is skipped")
        if not p.exists():
            sh("experiments.verify", "--out", p, "--data-root", self.out / "data", *tm, log=self.log)
            self.say("verification checks done")
        elif tm and "tmatrix" not in json.loads(p.read_text()).get("spheroid", {}):
            sh("experiments.verify", "--out", p, "--checks", "spheroid", "--tmatrix", "--merge", log=self.log)
            self.say("T-matrix comparison added to verify.json")

    def manifest(self):
        """SHA-256 of every data, task and run file plus the provenance record."""
        from openplasmofluid import provenance
        from openplasmofluid.diff.forward_torch import TRANSPORT_NET_INFO, train_transport_net
        try:
            train_transport_net()
        except Exception:  # noqa: BLE001
            pass
        files = {}
        for sub in ("data", "tasks", "runs"):
            for f in sorted((self.out / sub).rglob("*.npz")):
                files[str(f.relative_to(self.out))] = provenance.sha256(f)
        man = {"provenance": provenance.record(), "transport_net": dict(TRANSPORT_NET_INFO), "files": files}
        (self.out / "manifest.json").write_text(json.dumps(man, indent=1))
        self.say(f"manifest: {len(files)} files")

    # ------------------------------------------------- validation, stats
    def validation(self):
        p = self.out / "validation.json"
        if not p.exists():
            from experiments.validation import run_validation
            p.write_text(json.dumps(run_validation(), indent=1))
            self.say("validation done")

    def stats(self):
        p = self.out / "stats.json"
        if not p.exists():
            from experiments.validation import dataset_stats
            p.write_text(json.dumps(dataset_stats(self), indent=1))
            self.say("dataset statistics done")


def _single_instance(out):
    """Refuse to start a second runner on the same results folder. Two runners generate the same shards
    and runs at the same time, each slowing the other down, and both write leaderboard.jsonl. The lock is
    an flock on runner.lock, released by the operating system when the runner exits or is killed."""
    import fcntl
    import os
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / "runner.lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.seek(0)
        raise SystemExit(f"another experiments.run is already using {out} (pid {f.read().strip() or '?'}); "
                         f"stop it first or wait for it to finish")
    f.seek(0)
    f.truncate()
    f.write(str(os.getpid()))
    f.flush()
    globals()["_LOCK_FILE"] = f                   # keep the descriptor (and the lock) for the process lifetime


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["all", "data", "tasks", "runs", "validation", "stats", "tuning", "verify",
                                        "ood", "manifest"],
                    default="all")
    ap.add_argument("--grid", default=None, help="runs stage: only this grid")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    e = Exp(a.config)
    if not a.dry_run:
        _single_instance(e.out)
        _install_cleanup()
    if a.stage in ("all", "data"):
        e.data()
    if a.stage in ("all", "tasks"):
        e.tasks()
    if a.stage in ("all", "stats"):
        e.stats()
    if a.stage in ("all", "validation"):
        e.validation()
    if a.stage in ("all", "runs"):
        e.runs(a.grid, a.dry_run)
    if a.stage in ("all", "tuning"):
        from experiments.tuning import run_tuning
        run_tuning(e, a.dry_run)
    if a.stage == "all" and not a.dry_run:
        e.runs(a.grid)                      # v0.7: runs that reuse tuned configurations (tuned_from) need tuning first
    if a.stage in ("all", "ood"):
        e.ood(a.dry_run)
    if a.stage in ("all", "verify"):
        e.verify()
    if a.stage in ("all", "manifest"):
        e.manifest()


if __name__ == "__main__":
    main()
