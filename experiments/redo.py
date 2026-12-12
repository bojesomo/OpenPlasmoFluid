"""Check the training data for non-finite metrics, and mark runs to be redone.

  python -m experiments.redo --config experiments/configs/benchmark.yaml --check
  python -m experiments.redo --config experiments/configs/benchmark.yaml \
         --families F3A F3B --methods gbt_search mlp_surrogate tandem mdn cvae flow_matching

--check counts, per family, the training designs whose stored metrics are inf or nan (R:FR when the
far-red transmission underflows to 0). Runs of methods that fit a surrogate to these metrics, read
before loaders.sanitise_metrics existed, trained on nan targets and must be redone.

Without --check, the matching rows are removed from leaderboard.jsonl (a backup is written first), so
the next `experiments.run` redoes those runs; nothing else is touched. Stop the runner first.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import time
from pathlib import Path

import numpy as np
import yaml


def check(cfg):
    out = Path(cfg["out"])
    for F in cfg["families"]:
        files = sorted(glob.glob(str(out / "data" / F / "train_*.npz")))
        if not files:
            print(f"{F}: no training shards")
            continue
        n = bad = 0
        per_key = {}
        for f in files:
            z = np.load(f, allow_pickle=True)
            keys = json.loads(str(z["meta"]))["metric_keys"]
            M = z["metrics"]
            nf = ~np.isfinite(M)
            n += len(M)
            bad += int(nf.any(1).sum())
            for j in np.where(nf.any(0))[0]:
                per_key[keys[j]] = per_key.get(keys[j], 0) + int(nf[:, j].sum())
        verdict = "OK" if bad == 0 else "AFFECTED: redo surrogate-based runs"
        print(f"{F}: {bad} of {n} training designs with non-finite metrics {per_key or ''} -> {verdict}")


def forget(cfg, families, methods, tasks):
    lb = Path(cfg["out"]) / "leaderboard.jsonl"
    rows = [json.loads(x) for x in lb.read_text().splitlines() if x.strip()]
    keep, drop = [], []
    for r in rows:
        hit = (r.get("family") in families and r.get("method") in methods
               and (not tasks or str(r.get("task")).split(":")[0] in tasks))
        (drop if hit else keep).append(r)
    backup = lb.with_name(f"leaderboard.backup-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    shutil.copy(lb, backup)
    lb.write_text("".join(json.dumps(r) + "\n" for r in keep))
    print(f"removed {len(drop)} rows (backup: {backup.name}); the next experiments.run redoes them:")
    for r in drop:
        print("  ", r["run_id"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--families", nargs="*", default=[])
    ap.add_argument("--methods", nargs="*", default=[])
    ap.add_argument("--tasks", nargs="*", default=[], help="optional: only these tasks (e.g. T1 T2X)")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.check:
        check(cfg)
    elif a.families and a.methods:
        forget(cfg, set(a.families), set(a.methods), set(a.tasks))
    else:
        ap.error("give --check, or --families and --methods")


if __name__ == "__main__":
    main()
