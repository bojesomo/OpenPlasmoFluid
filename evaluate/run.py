from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from openplasmofluid import design_space

from .resimulate import resimulate, score_t1, score_t2, score_t3, score_t4

SCORERS = {"T1": score_t1, "T2": score_t2, "T2X": score_t2, "T2R": score_t2, "T3": score_t3, "T4": score_t4}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--proposals", required=True)
    ap.add_argument("--name", default="unnamed")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--leaderboard", default="evaluate/leaderboard.json")
    ap.add_argument("--engine", choices=["auto", "fast", "reference"], default="auto",
                    help="re-simulation engine; fast = PyTorch + batched adding-doubling (auto when installed)")
    ap.add_argument("--device", default="cpu", help="fast engine: device for the batched transport")
    ap.add_argument("--per-instance", default=None,
                    help="also save the per-target scores (T1-type: best-of-M MAE; T2/T2X: best margin) to this .npz")
    a = ap.parse_args(argv)
    t = np.load(a.task)
    meta = json.loads(str(t["meta"]))
    task = {k: t[k] for k in t.files if k != "meta"}
    for k in ("min_contrast", "profiles"):
        if k in meta:
            task[k] = meta[k]
    pf = np.load(a.proposals)
    props = pf["design_raw"]
    spec = design_space.get(meta["family"])
    t0 = time.time()
    n_targets = {"T3": len(meta.get("profiles", [])), "T4": len(task.get("budgets", []))}.get(meta["task"])
    if n_targets is not None and props.shape[0] != n_targets:
        raise ValueError(f"{meta['task']} has {n_targets} instances but the proposals file has {props.shape[0]}")
    sims = resimulate(meta["family"], props, meta["tier"], meta["solar"], a.workers,
                      n_nodes=int(meta.get("n_nodes", 9)), engine=a.engine, device=a.device)
    scores = SCORERS[meta["task"]](spec, task, props, sims)
    per = scores.pop("_per_instance", None)
    extra = scores.pop("_per_instance_extra", {}) or {}
    if a.per_instance and per is not None:
        np.savez(a.per_instance, score=np.asarray(per, float), task=meta.get("name", meta["task"]),
                 **{k: np.asarray(v, float) for k, v in extra.items()})
    scores.update(method=a.name, task=meta.get("name", meta["task"]), family=meta["family"], version=meta["version"],
                  eval_seconds=round(time.time() - t0, 1))
    # optional facts a baseline may record in its proposals file
    for k in ("train_size", "forward_calls", "twin_evals"):
        if k in pf.files:
            scores[k] = int(pf[k])
    for k in ("wall_seconds", "train_seconds", "search_seconds"):        # v0.7 cost breakdown
        if k in pf.files:
            scores[k] = float(pf[k])
    scores["score_seconds"] = round(time.time() - t0, 1)
    if "backend" in pf.files:
        scores["backend"] = str(pf["backend"])
    print(json.dumps(scores, indent=1))
    lb = Path(a.leaderboard)
    rows = json.loads(lb.read_text()) if lb.exists() else []
    rows.append(scores)
    lb.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
