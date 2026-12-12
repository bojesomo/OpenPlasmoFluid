"""k-NN baseline: return the M training designs whose stored outputs best match the target.

T1: nearest by mean absolute error on T_hem.
T2, T2X: training designs ranked by their signed margin to the constraints
    (tasks.pareto.margin), computed from stored metrics.
T3: per crop profile, the feasible training designs with the highest profile score.
T4: per loading budget, M designs spread evenly along the training data's front
    (then its next front layers) among designs within the budget.

  python -m baselines.knn.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --M 5 --out runs/knn_F1_T1.npz
  # data-efficiency: use a random subset of 10,000 training designs
  python -m baselines.knn.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --max-train 10000 --out runs/knn10k.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from loaders import load_split
from openplasmofluid import crops, design_space
from tasks.pareto import front_layers, margin, metric_columns, objectives, total_fv_array


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--M", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=None,
                    help="use a random subset of at most this many training designs")
    ap.add_argument("--train-seed", type=int, default=0, help="seed for the --max-train subset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="accepted for a uniform interface; k-NN is deterministic")
    a = ap.parse_args(argv)
    t = np.load(a.task)
    meta = json.loads(str(t["meta"]))
    tr = load_split(a.train)
    if tr["meta"]["family"] != meta["family"]:
        raise ValueError("train shards and task are from different families")
    keep = np.arange(len(tr["design_raw"]))
    if a.max_train is not None and a.max_train < len(keep):
        keep = np.sort(np.random.default_rng(a.train_seed).choice(keep, size=a.max_train, replace=False))
    D = tr["design_raw"][keep]
    props = []
    if meta["task"] == "T1":
        X = tr["T_hem"][keep].astype(np.float64)
        for y in t["target_T_hem"]:
            err = np.mean(np.abs(X - y), axis=1)
            props.append(D[np.argsort(err)[:a.M]])
    elif meta["task"] in ("T2", "T2X", "T2R"):
        e, w = objectives(tr["metrics"][keep], tr["meta"]["metric_keys"])
        for c in t["constraints"]:
            props.append(D[np.argsort(-margin(e, w, c[0], c[1]))[:a.M]])
    elif meta["task"] == "T3":
        cols = metric_columns(tr["metrics"][keep], tr["meta"]["metric_keys"])
        for p in meta["profiles"]:
            sc = crops.score_array(cols, p)
            ok = crops.feasible_mask(cols, p)
            order = np.lexsort((-sc, ~ok))      # feasible first, then by score
            props.append(D[order[:a.M]])
    elif meta["task"] == "T4":
        spec = design_space.get(meta["family"])
        e, w = objectives(tr["metrics"][keep], tr["meta"]["metric_keys"])
        fv = total_fv_array(spec, D)
        for b in t["budgets"]:
            idx = np.where(fv <= b)[0]
            layer = front_layers(e[idx], w[idx])
            pick = []
            for k in range(1, layer.max() + 1 if idx.size else 1):
                f = idx[layer == k]
                f = f[np.argsort(w[f])]
                need = a.M - len(pick)
                pick += list(f[np.linspace(0, len(f) - 1, min(need, len(f))).round().astype(int)])
                if len(pick) >= a.M:
                    break
            pick = (pick * a.M)[:a.M] if pick else list(np.argsort(fv)[:a.M])
            props.append(D[pick])
    else:
        raise NotImplementedError(meta["task"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, design_raw=np.stack(props), train_size=len(keep), forward_calls=0)
    print(f"kNN proposals {np.stack(props).shape} from {len(keep)} training designs -> {a.out}")


if __name__ == "__main__":
    main()
