"""Out-of-distribution splits (v0.7).

Random train/test splits test interpolation only. These splits remove a region of the design space from the
training data and draw T1 targets only from that region, so a method must extrapolate in material,
structure or parameter range.

Rules (one per run):
  material=NAME      F1/F3A/F3B: hold out a particle material (e.g. material=Cu2-xS)
  shell=NAME         F2: hold out a shell material (e.g. shell=Ag)
  kind=NAME          F4: hold out every blend containing a species of this kind (e.g. kind=plate)
  size_above=X       F1/F2/F3A/F3B: hold out designs whose main size parameter exceeds X nm

  python -m tasks.ood --family F1 --rule material=Cu2-xS --train "data/F1/train_*.npz" \
      --test "data/F1/test_*.npz" --out-dir data_ood/F1_mat --n 200
writes   data_ood/F1_mat/train_000.npz   (the training data without the held-out region)
         data_ood/F1_mat/task_T1.npz     (T1 targets from the held-out region of the test split)
Then run baselines with --train "data_ood/F1_mat/train_*.npz" --task data_ood/F1_mat/task_T1.npz.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from loaders import ARRAYS, load_split
from openplasmofluid import design_space


def held_out_mask(spec, raw: np.ndarray, rule: str) -> np.ndarray:
    key, val = rule.split("=", 1)
    out = np.zeros(len(raw), bool)
    for i, r in enumerate(raw):
        d = spec.to_design(r)
        sps = d["species"]
        if key == "material":
            out[i] = any(s["material"] == val for s in sps)
        elif key == "shell":
            out[i] = any(s.get("shell_material") == val for s in sps)
        elif key == "kind":
            if not isinstance(spec, design_space.BlendSpec):
                raise ValueError("kind= applies to F4")
            row = dict(zip(spec.columns, r))
            kinds = [design_space.BLEND_KINDS[int(round(row[f"s{k}_kind"]))]
                     for k in range(1, int(round(row["n_species"])) + 1)]
            out[i] = val in kinds
        elif key == "size_above":
            out[i] = max(float(s["r0_nm"]) for s in sps) > float(val)
        else:
            raise ValueError(f"unknown rule {rule!r}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True)
    ap.add_argument("--rule", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    spec = design_space.get(a.family)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr = load_split(a.train)
    m_tr = held_out_mask(spec, tr["design_raw"], a.rule)
    meta = dict(tr["meta"])
    meta.update(ood_rule=a.rule, ood_removed=int(m_tr.sum()), seed=int(meta["seeds"][0]))
    np.savez_compressed(out / "train_000.npz", wl_nm=tr["wl_nm"], meta=json.dumps(meta),
                        **{k: tr[k][~m_tr] for k in ARRAYS})
    te = load_split(a.test)
    m_te = held_out_mask(spec, te["design_raw"], a.rule)
    tmeta = dict(te["meta"])
    tmeta.update(ood_rule=a.rule, seed=int(tmeta["seeds"][0]))
    np.savez_compressed(out / "test_heldout.npz", wl_nm=te["wl_nm"], meta=json.dumps(tmeta),
                        **{k: te[k][m_te] for k in ARRAYS})
    from tasks.build import build
    t = build("T1", str(out / "test_heldout.npz"), a.n, a.seed)
    t["name"] = f"T1-OOD[{a.rule}]"
    tm = {k: v for k, v in t.items() if not isinstance(v, np.ndarray)}
    np.savez_compressed(out / "task_T1.npz", meta=json.dumps(tm), **{k: v for k, v in t.items() if isinstance(v, np.ndarray)})
    print(f"{a.family} {a.rule}: removed {m_tr.sum()} of {len(m_tr)} training designs; "
          f"{len(t['test_index'])} held-out targets -> {out}")


if __name__ == "__main__":
    main()
