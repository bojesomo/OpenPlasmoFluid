"""Loaders for OpenPlasmoFluid shards.

  from loaders import load_split
  train = load_split("data/F1/train_*.npz")
  X, Y = train["T_hem"], train["design_norm"]

  from loaders import TorchShards        # needs torch
  ds = TorchShards("data/F1/train_*.npz", x="T_hem", y="design_norm")
"""
from __future__ import annotations

import glob
import json

import numpy as np

ARRAYS = ["design_raw", "design_norm", "T_hem", "T_dir", "A", "R", "metrics"]


def load_split(pattern: str) -> dict:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no shards match {pattern!r}")
    parts = [np.load(f) for f in files]
    metas = [json.loads(str(p["meta"])) for p in parts]
    for m in metas[1:]:
        if (m["family"], m["version"], m["tier"]) != (metas[0]["family"], metas[0]["version"], metas[0]["tier"]):
            raise ValueError("shards come from different families, versions or tiers")
    data = {k: np.concatenate([p[k] for p in parts]) for k in ARRAYS}
    for k in ("min_feature_nm", "idealised"):                 # v0.7 shards only
        if all(k in p.files for p in parts):
            data[k] = np.concatenate([p[k] for p in parts])
    data["wl_nm"] = parts[0]["wl_nm"]
    data["meta"] = metas[0]
    data["meta"]["seeds"] = [m["seed"] for m in metas]
    data["metrics"], data["meta"]["metrics_sanitised"] = sanitise_metrics(data["metrics"],
                                                                          data["meta"]["metric_keys"])
    return data


# Ratio metrics are unbounded: when the far-red (or solar) transmission of a strongly absorbing filter
# underflows to 0, R:FR (or selectivity) becomes inf, or nan when both bands are 0. Learned surrogates and
# gradient-boosted trees cannot fit such targets (a single inf turns a standardised column into nan), so
# every training set is read with these ratios bounded. The bounds lie far outside any constraint used by
# the tasks (R:FR limits of 1.6 and 2.0), so no feasibility decision changes.
RATIO_BOUNDS = {"R_FR": (1e-6, 1e6), "selectivity": (0.0, 1e6)}


def sanitise_metrics(M, keys):
    M = np.array(M, dtype=float, copy=True)
    n_fixed = 0
    for k, (lo, hi) in RATIO_BOUNDS.items():
        if k in keys:
            j = keys.index(k)
            bad = ~np.isfinite(M[:, j]) | (M[:, j] < lo) | (M[:, j] > hi)
            n_fixed += int(bad.sum())
            M[:, j] = np.clip(np.nan_to_num(M[:, j], nan=1.0, posinf=hi, neginf=lo), lo, hi)
    rest = ~np.isfinite(M)
    n_fixed += int(rest.sum())
    M[rest] = 0.0
    return M, n_fixed


def one_hot_categoricals(data: dict) -> np.ndarray:
    """design_norm with categorical columns replaced by one-hot blocks (for neural nets)."""
    meta, D = data["meta"], data["design_raw"]
    blocks = []
    for j, c in enumerate(meta["design_columns"]):
        if c in meta["categories"]:
            k = len(meta["categories"][c])
            blocks.append(np.eye(k)[D[:, j].astype(int)])
        else:
            blocks.append(data["design_norm"][:, j:j + 1])
    return np.concatenate(blocks, axis=1)


class TorchShards:
    """Minimal torch Dataset over loaded shards."""

    def __init__(self, pattern: str, x: str = "T_hem", y: str = "design_norm"):
        import torch
        d = load_split(pattern)
        self.x = torch.as_tensor(d[x], dtype=torch.float32)
        self.y = torch.as_tensor(d[y], dtype=torch.float32)
        self.meta = d["meta"]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]
