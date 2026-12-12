"""Generate dataset shards for a family.

Examples (run from the repository root):
  # one shard
  python -m generate.run --config generate/configs/F1.yaml --split train --seed 0 --n 5000 --workers 8
  # every shard of a split listed in the config
  python -m generate.run --config generate/configs/F2.yaml --split test --workers 8
  # quick smoke test
  python -m generate.run --config generate/configs/F1.yaml --split train --seed 0 --n 50 --out /tmp/f1.npz

Shard contents: wl_nm, design_raw, design_norm, T_hem, T_dir, A, R, metrics, meta (JSON).
"""
from __future__ import annotations

from openplasmofluid.parallel import safe_pool
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from openplasmofluid import design_space, provenance
from openplasmofluid.forward import __version__, forward
from openplasmofluid.grid import WAVELENGTH_NM

METRIC_KEYS = ["T_PAR", "T_ePAR", "T_FR", "PPFD_umol", "blue_frac", "green_frac", "red_frac", "R_FR",
               "T_UVA", "T_NIR", "T_solar", "absorbed_W", "absorbed_particles_W", "transmitted_W",
               "selectivity",
               # v0.7 additions (appended so that older column indices are unchanged)
               "absorbed_particles_PAR_W", "absorbed_particles_FR_W", "absorbed_particles_NIR_W",
               "absorbed_particles_IR_W", "absorbed_fluid_W"]

_CFG = {}


def _init(cfg):
    from openplasmofluid.parallel import limit_threads
    limit_threads(1)
    _CFG.update(cfg)


def _run_one(raw):
    spec = design_space.get(_CFG["family"])
    r = forward(spec.to_design(np.asarray(raw)), tier=_CFG["tier"], solar=_CFG["solar"],
                n_nodes=_CFG["size_quadrature_nodes"])
    s = r["spectra"]
    return s.T_hem, s.T_dir, s.A, s.R, [r["metrics"][k] for k in METRIC_KEYS]


def generate_shard(cfg: dict, seed: int, n: int, out: Path, workers: int = 4, engine: str = "auto",
                   device: str = "cpu") -> Path:
    from openplasmofluid.fast import resolve_engine, simulate_many
    spec = design_space.get(cfg["family"])
    rng = np.random.default_rng(seed)
    D = np.array([spec.sample(rng) for _ in range(n)])
    engine = resolve_engine(engine, cfg["tier"])
    t0 = time.time()
    if engine == "reference":
        with safe_pool(None, workers, initializer=_init, initargs=(cfg,)) as p:
            res = p.map(_run_one, D.tolist(), chunksize=4)
    else:
        rs = simulate_many([spec.to_design(r) for r in D], cfg["tier"], cfg["solar"], cfg["size_quadrature_nodes"],
                           engine, workers, device)
        res = [(r["spectra"].T_hem, r["spectra"].T_dir, r["spectra"].A, r["spectra"].R,
                [r["metrics"][k] for k in METRIC_KEYS]) for r in rs]
    dt = time.time() - t0
    T_hem, T_dir, A, R, M = (np.array(x) for x in zip(*res))
    meta = {"family": spec.name, "version": __version__, "tier": cfg["tier"], "solar": cfg["solar"],
            "seed": seed, "design_columns": spec.columns, "categories": spec.categories,
            "bounds": spec.bounds, "fixed": spec.fixed,
            "size_quadrature_nodes": cfg["size_quadrature_nodes"], "metric_keys": METRIC_KEYS,
            "seconds": dt, "engine": engine + (f":{device}" if engine == "fast" else ""),
            "provenance": provenance.record()}
    mf = np.array([design_space.min_feature_nm(spec.to_design(r)) for r in D])   # v0.7: idealised-design flag
    meta["idealised_rule"] = f"min_feature_nm < {design_space.IDEALISED_FEATURE_NM} (bulk optical constants with size damping)"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, wl_nm=WAVELENGTH_NM, design_raw=D, design_norm=spec.normalise(D),
                        T_hem=T_hem.astype(np.float32), T_dir=T_dir.astype(np.float32),
                        A=A.astype(np.float32), R=R.astype(np.float32), metrics=M, meta=json.dumps(meta),
                        min_feature_nm=mf, idealised=mf < design_space.IDEALISED_FEATURE_NM)
    print(f"{spec.name} seed {seed}: {n} samples in {dt:.1f} s ({n / dt:.1f}/s, {workers} workers, {engine} engine) -> {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--seed", type=int, help="generate only this seed (default: all seeds of the split)")
    ap.add_argument("--n", type=int, help="samples per shard (default: from config)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--engine", choices=["auto", "fast", "reference"], default="auto",
                    help="fast: PyTorch stages 1-2 + batched adding-doubling (same results to ~1e-7); "
                         "auto = fast when PyTorch is installed")
    ap.add_argument("--device", default="cpu", help="fast engine: device for the batched transport (cpu, cuda)")
    ap.add_argument("--out", help="output file (single-seed runs only)")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    split = cfg["splits"][a.split]
    seeds = [a.seed] if a.seed is not None else split["seeds"]
    n = a.n or split["n_per_shard"]
    for i, seed in enumerate(seeds):
        out = Path(a.out) if (a.out and len(seeds) == 1) else \
            Path(cfg["out_dir"]) / f"{a.split}_{seed:03d}.npz"
        generate_shard(cfg, seed, n, out, a.workers, a.engine, a.device)


if __name__ == "__main__":
    main()
