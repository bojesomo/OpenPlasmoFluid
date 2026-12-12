"""Backward-compatible wrapper (v0.1 syntax). Prefer: python -m generate.run --config generate/configs/F2.yaml ...

  python examples/generate_f2.py --n 500 --seed 0 --workers 4 --out f2_shard0.npz
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate.run import main  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="f2_shard0.npz")
    a = ap.parse_args()
    cfg = Path(__file__).resolve().parents[1] / "generate/configs/F2.yaml"
    main(["--config", str(cfg), "--split", "train", "--seed", str(a.seed), "--n", str(a.n),
          "--workers", str(a.workers), "--out", a.out])
