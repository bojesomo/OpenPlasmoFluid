"""Time the batched 16-direction adding-doubling on CPU and on a GPU, and check that they agree.

  python -m experiments.bench_transport            # CPU only, or CPU and cuda if available
  python -m experiments.bench_transport --n 200000

Then, if the GPU is clearly faster, set OPF_TRANSPORT_DEVICE=cuda before starting experiments.run.
"""
import argparse
import time

import numpy as np
import torch

from openplasmofluid.transport.ad_torch import transmit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000, help="elements (designs x wavelengths)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    tau = 10 ** rng.uniform(-3, 2, a.n)
    alb = rng.uniform(0, 1, a.n)
    g = rng.uniform(0, 0.9, a.n)
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    out = {}
    for d in devs:
        transmit(tau[:2000], alb[:2000], g[:2000], device=d)          # warm-up
        t = time.perf_counter()
        out[d] = transmit(tau, alb, g, device=d)
        if d == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t
        name = torch.cuda.get_device_name(0) if d == "cuda" else f"CPU ({torch.get_num_threads()} threads)"
        print(f"{d:5s} {name}: {dt:7.2f} s for {a.n} elements ({a.n / dt:,.0f} per s)")
    if "cuda" in out:
        print("max |T_cpu - T_cuda| =", float(np.max(np.abs(out['cpu'][0] - out['cuda'][0]))))
    else:
        print("no CUDA device visible to torch")


if __name__ == "__main__":
    main()
