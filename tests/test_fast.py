"""Fast engine: batched adding-doubling and PyTorch stages 1-2 reproduce the reference."""
import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("torch")

from openplasmofluid import design_space as ds  # noqa: E402
from openplasmofluid.fast import forward_batch, simulate_many  # noqa: E402
from openplasmofluid.forward import forward  # noqa: E402
from openplasmofluid.transport.ad_torch import transmit as fast_ad  # noqa: E402
from openplasmofluid.transport.adding_doubling import transmit as ref_ad  # noqa: E402

NODES = {"F1": 9, "F2": 7, "F3A": 1, "F3B": 1, "F4": 5}


def test_batched_adding_doubling_matches_iadpython():
    rng = np.random.default_rng(0)
    n = 400
    tau = np.concatenate([10 ** rng.uniform(-6, 4, n), [0.0, 1e-12, 0.1393, 5e5]])
    a = np.concatenate([rng.random(n), [0.0, 0.5, 1.0, 0.2]])
    g = np.concatenate([rng.uniform(-0.3, 0.99, n), [0.0, 0.0, 0.9, 0.0]])
    T1, R1 = ref_ad(tau, a, g, n_slab=1.32)
    T2, R2 = fast_ad(tau, a, g, n_slab=1.32)
    assert np.max(np.abs(T1 - T2)) < 1e-12 and np.max(np.abs(R1 - R2)) < 1e-12


@pytest.mark.parametrize("fam", list(NODES))
def test_forward_batch_matches_reference(fam):
    spec = ds.get(fam)
    rng = np.random.default_rng(1)
    designs = [spec.to_design(spec.sample(rng)) for _ in range(6)]
    for r, f in zip([forward(d, n_nodes=NODES[fam]) for d in designs], forward_batch(designs, n_nodes=NODES[fam])):
        assert np.max(np.abs(r["spectra"].T_hem - f["spectra"].T_hem)) < 1e-6
        for k, v in r["metrics"].items():
            if np.isfinite(v):
                assert abs(f["metrics"][k] - v) <= 1e-5 * max(1.0, abs(v))   # ratios such as R:FR amplify ~1e-8 spectral differences


def test_simulate_many_with_workers_matches_single_process():
    spec = ds.get("F3A")
    rng = np.random.default_rng(2)
    designs = [spec.to_design(spec.sample(rng)) for _ in range(400)]
    a = simulate_many(designs, n_nodes=1, workers=2)
    b = simulate_many(designs[:20], n_nodes=1, workers=1)
    assert all(np.array_equal(x["spectra"].T_hem, y["spectra"].T_hem) for x, y in zip(a[:20], b))


def test_generate_engines_agree(tmp_path):
    out = {}
    for e in ("reference", "fast"):
        p = tmp_path / f"{e}.npz"
        subprocess.run([sys.executable, "-m", "generate.run", "--config", "generate/configs/F2.yaml", "--split", "test",
                        "--seed", "3", "--n", "12", "--workers", "1", "--engine", e, "--out", str(p)], check=True,
                       capture_output=True)
        out[e] = np.load(p)
    assert np.array_equal(out["reference"]["design_raw"], out["fast"]["design_raw"])
    assert np.max(np.abs(out["reference"]["T_hem"] - out["fast"]["T_hem"])) < 1e-6
    assert json.loads(str(out["fast"]["meta"]))["engine"].startswith("fast")


def test_limit_threads_sets_single_thread():
    import os
    from openplasmofluid.parallel import limit_threads
    limit_threads(1)
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    try:
        from threadpoolctl import threadpool_info
        assert all(d["num_threads"] == 1 for d in threadpool_info())
    except ImportError:
        pass
