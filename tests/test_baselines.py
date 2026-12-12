"""Smoke and correctness checks for the learned and physics-in-the-loop baselines."""
import json
import subprocess
import sys

import numpy as np
import pytest

from baselines.common.nn import MLP

PY = sys.executable


def run(*args):
    return subprocess.run([PY, "-m", *args], check=True, capture_output=True, text=True)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("bl")
    run("generate.run", "--config", "generate/configs/F1.yaml", "--split", "train", "--seed", "0",
        "--n", "120", "--workers", "2", "--out", str(d / "train_000.npz"))
    run("generate.run", "--config", "generate/configs/F1.yaml", "--split", "test", "--seed", "200",
        "--n", "40", "--workers", "2", "--out", str(d / "test_200.npz"))
    for task in ("T1", "T2X", "T4"):
        extra = ["--min-contrast", "0"] if task == "T1" else []
        run("tasks.build", "--task", task, "--test", str(d / "test_*.npz"), "--train", str(d / "train_*.npz"),
            "--n", "2", *extra, "--out", str(d / f"{task}.npz"))
    return d


FAST = {
    "gbt_search": ["--n-random", "200", "--n-mutations", "50", "--max-iter", "30"],
    "mlp_surrogate": ["--epochs", "20", "--starts", "2", "--steps", "10"],
    "tandem": ["--epochs", "20", "--tandem-epochs", "5"],
    "mdn": ["--epochs", "20", "--gen-epochs", "5", "--samples", "32"],
    "cvae": ["--epochs", "20", "--gen-epochs", "5", "--samples", "32"],
    "flow_matching": ["--epochs", "20", "--gen-epochs", "3", "--samples", "32"],
    "bo": ["--budget", "2", "--n-init", "4", "--pool", "50"],
    "physics_fd": ["--budget", "8", "--starts", "1"],
    "physics_torch": ["--starts", "1", "--random-starts", "0", "--steps", "3"],
    "hybrid": ["--samples", "16", "--gen-epochs", "3", "--starts", "2", "--data-starts", "1", "--steps", "3"],
}
NEEDS_TORCH = {"physics_torch", "hybrid"}


@pytest.mark.parametrize("method", list(FAST))
@pytest.mark.parametrize("task", ["T1", "T2X", "T4"])
def test_baseline_runs_and_scores(data, method, task):
    if method == "physics_fd" and task == "T4":
        pytest.skip("covered by T1/T2X; T4 runs one optimisation per trade-off weight and is slow")
    if method in NEEDS_TORCH:
        pytest.importorskip("torch")
    M = "4" if task == "T4" else "2"
    out = data / f"{method}_{task}.npz"
    run(f"baselines.{method}.run", "--task", str(data / f"{task}.npz"), "--train", str(data / "train_*.npz"),
        "--M", M, "--out", str(out), *FAST[method])
    p = np.load(out)
    n_inst = 3 if task == "T4" else 2          # T4 has one instance per loading budget
    assert p["design_raw"].shape[:2] == (n_inst, int(M))
    lb = data / f"lb_{method}_{task}.json"
    run("evaluate.run", "--task", str(data / f"{task}.npz"), "--proposals", str(out), "--name", method,
        "--workers", "2", "--leaderboard", str(lb))
    row = json.loads(lb.read_text())[0]
    if method in ("bo", "physics_fd"):
        assert row["forward_calls"] > 0
    else:
        assert row["forward_calls"] == 0
    if task == "T4":
        assert row["share_within_budget"] == 1.0


def test_mlp_input_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    m = MLP([5, 16, 16, 3], seed=1)
    x = rng.random((1, 5))
    w = rng.normal(size=(1, 3))
    out, cache = m.forward(x)
    _, dx = m.backward(cache, w)
    h = 1e-6
    fd = [((m(x + h * e) - m(x - h * e)) @ w.T).item() / (2 * h) for e in np.eye(5)[:, None, :]]
    assert np.allclose(dx[0], fd, rtol=1e-5, atol=1e-8)


def test_encoder_decode_repairs_to_valid_designs():
    from baselines.common.encoding import Encoder
    from openplasmofluid import design_space
    for fam in ("F1", "F2", "F3A", "F4"):
        spec = design_space.get(fam)
        enc = Encoder(spec)
        X = np.random.default_rng(1).random((50, enc.dim))
        raw, ok = enc.decode(X, budget=5e-5)
        assert ok.all()
        assert all(not spec.violations(r) for r in raw)
        assert np.all(design_space.total_f_v(spec.to_design(r)) <= 5e-5 * (1 + 1e-9) for r in raw) if fam == "F4" else True


def test_stage3_surrogate_small(tmp_path, data):
    out = tmp_path / "s3.json"
    run("baselines.stage3_surrogate.run", "--family", "F1", "--train", str(data / "train_*.npz"),
        "--test", str(data / "test_*.npz"), "--n-designs", "20", "--n-uniform", "2000", "--n-test", "5",
        "--epochs", "40", "--out", str(out))
    r = json.loads(out.read_text())
    assert r["MAE_T_hem"] < 0.05 and r["speedup"] > 1


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_backends_run(data, backend):
    if backend == "torch":
        pytest.importorskip("torch")
    for method in ("mlp_surrogate", "tandem", "mdn", "cvae", "flow_matching"):
        out = data / f"{method}_{backend}.npz"
        run(f"baselines.{method}.run", "--task", str(data / "T1.npz"), "--train", str(data / "train_*.npz"),
            "--M", "2", "--backend", backend, "--out", str(out), *FAST[method])
        assert str(np.load(out)["backend"]).startswith(backend)


@pytest.mark.parametrize("gp", ["sklearn", "botorch"])
def test_bo_gp_backends(data, gp):
    if gp == "botorch":
        pytest.importorskip("botorch")
    out = data / f"bo_{gp}.npz"
    run("baselines.bo.run", "--task", str(data / "T4.npz"), "--train", str(data / "train_*.npz"), "--M", "4",
        "--gp", gp, "--out", str(out), "--budget", "2", "--n-init", "4", "--pool", "50")
    assert str(np.load(out)["backend"]) == gp
