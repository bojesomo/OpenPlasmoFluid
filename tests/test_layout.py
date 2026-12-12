"""Checks for the v0.1 modules added to match the spec layout."""
import json
import subprocess
import sys

import numpy as np
import pytest

from openplasmofluid import crops, design_space
from openplasmofluid.grid import WAVELENGTH_NM as WL
from openplasmofluid.materials import particle_index, water_index
from openplasmofluid.particle import gans, tmatrix
from openplasmofluid.particle.mie import sphere
from openplasmofluid.transport.adding_doubling import transmit as ad
from openplasmofluid.transport.monte_carlo import transmit as mc

N_H2O = water_index(WL).real


def test_gans_sphere_limit_matches_mie():
    m = particle_index("Au", WL, radius_nm=3)
    a1, _, _ = sphere(m, N_H2O, 3.0, WL)
    a2, _, _ = gans.spheroid(m, N_H2O, 3.0, 1.0, WL)
    assert np.max(np.abs(a1 - a2)) / a1.max() < 0.02


def test_depolarisation_factors_sum_to_one():
    for ar in [0.2, 0.5, 1.0, 2.0, 6.0]:
        assert abs(gans.depolarisation_factors(ar).sum() - 1) < 1e-9


def test_gold_rod_redshifts_with_aspect_ratio():
    m = particle_index("Au", WL, radius_nm=5)
    peaks = [WL[np.argmax(gans.spheroid(m, N_H2O, 15.0, ar, WL)[0])] for ar in (2.0, 3.0, 4.0)]
    assert peaks[0] < peaks[1] < peaks[2]


def test_tmatrix_is_an_explicit_stub():
    with pytest.raises(NotImplementedError):
        tmatrix.spheroid(None, None, 10, 2, WL)


def test_monte_carlo_agrees_with_adding_doubling_index_matched():
    tau = np.array([0.2, 1.0, 2.0]); a = np.array([0.5, 0.9, 0.99]); g = np.array([0.0, 0.6, 0.8])
    Tm, Rm = mc(tau, a, g, n_photons=40000)
    Ta, Ra = ad(tau, a, g, n_slab=1.0, n_wall=1.0)
    assert np.allclose(Tm, Ta, atol=0.015) and np.allclose(Rm, Ra, atol=0.015)


@pytest.mark.parametrize("fam", ["F1", "F2", "F3A", "F3B", "F4"])
def test_design_space_sampling_valid_and_roundtrip(fam):
    spec = design_space.get(fam)
    rng = np.random.default_rng(1)
    D = np.array([spec.sample(rng) for _ in range(20)])
    assert all(not spec.violations(r) for r in D)
    assert np.allclose(spec.denormalise(spec.normalise(D)), D, rtol=1e-6)


def test_design_space_flags_invalid():
    spec = design_space.get("F2")
    raw = spec.sample(np.random.default_rng(0))
    raw[spec.columns.index("f_v")] = 1e-2
    assert spec.violations(raw)


def test_crop_profile_constraints():
    p = crops.load("leafy_greens")
    p["constraints"]["T_ePAR_min"] = 0.95
    assert crops.violations({"T_ePAR": 0.9, "T_PAR": 0.9, "R_FR": 1.1, "blue_frac": 0.2, "T_UVA": 0.5}, p)


def test_end_to_end_generate_task_baseline_evaluate(tmp_path):
    py = sys.executable
    run = lambda *args: subprocess.run([py, "-m", *args], check=True, capture_output=True, text=True)
    run("generate.run", "--config", "generate/configs/F1.yaml", "--split", "train", "--seed", "0",
        "--n", "40", "--workers", "2", "--out", str(tmp_path / "train_000.npz"))
    run("generate.run", "--config", "generate/configs/F1.yaml", "--split", "test", "--seed", "200",
        "--n", "30", "--workers", "2", "--out", str(tmp_path / "test_200.npz"))
    for task in ("T1", "T2", "T2X"):
        run("tasks.build", "--task", task, "--test", str(tmp_path / "test_*.npz"), "--n", "4",
            "--min-contrast", "0", "--train", str(tmp_path / "train_*.npz"), "--out", str(tmp_path / f"{task}.npz"))
        run("baselines.knn.run", "--task", str(tmp_path / f"{task}.npz"), "--train",
            str(tmp_path / "train_*.npz"), "--M", "3", "--max-train", "30", "--out", str(tmp_path / f"knn_{task}.npz"))
        run("evaluate.run", "--task", str(tmp_path / f"{task}.npz"), "--proposals",
            str(tmp_path / f"knn_{task}.npz"), "--name", "knn", "--workers", "2",
            "--leaderboard", str(tmp_path / "lb.json"))
    rows = json.loads((tmp_path / "lb.json").read_text())
    assert len(rows) == 3 and all(r["validity"] == 1.0 for r in rows)
    assert all(r["train_size"] == 30 for r in rows)
    t2x = rows[2]
    assert t2x["task"] == "T2X" and t2x["train_share_feasible_mean"] == 0.0


def test_fixed_seed_reproduces_shard_bit_for_bit(tmp_path):
    import yaml
    from generate.run import generate_shard
    cfg = yaml.safe_load(open("generate/configs/F2.yaml"))
    a = np.load(generate_shard(cfg, 7, 6, tmp_path / "a.npz", workers=1))
    b = np.load(generate_shard(cfg, 7, 6, tmp_path / "b.npz", workers=2))
    for k in ["design_raw", "T_hem", "A", "R", "metrics"]:
        assert np.array_equal(a[k], b[k])


def test_water_reference_is_zero_for_plain_water_and_positive_for_particles():
    from evaluate.reference import water_reference
    from openplasmofluid.forward import forward
    water = forward({"species": [], "L_mm": 7.5})["spectra"].T_hem
    dense = forward({"species": [{"material": "Cu2-xS", "r0_nm": 8, "f_v": 1e-5}], "L_mm": 7.5})["spectra"].T_hem
    c, L = water_reference(np.stack([water, dense]))
    assert c[0] < 1e-6 and L[0] == 7.5
    assert c[1] > 0.05


def test_t1_targets_respect_min_contrast(tmp_path):
    import yaml
    from generate.run import generate_shard
    from tasks.build import build
    cfg = yaml.safe_load(open("generate/configs/F1.yaml"))
    generate_shard(cfg, 200, 40, tmp_path / "test_200.npz", workers=2)
    t = build("T1", str(tmp_path / "test_*.npz"), n=10, seed=0)
    assert t["min_contrast"] == 0.02 and np.all(t["contrast"] >= 0.02)
    assert 0 < len(t["test_index"]) <= 10 and t["eligible_share"] < 1.0
    assert len(t["reference_f_v"]) == len(t["test_index"])


def test_score_t1_skill_and_breakdown():
    from evaluate.resimulate import score_t1
    spec = design_space.get("F1")
    rng = np.random.default_rng(0)
    props = np.array([[spec.sample(rng)] for _ in range(3)])
    targets = np.full((3, len(WL)), 0.5)
    sims = [[(targets[i], 0.0, 0.0)] for i in range(3)]          # perfect proposals
    task = {"target_T_hem": targets, "contrast": np.array([0.05, 0.1, 0.2]),
            "reference_f_v": np.array([2e-6, 3e-5, 1e-4]), "min_contrast": 0.02}
    s = score_t1(spec, task, props, sims)
    assert s["skill_vs_water"] == 1.0 and s["success_rate@MAE<=0.005"] == 1.0
    assert s["by_loading"]["1e-05-1e-04"]["n"] == 2


def test_pareto_front_and_layers():
    from tasks.pareto import front_layers, front_mask, margin
    e = np.array([0.9, 0.8, 0.7, 0.75, 0.6])
    w = np.array([10., 50., 80., 40., 70.])
    assert front_mask(e, w).tolist() == [True, True, True, False, False]
    assert front_layers(e, w).tolist() == [1, 1, 1, 2, 2]
    assert margin(0.8, 50.0, 0.79, 45.0) > 0 and margin(0.8, 50.0, 0.81, 45.0) < 0


def test_t2_targets_sit_on_test_front_and_t2x_beyond_train_front(tmp_path):
    import yaml
    from generate.run import generate_shard
    from tasks.build import build
    cfg = yaml.safe_load(open("generate/configs/F1.yaml"))
    generate_shard(cfg, 0, 60, tmp_path / "train_000.npz", workers=2)
    generate_shard(cfg, 200, 60, tmp_path / "test_200.npz", workers=2)
    t2 = build("T2", str(tmp_path / "test_*.npz"), n=5, seed=0, train_pattern=str(tmp_path / "train_*.npz"))
    assert np.all(t2["test_share_feasible"] > 0)            # achievable within the test split
    assert np.mean(t2["test_share_feasible"]) < 0.2          # but met by few designs
    assert t2["reference_front_layer"].min() == 1
    t2x = build("T2X", str(tmp_path / "test_*.npz"), n=5, seed=0, train_pattern=str(tmp_path / "train_*.npz"))
    assert np.all(t2x["train_share_feasible"] == 0)          # no training design meets them


def test_f4_blend_designs_run_and_respect_total_loading():
    from openplasmofluid.forward import forward
    spec = design_space.get("F4")
    rng = np.random.default_rng(3)
    for _ in range(5):
        raw = spec.sample(rng)
        d = spec.to_design(raw)
        assert 1 <= len(d["species"]) <= 3
        assert design_space.total_f_v(d) <= 1e-4 * (1 + 1e-9)
        m = forward(d, n_nodes=3)["metrics"]
        assert 0 <= m["T_ePAR"] <= 1
    bad = spec.sample(rng)
    bad[spec.columns.index("s1_shell")] = 3          # a shell on a non-core-shell slot or a bad pair
    bad[spec.columns.index("s1_kind")] = 0
    assert spec.violations(bad)


def test_hypervolume_2d():
    from tasks.pareto import hypervolume_2d
    # two points (e, w/1000): (0.8, 0.1) and (0.5, 0.3) -> 0.8*0.1 + 0.5*0.2 = 0.18
    assert abs(hypervolume_2d([0.8, 0.5, 0.4], [100, 300, 50]) - 0.18) < 1e-12


def test_resimulation_uses_the_data_quadrature(tmp_path):
    """k-NN on its own training split must re-simulate with zero error (F2 uses 7 nodes, not 9)."""
    py = sys.executable
    run = lambda *args: subprocess.run([py, "-m", *args], check=True, capture_output=True, text=True)
    run("generate.run", "--config", "generate/configs/F2.yaml", "--split", "train", "--seed", "5",
        "--n", "12", "--workers", "2", "--out", str(tmp_path / "train_005.npz"))
    run("tasks.build", "--task", "T1", "--test", str(tmp_path / "train_*.npz"), "--n", "4",
        "--min-contrast", "0", "--out", str(tmp_path / "T1.npz"))
    run("baselines.knn.run", "--task", str(tmp_path / "T1.npz"), "--train", str(tmp_path / "train_*.npz"),
        "--M", "1", "--out", str(tmp_path / "p.npz"))
    run("evaluate.run", "--task", str(tmp_path / "T1.npz"), "--proposals", str(tmp_path / "p.npz"),
        "--workers", "2", "--leaderboard", str(tmp_path / "lb.json"))
    assert json.loads((tmp_path / "lb.json").read_text())[0]["resim_MAE_bestM"] < 1e-6


def test_t3_and_t4_end_to_end(tmp_path):
    py = sys.executable
    run = lambda *args: subprocess.run([py, "-m", *args], check=True, capture_output=True, text=True)
    run("generate.run", "--config", "generate/configs/F1.yaml", "--split", "train", "--seed", "0",
        "--n", "60", "--workers", "2", "--out", str(tmp_path / "train_000.npz"))
    run("generate.run", "--config", "generate/configs/F1.yaml", "--split", "test", "--seed", "200",
        "--n", "30", "--workers", "2", "--out", str(tmp_path / "test_200.npz"))
    for task, M in (("T3", "3"), ("T4", "8")):
        run("tasks.build", "--task", task, "--test", str(tmp_path / "test_*.npz"),
            "--train", str(tmp_path / "train_*.npz"), "--out", str(tmp_path / f"{task}.npz"))
        run("baselines.knn.run", "--task", str(tmp_path / f"{task}.npz"), "--train", str(tmp_path / "train_*.npz"),
            "--M", M, "--out", str(tmp_path / f"p_{task}.npz"))
        run("evaluate.run", "--task", str(tmp_path / f"{task}.npz"), "--proposals", str(tmp_path / f"p_{task}.npz"),
            "--workers", "2", "--leaderboard", str(tmp_path / "lb.json"))
    t3, t4 = json.loads((tmp_path / "lb.json").read_text())
    # k-NN returns the data's own best designs, so it matches the data reference exactly
    if t3["by_profile"]["example_demo"]["feasible"]:
        assert abs(t3["score_ratio_vs_data_mean"] - 1.0) < 1e-6
    assert 0 < t4["hv_ratio_vs_data_mean"] <= 1.0 + 1e-6 and t4["share_within_budget"] == 1.0


def test_t3_refuses_template_profiles(tmp_path):
    # v0.7: the shipped profiles are filled from sources, so a template profile is written here
    from tasks.build import build_t3
    t = tmp_path / "my_crop.yaml"
    t.write_text("name: my_crop\ntemplate: true\nconstraints: {}\nscore: {}\n")
    with pytest.raises(ValueError, match="template"):
        build_t3(str(tmp_path / "none_*.npz"), [str(t)])


def test_shipped_crop_profiles_are_usable():
    from openplasmofluid import crops
    for name in ("leafy_greens", "fruiting_vegetables", "ornamentals"):
        assert crops.is_usable(crops.load(name)), name
