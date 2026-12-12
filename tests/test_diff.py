"""Differentiable forward model (PyTorch): agreement with the NumPy reference and gradients."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openplasmofluid import design_space as ds  # noqa: E402
from openplasmofluid.diff import DiffForward, mie_torch, train_transport_net  # noqa: E402
from openplasmofluid.forward import forward  # noqa: E402
from openplasmofluid.grid import WAVELENGTH_NM as WL  # noqa: E402
from openplasmofluid.materials import particle_index, water_index  # noqa: E402
from openplasmofluid.particle import mie  # noqa: E402

KEYS = ["T_PAR", "T_ePAR", "R_FR", "blue_frac", "T_UVA", "T_solar", "absorbed_W", "absorbed_particles_W"]
NH = water_index(WL).real
K = 2 * np.pi * NH / WL


@pytest.mark.parametrize("mat,r", [("Au", 3), ("Ag", 40), ("ITO", 20), ("Cu2-xS", 90)])
def test_mie_sphere_matches_miepython(mat, r):
    m = particle_index(mat, WL, radius_nm=r)
    a, s, g = mie.sphere(m, NH, r, WL)
    qe, qs, gt = mie_torch.sphere(torch.tensor(m / NH), torch.tensor(K * r))
    area = np.pi * (r * 1e-9) ** 2
    assert np.allclose((qe - qs).clamp_min(0).numpy() * area, a, rtol=1e-6, atol=1e-6 * a.max())
    assert np.allclose(qs.numpy() * area, s, rtol=1e-6, atol=1e-6 * s.max())
    assert np.allclose(gt.numpy(), g, atol=1e-6)


@pytest.mark.parametrize("core,shell,rc,ts", [("Au", "SiO2", 60, 40), ("SiO2", "Au", 20, 10), ("ITO", "Ag", 5, 2)])
def test_bhcoat_matches_reference_and_has_finite_gradients(core, shell, rc, ts):
    mc, ms = particle_index(core, WL, radius_nm=rc), particle_index(shell, WL, radius_nm=ts)
    a, s, g = mie.core_shell(mc, ms, NH, rc, ts, WL)
    r = torch.tensor(float(rc), dtype=torch.float64, requires_grad=True)
    qe, qs, gt = mie_torch.core_shell(torch.tensor(mc / NH), torch.tensor(ms / NH), torch.tensor(K) * r,
                                      torch.tensor(K) * (r + ts))
    (qe.sum() + gt.sum()).backward()
    area = np.pi * ((rc + ts) * 1e-9) ** 2
    assert np.allclose((qe - qs).clamp_min(0).detach().numpy() * area, a, atol=1e-8 * a.max())
    assert np.allclose(gt.detach().numpy(), g, atol=1e-8)
    assert torch.isfinite(r.grad)


@pytest.mark.parametrize("fam", ["F1", "F2", "F3A", "F3B", "F4"])
def test_stages_1_2_4_match_reference(fam):
    spec = ds.get(fam)
    f = DiffForward(spec, KEYS, n_nodes=5, transport="exact")
    rng = np.random.default_rng(0)
    for _ in range(3):
        raw = spec.sample(rng)
        ref = forward(spec.to_design(raw), n_nodes=5)
        T, M, _ = f(raw, torch.tensor(f.u_of(raw)))
        assert np.max(np.abs(T.numpy() - ref["spectra"].T_hem)) < 1e-7
        Mr = np.array([ref["metrics"][k] for k in KEYS])
        ok = np.isfinite(Mr)
        assert np.allclose(M.numpy()[ok], Mr[ok], rtol=1e-6, atol=1e-9)


@pytest.fixture(scope="module")
def tnet():
    return train_transport_net()          # cached after the first run (~5 min on 2 CPU cores)


def test_transport_net_accuracy(tnet):
    spec = ds.get("F2")
    f = DiffForward(spec, ["T_ePAR"], n_nodes=5, transport_net=tnet)
    rng = np.random.default_rng(1)
    err = []
    for _ in range(5):
        raw = spec.sample(rng)
        T, M, _ = f(raw, torch.tensor(f.u_of(raw)))
        err.append(np.mean(np.abs(T.detach().numpy() - forward(spec.to_design(raw), n_nodes=5)["spectra"].T_hem)))
    assert np.mean(err) < 2e-3


@pytest.mark.parametrize("fam", ["F1", "F2", "F3B", "F4"])
def test_autodiff_gradient_matches_finite_differences(fam, tnet):
    spec = ds.get(fam)
    f = DiffForward(spec, ["T_ePAR", "absorbed_particles_W"], n_nodes=5, transport_net=tnet)
    raw = spec.sample(np.random.default_rng(2))
    u0 = f.u_of(raw)

    def obj(u):
        T, M, _ = f(raw, u)
        return M[0] + M[1] / 1000 + T[50]
    u = torch.tensor(u0, requires_grad=True)
    obj(u).backward()
    h = 1e-6
    fd = np.array([(obj(torch.tensor(u0 + h * e)).item() - obj(torch.tensor(u0 - h * e)).item()) / (2 * h)
                   for e in np.eye(len(u0))])
    assert np.allclose(u.grad.numpy(), fd, atol=1e-6 * max(1.0, np.abs(fd).max()))
