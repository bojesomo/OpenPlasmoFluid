"""Physics checks for the forward model. Run: pytest -q"""
import numpy as np
import pytest

from openplasmofluid.ensemble import Species, bulk_optics
from openplasmofluid.forward import forward
from openplasmofluid.grid import WAVELENGTH_NM as WL
from openplasmofluid.materials import absorption_coefficient_per_m, particle_index, water_index
from openplasmofluid.particle.mie import core_shell, sphere

N_H2O = water_index(WL).real


@pytest.mark.parametrize("r", [5.0, 30.0, 80.0])
def test_core_shell_equals_sphere_when_same_material(r):
    m = particle_index("Au", WL, radius_nm=r)
    a1, s1, g1 = sphere(m, N_H2O, r, WL)
    a2, s2, g2 = core_shell(m, m, N_H2O, 0.6 * r, 0.4 * r, WL)
    assert np.allclose(a1, a2, rtol=1e-6, atol=1e-9 * a1.max())
    assert np.allclose(s1, s2, rtol=1e-6, atol=1e-9 * s1.max())
    assert np.allclose(g1, g2, atol=1e-6)


def test_thin_shell_limit_recovers_core():
    m_c = particle_index("Ag", WL, radius_nm=20)
    m_s = particle_index("SiO2", WL)
    a1, s1, _ = sphere(m_c, N_H2O, 20.0, WL)
    a2, s2, _ = core_shell(m_c, m_s, N_H2O, 20.0, 1e-4, WL)
    assert np.allclose(a1, a2, rtol=1e-3, atol=1e-6 * a1.max())


def test_quasistatic_limit_small_gold_sphere():
    r = 2.0
    m = particle_index("Au", WL, radius_nm=r)
    a, _, _ = sphere(m, N_H2O, r, WL)
    eps, eps_m = m**2, N_H2O**2
    k = 2 * np.pi * N_H2O / (WL * 1e-9)
    c_qs = 4 * np.pi * k * (r * 1e-9) ** 3 * np.imag((eps - eps_m) / (eps + 2 * eps_m))
    assert np.max(np.abs(a - c_qs) / c_qs.max()) < 0.02


def test_gold_plasmon_peak_in_water():
    m = particle_index("Au", WL, radius_nm=10)
    a, _, _ = sphere(m, N_H2O, 10.0, WL)
    assert 510 <= WL[np.argmax(a)] <= 530


def test_water_absorption_band_1450nm():
    ka = absorption_coefficient_per_m(water_index(np.array([1450.0])), np.array([1450.0]))[0]
    assert 2000 < ka < 4000  # ~30 cm^-1 near the 1450 nm band


def test_adding_doubling_matches_beer_lambert_without_scattering_or_walls():
    import iadpython as iad
    tau = np.array([0.1, 0.5, 1.0, 2.0])
    s = iad.Sample(a=np.zeros(4), b=tau, g=np.zeros(4), d=1.0, n=1.0, n_above=1.0, n_below=1.0)
    _, T, _, _ = s.rt()
    assert np.allclose(T, np.exp(-tau), rtol=2e-3)


def test_energy_conservation_pure_scatterer():
    import iadpython as iad
    s = iad.Sample(a=np.ones(3), b=np.array([0.5, 2.0, 5.0]), g=np.array([0.0, 0.5, 0.9]),
                   d=1.0, n=1.33, n_above=1.5, n_below=1.5)
    R, T, _, _ = s.rt()
    assert np.allclose(R + T, 1.0, atol=1e-4)


def test_forward_spectra_physical_bounds():
    d = {"species": [{"material": "ITO", "r0_nm": 10, "f_v": 2e-5, "sigma_g": 1.2}], "L_mm": 10}
    sp = forward(d)["spectra"]
    assert np.all(sp.T_hem >= -1e-9) and np.all(sp.R >= -1e-9)
    assert np.all(sp.T_hem + sp.R <= 1 + 1e-6)
    assert np.all(sp.A_particles <= sp.A + 1e-12)


def test_transmission_falls_with_concentration():
    vals = []
    for fv in [1e-7, 1e-6, 1e-5]:
        d = {"species": [{"material": "Au", "r0_nm": 10, "f_v": fv}], "L_mm": 10}
        vals.append(forward(d)["metrics"]["T_PAR"])
    assert vals[0] > vals[1] > vals[2]


def test_clear_water_slab_par_transmission():
    m = forward({"species": [], "L_mm": 10})["metrics"]
    # two air-glass and two glass-water interfaces: ~8-9% Fresnel loss, water nearly clear in PAR
    assert 0.89 < m["T_PAR"] < 0.94


def test_log_normal_average_is_normalised():
    sp = Species("Au", r0_nm=10, f_v=1e-6, sigma_g=1.0)
    sp2 = Species("Au", r0_nm=10, f_v=1e-6, sigma_g=1.0 + 1e-12)
    o1 = bulk_optics([sp]); o2 = bulk_optics([sp2])
    assert np.allclose(o1.kappa_a, o2.kappa_a, rtol=1e-9)
