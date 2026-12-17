"""Energy conservation of the spheroid model: a lossless particle (real permittivity) absorbs nothing, so the
extinction from the optical theorem must equal the scattering, C_ext = C_sca, in both the reference (NumPy) and
the differentiable (PyTorch) implementations. This requires the radiation-damping term of the Kuwata
polarisability to enter with the imaginary unit, -i (4 pi^2 eps_m^(3/2) / 3) V / lambda^3."""
import numpy as np
import pytest
import torch

from openplasmofluid.particle import gans
from openplasmofluid.diff import mie_torch

WL = np.linspace(300.0, 2500.0, 221)
CASES = [(-10.0, 20.0, 3.0), (-6.0, 25.0, 8.0), (-12.0, 10.0, 1.0), (-20.0, 6.0, 0.25),
         (4.0, 25.0, 2.0), (2.25, 20.0, 0.1), (-3.0, 15.0, 0.5)]   # (real eps, symmetry semi-axis nm, a/b)
N_HOST = 1.33


@pytest.mark.parametrize("eps,a_nm,aspect", CASES)
def test_lossless_reference(eps, a_nm, aspect):
    m = np.full(WL.shape, np.sqrt(complex(eps)))
    c_abs, c_sca, _, c_ext = gans.spheroid(m, N_HOST, a_nm, aspect, WL, model="kuwata", return_ext=True)
    assert np.all(c_sca > 0)
    np.testing.assert_allclose(c_ext, c_sca, rtol=1e-9, atol=1e-30)
    assert np.max(c_abs / c_sca) < 1e-9


@pytest.mark.parametrize("eps,a_nm,aspect", CASES)
def test_lossless_twin(eps, a_nm, aspect):
    wl = torch.tensor(WL, dtype=torch.float64)
    m = torch.full(wl.shape, complex(np.sqrt(complex(eps))), dtype=torch.complex128)
    c_abs, c_sca, _, c_ext = mie_torch.spheroid(m, torch.tensor(N_HOST, dtype=torch.float64), torch.tensor(a_nm, dtype=torch.float64),
                                                torch.tensor(aspect, dtype=torch.float64), wl,
                                                model="kuwata", return_ext=True)
    np.testing.assert_allclose(c_ext.numpy(), c_sca.numpy(), rtol=1e-9, atol=1e-30)


def test_lossy_reference_matches_twin():
    m = np.full(WL.shape, np.sqrt(complex(-10.0, 1.2)))
    ref = gans.spheroid(m, N_HOST, 20.0, 3.0, WL, model="kuwata", return_ext=True)
    twin = mie_torch.spheroid(torch.tensor(m), torch.tensor(N_HOST, dtype=torch.float64), torch.tensor(20.0, dtype=torch.float64),
                              torch.tensor(3.0, dtype=torch.float64),
                              torch.tensor(WL), model="kuwata", return_ext=True)
    for r, t in zip(ref, twin):
        np.testing.assert_allclose(r, t.numpy(), rtol=1e-9, atol=1e-30)


def test_missing_i_breaks_energy_conservation():
    """Control: with the damping term entered without i (the misprint), a lossless particle shows C_ext != C_sca."""
    L = gans.depolarisation_factors(3.0)[0]
    eps, eps_m, lam0, li = -10.0, N_HOST ** 2, 600e-9, 20e-9
    V = 4 / 3 * np.pi * li * (li / 3) ** 2
    A, B = gans.kuwata_AB(L)
    x = 2 * np.pi * li / lam0
    rad = 4 * np.pi ** 2 * eps_m ** 1.5 / 3 * V / lam0 ** 3
    alpha_bad = V / ((L + eps_m / (eps - eps_m)) + A * eps_m * x ** 2 + B * eps_m ** 2 * x ** 4 - rad)
    k = 2 * np.pi * N_HOST / lam0
    assert abs(k * np.imag(alpha_bad + 0j)) == 0.0 and k ** 4 / (6 * np.pi) * abs(alpha_bad) ** 2 > 0
