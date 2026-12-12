"""Shared wavelength grid: 300-2500 nm at 10 nm (221 points)."""
import numpy as np

WAVELENGTH_NM = np.arange(300.0, 2500.0 + 1e-9, 10.0)
N_WL = WAVELENGTH_NM.size

# Physical constants (SI)
H = 6.62607015e-34
C = 2.99792458e8
E_CHARGE = 1.602176634e-19
EPS0 = 8.8541878128e-12
M_E = 9.1093837015e-31
HBAR = H / (2 * np.pi)
N_A = 6.02214076e23


def ev_to_rad_s(ev):
    return np.asarray(ev) * E_CHARGE / HBAR


def omega_from_nm(wl_nm):
    return 2 * np.pi * C / (np.asarray(wl_nm) * 1e-9)
