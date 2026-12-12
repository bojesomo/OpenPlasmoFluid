"""Size-dependent damping for noble metals: gamma(r) = gamma_bulk + A v_F / r."""
from __future__ import annotations

import numpy as np

from ..grid import ev_to_rad_s, omega_from_nm
from .tabulated import tabulated_index

# hbar*omega_p (eV), hbar*gamma_bulk (eV), Fermi velocity (m/s).
# Typical literature values; used ONLY for the size-dependent damping correction.
METAL_FREE_ELECTRON = {
    "Au": (9.03, 0.053, 1.40e6),
    "Ag": (9.01, 0.018, 1.39e6),
    "Cu": (8.76, 0.030, 1.57e6),
}


def size_corrected_metal_index(name: str, wl_nm, radius_nm: float, A: float = 1.0) -> np.ndarray:
    """J&C index with surface-scattering damping: gamma(r) = gamma_bulk + A v_F / r."""
    m = tabulated_index(name, wl_nm)
    if radius_nm is None or not np.isfinite(radius_nm):
        return m
    wp_ev, gb_ev, vf = METAL_FREE_ELECTRON[name]
    om = omega_from_nm(wl_nm)
    wp = ev_to_rad_s(wp_ev)
    gb = ev_to_rad_s(gb_ev)
    gr = gb + A * vf / (radius_nm * 1e-9)
    eps = m**2 + wp**2 / (om**2 + 1j * gb * om) - wp**2 / (om**2 + 1j * gr * om)
    return np.sqrt(eps)
