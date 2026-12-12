"""Drude dielectric model for degenerately doped semiconductors.

  eps(w) = eps_inf - wp^2 / (w^2 + i*gamma*w),  wp^2 = n_e e^2 / (eps0 m*)

DRUDE_PARAMS are APPROXIMATE placeholder values of the right order of magnitude.
Replace them with values fitted to measured spectra before quantitative use.
"""
from __future__ import annotations

import numpy as np

from ..grid import E_CHARGE, EPS0, HBAR, M_E, ev_to_rad_s, omega_from_nm
from .tabulated import drude_eps

# eps_inf, effective mass (m*/m_e), bulk damping hbar*gamma (eV),
# default carrier density (cm^-3), allowed carrier-density range (cm^-3).
# APPROXIMATE placeholder values -- see module docstring.
DRUDE_PARAMS = {
    "ITO": dict(eps_inf=4.0, m_eff=0.35, gamma_ev=0.10, n_e=1.0e21, n_e_range=(3e20, 1.5e21)),
    "ATO": dict(eps_inf=4.0, m_eff=0.30, gamma_ev=0.15, n_e=6.0e20, n_e_range=(2e20, 1.0e21)),
    "CsWO3": dict(eps_inf=4.5, m_eff=0.40, gamma_ev=0.15, n_e=1.5e21, n_e_range=(5e20, 3e21)),
    "Cu2-xS": dict(eps_inf=10.0, m_eff=0.80, gamma_ev=0.20, n_e=1.0e22, n_e_range=(3e21, 2e22)),
}


# v0.7: multiplier on the bulk damping, used by set_optics("alt") (T1H) as a proxy for parameter uncertainty
DRUDE_DAMPING_SCALE = {"value": 1.0}


def drude_index(name: str, wl_nm, n_e_cm3: float | None = None, radius_nm: float | None = None, A: float = 1.0):
    p = DRUDE_PARAMS[name]
    n_e = (n_e_cm3 if n_e_cm3 is not None else p["n_e"]) * 1e6  # m^-3
    m_star = p["m_eff"] * M_E
    wp = np.sqrt(n_e * E_CHARGE**2 / (EPS0 * m_star))
    gamma = ev_to_rad_s(p["gamma_ev"]) * DRUDE_DAMPING_SCALE["value"]
    if radius_nm is not None:
        vf = HBAR * (3 * np.pi**2 * n_e) ** (1 / 3) / m_star
        gamma = gamma + A * vf / (radius_nm * 1e-9)
    eps = drude_eps(omega_from_nm(wl_nm), p["eps_inf"], wp, gamma)
    return np.sqrt(eps)
