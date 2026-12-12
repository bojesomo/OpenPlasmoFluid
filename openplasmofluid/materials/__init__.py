"""Optical constants.

All functions return the complex refractive index in the physics (e^{-i omega t})
convention, m = n + i k, with k >= 0 meaning absorption.

Sources
-------
Tabulated (refractiveindex.info database, CC0):
  Au, Ag, Cu : Johnson & Christy, Phys. Rev. B 6, 4370 (1972), 188-1937 nm.
               Extended to 2500 nm with a Drude fit to the 1000-1937 nm data.
  H2O        : Segelstein, M.S. thesis, Univ. Missouri-Kansas City (1981);
               ~8 nm sampling, resolves the 1200, 1450 and 1940 nm bands.
  SiO2       : Malitson, JOSA 55, 1205 (1965), Sellmeier.
  TiO2       : Devore, JOSA 41, 416 (1951), ordinary ray; valid 430-1530 nm,
               clamped outside. Band-gap absorption below ~400 nm is NOT modelled.

Drude materials (ITO, ATO, CsxWO3, Cu2-xS):
  eps(w) = eps_inf - wp^2 / (w^2 + i*gamma*w),  wp^2 = n_e e^2 / (eps0 m*)
  The parameters in DRUDE_PARAMS are APPROXIMATE placeholders of the right
  order of magnitude; replace them with values fitted to measured spectra of
  your own nanocrystals before drawing quantitative conclusions.
"""
from __future__ import annotations

import numpy as np

from .drude import DRUDE_PARAMS, drude_index
from .size_correction import METAL_FREE_ELECTRON, size_corrected_metal_index
from .tabulated import TABLES, tabulated_index

# ------------------------------------------------------------ dispatcher ---

METALS = ("Au", "Ag", "Cu")
DIELECTRICS = ("SiO2", "TiO2")
DRUDE = tuple(DRUDE_PARAMS)
ALL_PARTICLE_MATERIALS = METALS + DRUDE + DIELECTRICS


def particle_index(name: str, wl_nm, radius_nm: float | None = None, n_e_cm3: float | None = None):
    if name in METALS:
        return size_corrected_metal_index(name, wl_nm, radius_nm)
    if name in DRUDE:
        return drude_index(name, wl_nm, n_e_cm3, radius_nm)
    if name in DIELECTRICS:
        return tabulated_index(name, wl_nm)
    raise KeyError(f"unknown material {name!r}; choose from {ALL_PARTICLE_MATERIALS}")


def set_optics(which: str = "default", drude_damping_scale: float = 1.3):
    """v0.7: "default" (Johnson & Christy metals, nominal Drude parameters) or "alt" (Olmon 2012 Au, Yang 2015 Ag,
    McPeak 2015 Cu, and Drude damping x drude_damping_scale). Used to build higher-fidelity mismatch targets (T1H)."""
    from . import drude as _dr
    from . import tabulated as _tb
    if which not in ("default", "alt"):
        raise ValueError(which)
    _tb.OPTICS["set"] = which
    _dr.DRUDE_DAMPING_SCALE["value"] = drude_damping_scale if which == "alt" else 1.0


def water_index(wl_nm):
    return tabulated_index("H2O", wl_nm)


def absorption_coefficient_per_m(m_complex, wl_nm):
    """Bulk absorption coefficient 4*pi*k/lambda in 1/m."""
    return 4 * np.pi * np.imag(m_complex) / (np.asarray(wl_nm) * 1e-9)
