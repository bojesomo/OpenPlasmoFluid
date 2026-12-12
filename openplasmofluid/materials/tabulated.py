"""Tabulated optical constants (refractiveindex.info database, CC0). See package docstring for sources."""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares

from ..grid import omega_from_nm

TABLES = Path(__file__).parent / "tables"

def _read_rii_yaml(path: Path):
    doc = yaml.safe_load(path.read_text())
    entry = doc["DATA"][0]
    if entry["type"] == "tabulated nk":
        arr = np.array([[float(v) for v in line.split()] for line in entry["data"].strip().splitlines()])
        return ("table", arr[:, 0] * 1000.0, arr[:, 1], arr[:, 2])
    if entry["type"] in ("formula 1", "formula 4"):
        coeffs = [float(c) for c in entry["coefficients"].split()]
        rng = [float(v) * 1000.0 for v in entry["wavelength_range"].split()]
        return (entry["type"], coeffs, rng)
    raise ValueError(f"unsupported entry type {entry['type']}")


# v0.7: alternative optical constants for the high-fidelity mismatch task T1H and sensitivity studies.
# set_optics("alt") (openplasmofluid.materials) switches noble metals to these tables.
ALT_TABLES = {"Au": "Au_Olmon2012sc.yml",      # Olmon et al., Phys. Rev. B 86, 235147 (2012), single crystal
              "Ag": "Ag_Yang2015.yml",         # Yang et al., Phys. Rev. B 91, 235137 (2015)
              "Cu": "Cu_McPeak2015.yml"}       # McPeak et al., ACS Photonics 2, 326 (2015)
OPTICS = {"set": "default"}


def _table(name: str):
    if OPTICS["set"] == "alt" and name in ALT_TABLES:
        return _table_file(ALT_TABLES[name])
    return _table_named(name)


@functools.lru_cache(maxsize=None)
def _table_file(fname: str):
    return _read_rii_yaml(TABLES / fname)


@functools.lru_cache(maxsize=None)
def _table_named(name: str):
    files = {
        "Au": "Au_Johnson1972.yml",
        "Ag": "Ag_Johnson1972.yml",
        "Cu": "Cu_Johnson1972.yml",
        "H2O": "H2O_Segelstein1981.yml",
        "SiO2": "SiO2_Malitson1965.yml",
        # v0.7: Siefke et al. 2016 (ALD film, 120 nm - 125 um, n and k) replaces DeVore 1951 (rutile, 430-1530 nm,
        # no absorption), so that the 300-2500 nm grid is covered without extrapolation and UV absorption is kept
        "TiO2": "TiO2_Siefke2016.yml",
        "TiO2_DeVore": "TiO2_Devore1951.yml",
    }
    return _read_rii_yaml(TABLES / files[name])


def drude_eps(omega, eps_inf, wp, gamma):
    return eps_inf - wp**2 / (omega**2 + 1j * gamma * omega)


def _metal_ir_fit(name: str):
    return _metal_ir_fit_set(name, OPTICS["set"])


@functools.lru_cache(maxsize=None)
def _metal_ir_fit_set(name: str, optics_set: str):
    """Drude fit to J&C data between 1000 nm and the table end, for extrapolation."""
    _, wl, n, k = _table(name)
    sel = wl >= 1000.0
    om = omega_from_nm(wl[sel])
    eps = (n[sel] + 1j * k[sel]) ** 2

    def resid(p):
        e = drude_eps(om, p[0], p[1] * 1e16, p[2] * 1e14)
        return np.concatenate([(e.real - eps.real) / np.abs(eps), (e.imag - eps.imag) / np.abs(eps)])

    sol = least_squares(resid, x0=[5.0, 1.3, 1.0], bounds=([1, 0.1, 0.01], [20, 5, 50]))
    return sol.x[0], sol.x[1] * 1e16, sol.x[2] * 1e14


def tabulated_index(name: str, wl_nm) -> np.ndarray:
    wl_nm = np.asarray(wl_nm, dtype=float)
    t = _table(name)
    if t[0] == "table":
        _, wl, n, k = t
        n_i = np.interp(wl_nm, wl, n)
        # interpolate k in log space where it spans decades (water)
        k_i = np.exp(np.interp(wl_nm, wl, np.log(np.maximum(k, 1e-30))))
        m = n_i + 1j * k_i
        if name in ("Au", "Ag", "Cu"):
            beyond = wl_nm > wl.max()
            if np.any(beyond):
                eps_inf, wp, g = _metal_ir_fit(name)
                m[beyond] = np.sqrt(drude_eps(omega_from_nm(wl_nm[beyond]), eps_inf, wp, g))
        return m
    kind, coeffs, rng = t
    lam = np.clip(wl_nm, rng[0], rng[1]) / 1000.0  # um
    l2 = lam**2
    if kind == "formula 1":  # Sellmeier
        n2 = 1 + coeffs[0]
        for i in range(1, len(coeffs), 2):
            n2 = n2 + coeffs[i] * l2 / (l2 - coeffs[i + 1] ** 2)
    else:  # formula 4 (Devore TiO2): n^2 = A + B/(l^2 - C)
        n2 = coeffs[0] + coeffs[1] * l2 ** coeffs[2] / (l2 - coeffs[3] ** coeffs[4])
    return np.sqrt(n2) + 0j
