"""Incident solar spectra for stage 4.

Built in: ASTM G173-03 reference spectra via pvlib ("AM1.5G", "AM1.5D", "AM0").
Site spectra: export a spectrum from SMARTS (Gueymard 2001) or measurements as a
two-column CSV (wavelength nm, irradiance W m^-2 nm^-1) and register it with
register_csv("dubai_june_noon", path); then pass solar="dubai_june_noon".
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

_REGISTRY: dict[str, Path] = {}


def register_csv(name: str, path) -> None:
    _REGISTRY[name] = Path(path)
    solar_spectrum.cache_clear()


@functools.lru_cache(maxsize=None)
def solar_spectrum(name: str = "AM1.5G"):
    """Returns (wl_nm, E in W m^-2 nm^-1) restricted to 300-2500 nm."""
    if name in _REGISTRY:
        arr = np.loadtxt(_REGISTRY[name], delimiter=",", comments="#")
        wl, E = arr[:, 0], arr[:, 1]
        sel = (wl >= 300) & (wl <= 2500)
        return wl[sel], E[sel]
    import pvlib
    s = pvlib.spectrum.get_reference_spectra(standard="ASTM G173-03")
    col = {"AM1.5G": "global", "AM1.5D": "direct", "AM0": "extraterrestrial"}[name]
    wl = s.index.values.astype(float)
    E = s[col].values.astype(float)
    sel = (wl >= 300) & (wl <= 2500)
    return wl[sel], E[sel]


