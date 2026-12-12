"""Stage 4: greenhouse metrics, weighted by an incident solar spectrum.

Default spectrum: ASTM G173-03 global tilt (AM1.5G, 1000 W/m^2), via pvlib.
Spectra on the 10 nm grid are interpolated onto the solar spectrum's native
grid before integrating. Photon-weighted metrics weight by E(lambda)*lambda.
Only 300-2500 nm is integrated (about 97% of AM1.5G energy).
"""
from __future__ import annotations

import numpy as np

from .grid import C, H, N_A
from .solar import solar_spectrum
from .transport import SlabSpectra


def _band(wl, y, lo, hi):
    sel = (wl >= lo) & (wl <= hi)
    return np.trapezoid(y[sel], wl[sel])


def compute_metrics(sp: SlabSpectra, solar: str = "AM1.5G") -> dict:
    wl, E = solar_spectrum(solar)
    T = np.interp(wl, sp.wl_nm, sp.T_hem)
    A = np.interp(wl, sp.wl_nm, sp.A)
    Ap = np.interp(wl, sp.wl_nm, sp.A_particles)
    photons = E * wl * 1e-9 / (H * C)              # photons m^-2 s^-1 nm^-1
    pT = photons * T

    par_in = _band(wl, photons, 400, 700)
    par_out = _band(wl, pT, 400, 700)
    out = {
        "T_PAR": par_out / par_in,
        "PPFD_umol": par_out / N_A * 1e6,          # umol m^-2 s^-1 under the given spectrum
        # extended PAR 400-750 nm (Zhen, van Iersel & Bugbee 2021): far-red photons are photosynthetically active
        "T_ePAR": _band(wl, pT, 400, 750) / _band(wl, photons, 400, 750),
        "T_FR": _band(wl, pT, 700, 750) / _band(wl, photons, 700, 750),
        "blue_frac": _band(wl, pT, 400, 500) / par_out,
        "green_frac": _band(wl, pT, 500, 600) / par_out,
        "red_frac": _band(wl, pT, 600, 700) / par_out,
        "R_FR": _band(wl, pT, 655, 665) / _band(wl, pT, 725, 735),
        "T_UVA": _band(wl, E * T, 300, 400) / _band(wl, E, 300, 400),
        "T_NIR": _band(wl, E * T, 700, 2500) / _band(wl, E, 700, 2500),
        "T_solar": _band(wl, E * T, 300, 2500) / _band(wl, E, 300, 2500),
        "absorbed_W": _band(wl, E * A, 300, 2500),
        "absorbed_particles_W": _band(wl, E * Ap, 300, 2500),
        "transmitted_W": _band(wl, E * T, 300, 2500),
        # v0.7: particle-absorbed optical power split by band (W m^-2). This is optical power absorbed by
        # the particles, not heat delivered by a collector; PAR absorption is a loss for the crop.
        "absorbed_particles_PAR_W": _band(wl, E * Ap, 400, 700),
        "absorbed_particles_FR_W": _band(wl, E * Ap, 700, 750),
        "absorbed_particles_NIR_W": _band(wl, E * Ap, 750, 1350),
        "absorbed_particles_IR_W": _band(wl, E * Ap, 1350, 2500),
    }
    out["absorbed_fluid_W"] = out["absorbed_W"] - out["absorbed_particles_W"]  # water (and glass, if absorbing)
    # selectivity: PAR photons kept per unit of solar energy let in (normalised to 1 for a clear slab)
    out["selectivity"] = out["T_PAR"] / max(out["T_solar"], 1e-12)
    return out
