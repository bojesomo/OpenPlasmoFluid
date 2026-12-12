"""Stage 3: radiative transfer through the filled roof channel.

Tiers (select with slab(..., tier=...)):
  "beer_lambert"     internal ballistic transmittance; scattered light counted as lost.
  "adding_doubling"  iadpython adding-doubling, Henyey-Greenstein phase function,
                     fluid slab between non-absorbing glass walls in air. DEFAULT.
  "monte_carlo"      photon Monte Carlo reference, index-matched slab only in v0.1
                     (used to cross-check adding-doubling; see tests).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ensemble import BulkOptics

# v0.7: angular quadrature points of the adding-doubling solver (reference and PyTorch port).
# iadpython's default of 4 points underestimates T by up to ~0.009 for strongly forward-scattering,
# nearly conservative slabs; 16 points agree with Monte Carlo (glass walls) within its noise
# (experiments/verify.py). Set before simulating; stored in dataset provenance.
QUAD_PTS = 16


@dataclass
class SlabSpectra:
    wl_nm: np.ndarray
    T_hem: np.ndarray   # total transmittance (direct + diffuse)
    T_dir: np.ndarray   # internal ballistic transmittance (no walls)
    R: np.ndarray       # total reflectance
    A: np.ndarray       # absorptance = 1 - T_hem - R
    A_particles: np.ndarray  # share of A absorbed by particles (by kappa ratio)
    tier: str


def slab(optics: BulkOptics, L_mm: float, tier: str = "adding_doubling", n_wall: float = 1.5) -> SlabSpectra:
    kext = optics.kappa_a + optics.kappa_s
    tau = kext * L_mm * 1e-3
    albedo = np.divide(optics.kappa_s, kext, out=np.zeros_like(kext), where=kext > 0)
    T_dir = np.exp(-tau)
    if tier == "beer_lambert":
        from .beer_lambert import transmit
        T_hem, R = transmit(tau)
    elif tier == "adding_doubling":
        from .adding_doubling import transmit
        T_hem, R = transmit(tau, albedo, optics.g, n_slab=float(np.mean(optics.n_fluid)), n_wall=n_wall, L_mm=L_mm)
    elif tier == "monte_carlo":
        from .monte_carlo import transmit
        T_hem, R = transmit(tau, albedo, optics.g)
    else:
        raise ValueError(f"unknown tier {tier!r}")
    A = np.clip(1.0 - T_hem - R, 0.0, 1.0)
    share = np.divide(optics.kappa_a_particles, optics.kappa_a, out=np.zeros_like(A), where=optics.kappa_a > 0)
    return SlabSpectra(optics.wl_nm, T_hem, T_dir, R, A, A * share, tier)
