"""Plain-water reference for T1.

The reference answer to a target spectrum is the best water-only channel:
no particles, channel thickness L chosen from a fine grid to fit the target.
It uses no knowledge of the true design, so it is a fair floor that any
inverse method must beat. Its error is also the target's *contrast*: how far
the target is from anything plain water can produce.
"""
from __future__ import annotations

import functools

import numpy as np

from openplasmofluid.forward import forward

L_GRID_MM = np.round(np.arange(2.0, 20.0 + 1e-9, 0.25), 2)


@functools.lru_cache(maxsize=None)
def water_spectra(tier: str = "adding_doubling", solar: str = "AM1.5G") -> np.ndarray:
    """T_hem of water-only channels on L_GRID_MM, shape (len(L_GRID_MM), n_wavelengths)."""
    return np.stack([forward({"species": [], "L_mm": float(L)}, tier=tier, solar=solar)["spectra"].T_hem
                     for L in L_GRID_MM])


def water_reference(targets: np.ndarray, tier: str = "adding_doubling", solar: str = "AM1.5G",
                    chunk: int = 2048):
    """Best plain-water MAE (= contrast) and the fitted L for each target spectrum."""
    W = water_spectra(tier, solar)
    targets = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    mae = np.empty(len(targets))
    L = np.empty(len(targets))
    for s in range(0, len(targets), chunk):
        err = np.mean(np.abs(targets[s:s + chunk, None, :] - W[None, :, :]), axis=2)
        j = np.argmin(err, axis=1)
        mae[s:s + chunk] = err[np.arange(len(j)), j]
        L[s:s + chunk] = L_GRID_MM[j]
    return mae, L
