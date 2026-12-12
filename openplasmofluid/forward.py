"""Forward operator F(design) = stage4(stage3(stage2(stage1(design)))).

Design schema (plain dict, JSON-serialisable):
{
  "species": [ {"material": "ITO", "r0_nm": 10, "f_v": 2e-6, "sigma_g": 1.2,
                "shell_material": null, "t_shell_nm": 0, "n_e_cm3": 1e21}, ... ],
  "L_mm": 10.0,
  "base_fluid": "water"
}
"""
from __future__ import annotations

import time

from .ensemble import Species, bulk_optics
from .grid import WAVELENGTH_NM
from .metrics import compute_metrics
from .transport import slab

from . import __version__  # noqa: F401  (single source of truth, v0.7)


def forward(design: dict, tier: str = "adding_doubling", solar: str = "AM1.5G", n_nodes: int = 9) -> dict:
    t0 = time.perf_counter()
    species = [Species(**s) for s in design.get("species", [])]
    optics = bulk_optics(species, WAVELENGTH_NM, design.get("base_fluid", "water"), n_nodes)
    spectra = slab(optics, design["L_mm"], tier=tier)
    metrics = compute_metrics(spectra, solar)
    return {
        "wl_nm": WAVELENGTH_NM,
        "optics": optics,
        "spectra": spectra,
        "metrics": metrics,
        "provenance": {"version": __version__, "tier": tier, "solar": solar,
                       "n_nodes": n_nodes, "seconds": time.perf_counter() - t0},
    }
