"""Stage 1, reference tier for non-spherical particles: T-matrix method.

NOT IMPLEMENTED in v0.1 (planned for family F3B and F5).

Intended design: a thin wrapper that calls an external T-matrix solver
(e.g. smuthi or treams for single particles; MSTM for clusters, Mackowski &
Mishchenko 2011) and returns orientation-averaged (C_abs, C_sca, g) on the
shared wavelength grid, with the same signature as particle.mie.sphere.
Until then, use particle.gans.spheroid for small rods and plates.
"""
from __future__ import annotations


def spheroid(m_particle, n_host, a_nm, aspect_ratio, wl_nm):  # noqa: D401
    raise NotImplementedError(
        "T-matrix tier is planned for v0.2 (family F3B). "
        "Use openplasmofluid.particle.gans.spheroid for small particles.")


def cluster(m_particle, n_host, positions_nm, radii_nm, wl_nm):
    raise NotImplementedError("Cluster T-matrix (MSTM) is planned for family F5.")
