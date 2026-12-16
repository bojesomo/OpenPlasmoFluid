"""Stage 2: ensemble averaging and bulk optical coefficients.

A Species is one particle population. Its size distribution is log-normal in the
core (or sphere) radius with median r0 and geometric standard deviation sigma_g;
shell thickness is held fixed across the distribution. Averages use
Gauss-Hermite quadrature in ln r.

Bulk coefficients (1/m):
  kappa_a = kappa_basefluid + sum_s N_s <C_abs,s>
  kappa_s = sum_s N_s <C_sca,s>
  g       = sum_s N_s <C_sca,s g_s> / kappa_s
with N_s = f_v,s / <V_p,s>, i.e. f_v is the particle volume fraction.
Independent scattering is assumed: valid for dilute, non-aggregated fluids.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from .grid import WAVELENGTH_NM
from .materials import absorption_coefficient_per_m, particle_index, water_index
from .particle.gans import damping_radius, spheroid
from .particle.mie import core_shell, sphere


@dataclass
class Species:
    material: str                      # sphere or core material
    r0_nm: float                       # median sphere / core radius
    f_v: float                         # particle volume fraction (incl. shell)
    sigma_g: float = 1.0               # geometric std of radius (1.0 = monodisperse)
    shell_material: str | None = None  # None -> homogeneous sphere
    t_shell_nm: float = 0.0
    n_e_cm3: float | None = None       # carrier density for Drude materials
    shape: str = "sphere"              # "sphere" or "spheroid" (Kuwata dipole spheroid; r0_nm = symmetry semi-axis)
    aspect_ratio: float = 1.0          # spheroid a/b (>1 rods, <1 plates)

    def to_dict(self):
        return asdict(self)


def _radius_nodes(r0, sigma_g, n_nodes):
    if sigma_g <= 1.0 + 1e-9:
        return np.array([r0]), np.array([1.0])
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)  # weight exp(-x^2/2)
    w = w / w.sum()
    return r0 * np.exp(np.log(sigma_g) * x), w


def species_cross_sections(sp: Species, wl_nm=WAVELENGTH_NM, n_host=None, n_nodes: int = 9):
    """Number-averaged <C_abs>, <C_sca>, <C_sca*g> (m^2) and <V> (m^3)."""
    if n_host is None:
        n_host = water_index(wl_nm).real
    radii, weights = _radius_nodes(sp.r0_nm, sp.sigma_g, n_nodes)
    ca = np.zeros_like(wl_nm, dtype=float)
    cs = np.zeros_like(ca)
    csg = np.zeros_like(ca)
    vol = 0.0
    skipped = 0.0
    for r, w in zip(radii, weights):
        if r <= 0.3:
            continue
        if sp.shape == "spheroid":
            b = r / sp.aspect_ratio
            m = particle_index(sp.material, wl_nm, radius_nm=float(damping_radius(r, b)), n_e_cm3=sp.n_e_cm3)
            a, s, g = spheroid(m, n_host, r, sp.aspect_ratio, wl_nm)
            ca += w * a
            cs += w * s
            csg += w * s * g
            vol += w * (4.0 / 3.0) * np.pi * (r * 1e-9) * (b * 1e-9) ** 2
            continue
        if sp.shell_material is None:
            # size correction uses the particle radius (mean free path limit)
            m = particle_index(sp.material, wl_nm, radius_nm=r, n_e_cm3=sp.n_e_cm3)
            a, s, g = sphere(m, n_host, r, wl_nm)
            r_out = r
        else:
            m_c = particle_index(sp.material, wl_nm, radius_nm=r, n_e_cm3=sp.n_e_cm3)
            # a metal shell's electron mean free path is limited by its thickness
            m_s = particle_index(sp.shell_material, wl_nm, radius_nm=max(sp.t_shell_nm, 0.5), n_e_cm3=sp.n_e_cm3)
            a, s, g = core_shell(m_c, m_s, n_host, r, sp.t_shell_nm, wl_nm)
            r_out = r + sp.t_shell_nm
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(s)) and np.all(np.isfinite(g))):
                # The coated-sphere series loses precision for metal shells on cores of several hundred nm,
                # which only the outermost nodes of a fine quadrature reach (e.g. node 15 of 15 at
                # sigma_g = 1.4). Such a node carries a negligible weight; it is dropped and the weights are
                # renormalised. A node with real weight that fails is an error.
                if w > 1e-3:
                    raise ValueError(f"coated-sphere series failed at core radius {r:.1f} nm "
                                     f"(weight {w:.2e}) for {sp.material}@{sp.shell_material}")
                skipped += w
                continue
        ca += w * a
        cs += w * s
        csg += w * s * g
        vol += w * (4.0 / 3.0) * np.pi * (r_out * 1e-9) ** 3
    if skipped > 0:
        k = 1.0 / (1.0 - skipped)
        ca, cs, csg, vol = ca * k, cs * k, csg * k, vol * k
    return ca, cs, csg, vol


@dataclass
class BulkOptics:
    wl_nm: np.ndarray
    kappa_a: np.ndarray            # total absorption coefficient, 1/m
    kappa_s: np.ndarray            # scattering coefficient, 1/m
    g: np.ndarray                  # asymmetry parameter
    kappa_a_particles: np.ndarray  # particle-only absorption, 1/m
    kappa_a_fluid: np.ndarray      # base-fluid absorption, 1/m
    n_fluid: np.ndarray            # real index of the base fluid
    per_species: list = field(default_factory=list)


def bulk_optics(species: list[Species], wl_nm=WAVELENGTH_NM, base_fluid: str = "water", n_nodes: int = 9) -> BulkOptics:
    if base_fluid != "water":
        raise NotImplementedError("v0 supports base_fluid='water' only")
    m_bf = water_index(wl_nm)
    n_host = m_bf.real
    ka_bf = absorption_coefficient_per_m(m_bf, wl_nm)
    total_fv = sum(sp.f_v for sp in species)
    ka_bf = ka_bf * (1.0 - total_fv)
    ka_p = np.zeros_like(ka_bf)
    ks = np.zeros_like(ka_bf)
    ksg = np.zeros_like(ka_bf)
    per = []
    for sp in species:
        ca, cs, csg, vol = species_cross_sections(sp, wl_nm, n_host, n_nodes)
        N = sp.f_v / vol
        ka_p += N * ca
        ks += N * cs
        ksg += N * csg
        per.append(dict(N_per_m3=N, C_abs=ca, C_sca=cs))
    g = np.divide(ksg, ks, out=np.zeros_like(ks), where=ks > 0)
    return BulkOptics(wl_nm, ka_bf + ka_p, ks, g, ka_p, ka_bf, n_host, per)
