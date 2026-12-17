"""Stage 1, fast tier: dipole theory for randomly oriented spheroids.

Static (Gans) polarisability along principal axis i, with semi-axis l_i and depolarisation factor L_i,

  alpha_i = V (eps - eps_m) / (eps_m + L_i (eps - eps_m))          (volume units)

Default model ("kuwata", v0.7): the spheroid polarisability of Kuwata et al. (2003), which adds
size-dependent (dynamic) depolarisation terms fitted to full-wave calculations and radiation damping,

  alpha_i' = V / [ L_i + eps_m/(eps - eps_m) + A(L_i) eps_m x_i^2 + B(L_i) eps_m^2 x_i^4
                   - i (4 pi^2 eps_m^{3/2} / 3) V / lambda0^3 ],    x_i = pi (2 l_i) / lambda0,
  A(L) = -0.4865 L - 1.046 L^2 + 0.8481 L^3,   B(L) = 0.01909 L + 0.1999 L^2 + 0.6077 L^3.

Option "mlwa": the modified long-wavelength approximation (Meier & Wokaun 1983),
alpha_i' = alpha_i / (1 - k^2 alpha_i / (4 pi l_i) - i k^3 alpha_i / (6 pi)).
In both cases the cross-sections follow from the optical theorem, so extinction = absorption + scattering:

  C_ext = (k/3) sum_i Im(alpha_i'),  C_sca = (k^4/(6 pi)) (1/3) sum_i |alpha_i'|^2,  C_abs = C_ext - C_sca.

Legacy model ("quasistatic", v0.1-0.6) used C_abs = (k/3) sum Im(alpha_i) and the same C_sca without
radiation damping. That is accurate only for x = k l_max << 1 and low-loss metals violate it badly:
for a 25 nm silver sphere it overestimates the resonant extinction about five-fold compared with Mie
theory (see experiments/verify.py). In the sphere limit the Kuwata model agrees with Mie extinction to within
about 2% (Au, Cu) and 6% (Ag) up to 30 nm radius. Prolate spheroids model rods, oblate spheroids plates; g = 0
(dipole scattering).

References: Bohren & Huffman (1983) ch. 5; Kuwata, Tamaru, Esumi & Miyano, Appl. Phys. Lett. 83,
4625 (2003); Meier & Wokaun, Opt. Lett. 8, 581 (1983).
"""
from __future__ import annotations

import numpy as np


def depolarisation_factors(aspect_ratio: float):
    """(L_long, L_short, L_short) for a spheroid with aspect_ratio = a/b.

    aspect_ratio > 1: prolate (rod-like, a is the symmetry semi-axis).
    aspect_ratio < 1: oblate (plate-like). aspect_ratio == 1: sphere (1/3 each).
    """
    r = float(aspect_ratio)
    if abs(r - 1.0) < 1e-9:
        return np.array([1 / 3, 1 / 3, 1 / 3])
    if r > 1.0:
        e2 = 1.0 - 1.0 / r**2
        e = np.sqrt(e2)
        La = (1 - e2) / e2 * (-1 + np.log((1 + e) / (1 - e)) / (2 * e))
    else:
        e2 = 1.0 / r**2 - 1.0  # oblate
        e = np.sqrt(e2)
        La = (1 + e2) / e2 * (1 - np.arctan(e) / e)
    Lb = (1 - La) / 2
    return np.array([La, Lb, Lb])


def semi_axes(a: float, aspect_ratio: float):
    """Semi-axes (l_a, l_b, l_b) matching depolarisation_factors: a is the symmetry semi-axis."""
    b = a / aspect_ratio
    return np.array([a, b, b])


def damping_radius(a, b, xp=np):
    """v0.7: radius used for surface (size) damping of a spheroid with symmetry
    semi-axis a and equatorial semi-axes b, b. Coronado & Schatz (J. Chem. Phys. 119, 3926, 2003):
    the effective mean free path is L_eff = 4V/S; the sphere convention gamma = gamma_bulk + A v_F / r
    then uses r_eff = 3V/S, which equals r for a sphere. v0.6 used min(a, b), which over-damps
    elongated particles. xp: numpy or torch."""
    big, small = xp.maximum(a, b), xp.minimum(a, b)
    e = xp.sqrt(xp.clip(1 - (small / big) ** 2, 1e-12, 1.0))
    if xp is np:
        prolate = a >= b
        f = np.where(prolate, np.arcsin(e) / e * (a / b), (1 - e ** 2) / e * np.arctanh(np.minimum(e, 1 - 1e-15)))
    else:
        prolate = a >= b
        f = xp.where(prolate, xp.asin(e) / e * (a / b), (1 - e ** 2) / e * xp.atanh(xp.clamp(e, max=1 - 1e-15)))
    S = 2 * np.pi * b ** 2 * (1 + f)
    V = 4.0 / 3.0 * np.pi * a * b ** 2
    return 3 * V / S


SPHEROID_MODEL = "kuwata"   # package default; "mlwa" and "quasistatic" are kept for ablations


def kuwata_AB(L):
    return (-0.4865 * L - 1.046 * L**2 + 0.8481 * L**3,
            0.01909 * L + 0.1999 * L**2 + 0.6077 * L**3)


def spheroid(m_particle, n_host, a_nm: float, aspect_ratio: float, wl_nm, model: str | None = None,
             return_ext: bool = False):
    """Randomly oriented spheroid with symmetry semi-axis a_nm and a/b = aspect_ratio.

    Returns (C_abs, C_sca, g) in m^2 over wl_nm; g is returned as zeros.
    model: "kuwata" (default), "mlwa", or "quasistatic" (legacy v0.1-0.6 behaviour).
    return_ext: also return the unclipped C_ext (for energy-conservation tests).
    """
    model = model or SPHEROID_MODEL
    wl_nm = np.asarray(wl_nm, dtype=float)
    m_particle = np.asarray(m_particle, dtype=complex)
    n_host = np.broadcast_to(np.real(np.asarray(n_host)).astype(float), wl_nm.shape)
    a = a_nm * 1e-9
    axes = semi_axes(a, aspect_ratio)
    V = 4.0 / 3.0 * np.pi * axes[0] * axes[1] * axes[2]
    eps = m_particle**2
    eps_m = n_host**2
    k = 2 * np.pi * n_host / (wl_nm * 1e-9)
    Ls = depolarisation_factors(aspect_ratio)
    c_ext = np.zeros_like(wl_nm)
    c_abs = np.zeros_like(wl_nm)
    c_sca = np.zeros_like(wl_nm)
    for L, li in zip(Ls, axes):
        alpha = V * (eps - eps_m) / (eps_m + L * (eps - eps_m))
        if model == "kuwata":
            lam0 = wl_nm * 1e-9
            x = np.pi * 2.0 * li / lam0
            A, B = kuwata_AB(L)
            alpha = V / ((L + eps_m / (eps - eps_m)) + A * eps_m * x**2 + B * eps_m**2 * x**4
                         - 1j * 4 * np.pi**2 * eps_m**1.5 / 3.0 * V / lam0**3)
            c_ext += k / 3.0 * np.imag(alpha)
        elif model == "mlwa":
            alpha = alpha / (1.0 - k**2 * alpha / (4 * np.pi * li) - 1j * k**3 * alpha / (6 * np.pi))
            c_ext += k / 3.0 * np.imag(alpha)
        elif model == "quasistatic":
            c_abs += k / 3.0 * np.imag(alpha)
        else:
            raise ValueError(f"unknown spheroid model {model!r}")
        c_sca += k**4 / (6 * np.pi) * np.abs(alpha) ** 2 / 3.0
    if model in ("kuwata", "mlwa"):
        c_abs = c_ext - c_sca
    else:
        c_ext = c_abs + c_sca
    if return_ext:
        return np.maximum(c_abs, 0.0), c_sca, np.zeros_like(wl_nm), c_ext
    return np.maximum(c_abs, 0.0), c_sca, np.zeros_like(wl_nm)


def volume_equivalent_radius(a_nm: float, aspect_ratio: float) -> float:
    b = a_nm / aspect_ratio
    return (a_nm * b * b) ** (1 / 3)
