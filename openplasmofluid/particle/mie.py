"""Stage 1: single-particle optics for spheres and core-shell spheres.

Homogeneous spheres use miepython (validated library). Core-shell spheres use a
port of Bohren & Huffman's BHCOAT (Absorption and Scattering of Light by Small
Particles, 1983, Appendix B), extended to return the asymmetry parameter g.

All indices are passed in the physics convention m = n + i k (k >= 0).
Returned cross-sections are in m^2.
"""
from __future__ import annotations

import numpy as np
import miepython


def sphere(m_particle, n_host, radius_nm, wl_nm):
    """Homogeneous sphere. Returns (C_abs, C_sca, g) arrays over wl_nm."""
    m_particle = np.asarray(m_particle, dtype=complex)
    wl_nm = np.asarray(wl_nm, dtype=float)
    # miepython uses the engineering convention m = n - i k
    m_eng = np.conj(m_particle)
    qext, qsca, _, g = miepython.efficiencies(m_eng, 2 * radius_nm, wl_nm, n_env=n_host)
    area = np.pi * (radius_nm * 1e-9) ** 2
    qabs = np.maximum(qext - qsca, 0.0)
    return qabs * area, qsca * area, g


def _bhcoat_single(x, y, m1, m2):
    """One wavelength. x = k r_core, y = k r_shell; m1, m2 relative to host (n + ik).

    Returns Qext, Qsca, g.
    """
    tol = 1e-8
    x1, x2, y2 = m1 * x, m2 * x, m2 * y
    refrel = m2 / m1
    nstop = int(y + 4.0 * y ** (1.0 / 3.0) + 2.0)

    d0x1 = np.cos(x1) / np.sin(x1)
    d0x2 = np.cos(x2) / np.sin(x2)
    d0y2 = np.cos(y2) / np.sin(y2)
    psi0y, psi1y = np.cos(y), np.sin(y)
    chi0y, chi1y = -np.sin(y), np.cos(y)
    xi1y = psi1y - 1j * chi1y
    chi0y2, chi1y2 = -np.sin(y2), np.cos(y2)
    chi0x2, chi1x2 = -np.sin(x2), np.cos(x2)

    an_list, bn_list = [], []
    iflag = False
    brack = crack = 0.0
    for n in range(1, nstop + 1):
        rn = float(n)
        psiy = (2 * rn - 1) * psi1y / y - psi0y
        chiy = (2 * rn - 1) * chi1y / y - chi0y
        xiy = psiy - 1j * chiy
        d1y2 = 1.0 / (rn / y2 - d0y2) - rn / y2
        chix2 = (2 * rn - 1) * chi1x2 / x2 - chi0x2
        chiy2 = (2 * rn - 1) * chi1y2 / y2 - chi0y2
        if not iflag:
            d1x1 = 1.0 / (rn / x1 - d0x1) - rn / x1
            d1x2 = 1.0 / (rn / x2 - d0x2) - rn / x2
            chipx2 = chi1x2 - rn * chix2 / x2
            chipy2 = chi1y2 - rn * chiy2 / y2
            ancap = refrel * d1x1 - d1x2
            ancap = ancap / (refrel * d1x1 * chix2 - chipx2)
            ancap = ancap / (chix2 * d1x2 - chipx2)
            brack = ancap * (chiy2 * d1y2 - chipy2)
            bncap = refrel * d1x2 - d1x1
            bncap = bncap / (refrel * chipx2 - d1x1 * chix2)
            bncap = bncap / (chix2 * d1x2 - chipx2)
            crack = bncap * (chiy2 * d1y2 - chipy2)
            a1, a2 = brack * chipy2, brack * chiy2
            a3, a4 = crack * chipy2, crack * chiy2
            if (abs(a1) <= tol * abs(d1y2) and abs(a2) <= tol and
                    abs(a3) <= tol * abs(d1y2) and abs(a4) <= tol):
                brack = crack = 0.0
                iflag = True
        else:
            chipy2 = chi1y2 - rn * chiy2 / y2
        dnbar = (d1y2 - brack * chipy2) / (1.0 - brack * chiy2)
        gnbar = (d1y2 - crack * chipy2) / (1.0 - crack * chiy2)
        an = ((dnbar / m2 + rn / y) * psiy - psi1y) / ((dnbar / m2 + rn / y) * xiy - xi1y)
        bn = ((m2 * gnbar + rn / y) * psiy - psi1y) / ((m2 * gnbar + rn / y) * xiy - xi1y)
        an_list.append(an)
        bn_list.append(bn)
        psi0y, psi1y = psi1y, psiy
        chi0y, chi1y = chi1y, chiy
        xi1y = psi1y - 1j * chi1y
        chi0x2, chi1x2 = chi1x2, chix2
        chi0y2, chi1y2 = chi1y2, chiy2
        if not iflag:
            d0x1, d0x2 = d1x1, d1x2
        d0y2 = d1y2

    an = np.array(an_list)
    bn = np.array(bn_list)
    nn = np.arange(1, an.size + 1)
    qext = 2.0 / y**2 * np.sum((2 * nn + 1) * (an.real + bn.real))
    qsca = 2.0 / y**2 * np.sum((2 * nn + 1) * (np.abs(an) ** 2 + np.abs(bn) ** 2))
    # asymmetry parameter (Bohren & Huffman eq. 4.62)
    t1 = np.sum((nn[:-1] * (nn[:-1] + 2) / (nn[:-1] + 1)) *
                (an[:-1] * np.conj(an[1:]) + bn[:-1] * np.conj(bn[1:])).real)
    t2 = np.sum((2 * nn + 1) / (nn * (nn + 1)) * (an * np.conj(bn)).real)
    g = 4.0 / (y**2 * qsca) * (t1 + t2) if qsca > 0 else 0.0
    return qext, qsca, g


def core_shell(m_core, m_shell, n_host, r_core_nm, t_shell_nm, wl_nm):
    """Core-shell sphere. Returns (C_abs, C_sca, g) arrays over wl_nm."""
    wl_nm = np.asarray(wl_nm, dtype=float)
    m_core = np.broadcast_to(np.asarray(m_core, dtype=complex), wl_nm.shape)
    m_shell = np.broadcast_to(np.asarray(m_shell, dtype=complex), wl_nm.shape)
    n_host = np.broadcast_to(np.asarray(n_host, dtype=float), wl_nm.shape)
    r_out = r_core_nm + t_shell_nm
    qe = np.empty(wl_nm.size)
    qs = np.empty(wl_nm.size)
    gg = np.empty(wl_nm.size)
    for i, wl in enumerate(wl_nm):
        k = 2 * np.pi * n_host[i] / wl
        qe[i], qs[i], gg[i] = _bhcoat_single(k * r_core_nm, k * r_out, m_core[i] / n_host[i], m_shell[i] / n_host[i])
    area = np.pi * (r_out * 1e-9) ** 2
    return np.maximum(qe - qs, 0.0) * area, qs * area, gg
