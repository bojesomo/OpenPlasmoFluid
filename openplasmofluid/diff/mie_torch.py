"""Mie (homogeneous sphere) and BHCOAT (core-shell) series in PyTorch, vectorised over
wavelengths and quadrature nodes. Indices m = n + i k (k >= 0), relative to the host.
Return efficiencies Qext, Qsca and asymmetry g with autodiff through every input."""
from __future__ import annotations

import torch


def _nstop(y):
    ymax = float(y.detach().abs().max())
    return int(ymax + 4.0 * ymax ** (1.0 / 3.0) + 2.0)


def _efficiencies(an, bn, y):
    """an, bn: (N, ...) stacked orders; y: size parameter of the outer sphere."""
    N = an.shape[0]
    n = torch.arange(1, N + 1, dtype=y.dtype, device=y.device).reshape(-1, *[1] * (an.dim() - 1))
    qext = 2.0 / y ** 2 * ((2 * n + 1) * (an.real + bn.real)).sum(0)
    qsca = 2.0 / y ** 2 * ((2 * n + 1) * (an.abs() ** 2 + bn.abs() ** 2)).sum(0)
    n1 = n[:-1]
    t1 = ((n1 * (n1 + 2) / (n1 + 1)) * (an[:-1] * an[1:].conj() + bn[:-1] * bn[1:].conj()).real).sum(0)
    t2 = ((2 * n + 1) / (n * (n + 1)) * (an * bn.conj()).real).sum(0)
    g = 4.0 / (y ** 2 * qsca.clamp_min(1e-300)) * (t1 + t2)
    return qext, qsca, g


def _grouped(fn, size_param, *args):
    """Evaluate fn on groups of elements that share the same number of series terms, as
    the per-wavelength reference does: a common (larger) order count would push the upward
    Riccati-Bessel recurrences into overflow at long wavelengths. 1-D inputs."""
    nst = (size_param.detach() + 4.0 * size_param.detach() ** (1.0 / 3.0) + 2.0).long()
    outs = [None] * 3
    order, parts = [], []
    for v in torch.unique(nst):
        idx = (nst == v).nonzero().flatten()
        order.append(idx)
        parts.append(fn(*[a[idx] for a in args]))
    perm = torch.argsort(torch.cat(order))
    for k in range(3):
        outs[k] = torch.cat([p[k] for p in parts])[perm]
    return tuple(outs)


def sphere(m, x):
    """Homogeneous sphere, 1-D over wavelengths: returns (Qext, Qsca, g)."""
    return _grouped(_sphere, x, m, x)


def core_shell(m1, m2, x, y):
    """Coated sphere, 1-D over wavelengths: returns (Qext, Qsca, g)."""
    return _grouped(_core_shell, y, m1, m2, x, y)


def _sphere(m, x):
    """Homogeneous sphere (Bohren & Huffman BHMIE). m complex, x real, same shape."""
    nmax = _nstop(x)
    m = m.to(torch.complex128)
    mx = m * x
    nmx = max(nmax, int(float(mx.detach().abs().max()))) + 16
    # logarithmic derivative D_n(mx) by downward recurrence
    D = [None] * (nmx + 1)
    d = torch.zeros_like(mx)
    for n in range(nmx, 0, -1):
        d = n / mx - 1.0 / (d + n / mx)
        D[n - 1] = d                       # D_{n-1}
    psi0, psi1 = torch.cos(x), torch.sin(x)
    chi0, chi1 = -torch.sin(x), torch.cos(x)
    xi1 = torch.complex(psi1, -chi1)
    an, bn = [], []
    for n in range(1, nmax + 1):
        psi = (2 * n - 1) * psi1 / x - psi0
        chi = (2 * n - 1) * chi1 / x - chi0
        xi = torch.complex(psi, -chi)
        Dn = D[n]
        an.append(((Dn / m + n / x) * psi - psi1) / ((Dn / m + n / x) * xi - xi1))
        bn.append(((m * Dn + n / x) * psi - psi1) / ((m * Dn + n / x) * xi - xi1))
        psi0, psi1, chi0, chi1, xi1 = psi1, psi, chi1, chi, xi
    return _efficiencies(torch.stack(an), torch.stack(bn), x)


def _core_shell(m1, m2, x, y):
    """Coated sphere (Bohren & Huffman BHCOAT). x = k r_core, y = k r_shell (real);
    m1, m2 core and shell indices relative to the host (complex)."""
    nstop = _nstop(y)
    m1, m2 = m1.to(torch.complex128), m2.to(torch.complex128)
    x1, x2, y2 = m1 * x, m2 * x, m2 * y
    refrel = m2 / m1
    cot = lambda z: torch.cos(z) / torch.sin(z)
    d0x1, d0x2, d0y2 = cot(x1), cot(x2), cot(y2)
    psi0y, psi1y = torch.cos(y), torch.sin(y)
    chi0y, chi1y = -torch.sin(y), torch.cos(y)
    xi1y = torch.complex(psi1y, -chi1y)
    chi0y2, chi1y2 = -torch.sin(y2), torch.cos(y2)
    chi0x2, chi1x2 = -torch.sin(x2), torch.cos(x2)
    an, bn = [], []
    tol = 1e-8
    flag = torch.zeros(x.shape, dtype=torch.bool, device=x.device)   # BHCOAT's iflag, per element
    zero = torch.zeros_like(x1)
    one = torch.ones_like(x1)
    brack = crack = zero
    for n in range(1, nstop + 1):
        psiy = (2 * n - 1) * psi1y / y - psi0y
        chiy = (2 * n - 1) * chi1y / y - chi0y
        xiy = torch.complex(psiy, -chiy)
        d1y2 = 1.0 / (n / y2 - d0y2) - n / y2
        chiy2 = (2 * n - 1) * chi1y2 / y2 - chi0y2
        chipy2 = chi1y2 - n * chiy2 / y2
        # core terms; once an element is flagged they are frozen and fed safe values, so
        # neither the forward pass nor the gradient sees overflowing Riccati-Bessel terms
        c0x2 = torch.where(flag, one, chi0x2)
        c1x2 = torch.where(flag, one, chi1x2)
        e0x1 = torch.where(flag, one, d0x1)
        e0x2 = torch.where(flag, one, d0x2)
        chix2 = (2 * n - 1) * c1x2 / x2 - c0x2
        d1x1 = 1.0 / (n / x1 - e0x1) - n / x1
        d1x2 = 1.0 / (n / x2 - e0x2) - n / x2
        chipx2 = c1x2 - n * chix2 / x2
        ancap = (refrel * d1x1 - d1x2) / (refrel * d1x1 * chix2 - chipx2) / (chix2 * d1x2 - chipx2)
        bncap = (refrel * d1x2 - d1x1) / (refrel * chipx2 - d1x1 * chix2) / (chix2 * d1x2 - chipx2)
        br = ancap * (chiy2 * d1y2 - chipy2)
        cr = bncap * (chiy2 * d1y2 - chipy2)
        small = ((br * chipy2).abs() <= tol * d1y2.abs()) & ((br * chiy2).abs() <= tol) & \
                ((cr * chipy2).abs() <= tol * d1y2.abs()) & ((cr * chiy2).abs() <= tol)
        newflag = flag | small
        brack = torch.where(newflag, zero, br)
        crack = torch.where(newflag, zero, cr)
        dnbar = (d1y2 - brack * chipy2) / (1.0 - brack * chiy2)
        gnbar = (d1y2 - crack * chipy2) / (1.0 - crack * chiy2)
        an.append(((dnbar / m2 + n / y) * psiy - psi1y) / ((dnbar / m2 + n / y) * xiy - xi1y))
        bn.append(((m2 * gnbar + n / y) * psiy - psi1y) / ((m2 * gnbar + n / y) * xiy - xi1y))
        psi0y, psi1y, chi0y, chi1y, xi1y = psi1y, psiy, chi1y, chiy, xiy
        chi0y2, chi1y2, d0y2 = chi1y2, chiy2, d1y2
        chi0x2 = torch.where(flag, chi0x2, chi1x2)
        chi1x2 = torch.where(flag, chi1x2, chix2)
        d0x1 = torch.where(flag, d0x1, d1x1)
        d0x2 = torch.where(flag, d0x2, d1x2)
        flag = newflag
    return _efficiencies(torch.stack(an), torch.stack(bn), y)


def depolarisation(r):
    """Long-axis depolarisation factor of a spheroid with aspect ratio r = a/b (tensor)."""
    rv = float(torch.as_tensor(r).detach())
    if rv > 1.0:
        e2 = 1.0 - 1.0 / r ** 2
        e = e2.sqrt()
        return (1 - e2) / e2 * (-1 + torch.log((1 + e) / (1 - e)) / (2 * e))
    if rv < 1.0:
        e2 = 1.0 / r ** 2 - 1.0
        e = e2.sqrt()
        return (1 + e2) / e2 * (1 - torch.atan(e) / e)
    return r * 0 + 1.0 / 3.0


def spheroid(m, n_host, a_nm, aspect, wl_nm, model: str | None = None, return_ext: bool = False):
    """Randomly oriented spheroid in the dipole limit; returns C_abs, C_sca (m^2) and g = 0.

    Same physics as openplasmofluid.particle.gans.spheroid: by default the Kuwata et al. (2003)
    polarisability (dynamic depolarisation and radiation damping) with C_abs = C_ext - C_sca."""
    from ..particle.gans import SPHEROID_MODEL, kuwata_AB
    model = model or SPHEROID_MODEL
    a = a_nm * 1e-9
    b = a / aspect
    V = 4.0 / 3.0 * torch.pi * a * b * b
    eps, eps_m = m ** 2, n_host ** 2
    k = 2 * torch.pi * n_host / (wl_nm * 1e-9)
    La = depolarisation(aspect)
    Lb = (1 - La) / 2
    cext = torch.zeros_like(wl_nm)
    cabs = torch.zeros_like(wl_nm)
    csca = torch.zeros_like(wl_nm)
    for L, li in ((La, a), (Lb, b), (Lb, b)):
        alpha = V * (eps - eps_m) / (eps_m + L * (eps - eps_m))
        if model == "kuwata":
            lam0 = wl_nm * 1e-9
            x = torch.pi * 2.0 * li / lam0
            A, B = kuwata_AB(L)
            alpha = V / ((L + eps_m / (eps - eps_m)) + A * eps_m * x ** 2 + B * eps_m ** 2 * x ** 4
                         - 1j * 4 * torch.pi ** 2 * eps_m ** 1.5 / 3.0 * V / lam0 ** 3)
            cext = cext + k / 3.0 * alpha.imag
        elif model == "mlwa":
            alpha = alpha / (1.0 - k ** 2 * alpha / (4 * torch.pi * li) - 1j * k ** 3 * alpha / (6 * torch.pi))
            cext = cext + k / 3.0 * alpha.imag
        else:
            cabs = cabs + k / 3.0 * alpha.imag
        csca = csca + k ** 4 / (6 * torch.pi) * alpha.abs() ** 2 / 3.0
    if model in ("kuwata", "mlwa"):
        cabs = cext - csca
    else:
        cext = cabs + csca
    if return_ext:
        return cabs.clamp_min(0.0), csca, torch.zeros_like(wl_nm), cext
    return cabs.clamp_min(0.0), csca, torch.zeros_like(wl_nm)
