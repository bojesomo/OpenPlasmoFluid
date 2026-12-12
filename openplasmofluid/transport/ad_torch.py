"""Batched adding-doubling in PyTorch: an exact port of the iadpython code path used by
the reference model, evaluated for many (tau, albedo, g) at once on CPU or GPU.

Scope: what transport.adding_doubling.transmit uses. That is collimated normal incidence,
a homogeneous slab with the same non-absorbing glass slide above and below, the
Henyey-Greenstein phase function with delta-M scaling, and iadpython's default 4
quadrature angles.
  * Angle-only quantities (quadrature, slide boundary arrays, the critical-angle index)
    are taken from iadpython itself, once per (n_slab, n_wall).
  * Everything that depends on the optical properties is ported operation for operation:
    redistribution (hg_legendre), delta-M, starting thickness, IGI/diamond start,
    doubling (double_until / add_layers_basic), add_same_slides and UX1_and_UXU.
    Each element follows its own branch through masks, so the batch reproduces
    iadpython element by element (agreement ~1e-13; see tests/test_fast.py).
Not covered: optical thickness above iadpython's AD_MAX_THICKNESS (1e6), where it
switches to a convergence loop. Such values raise an error.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

F64 = torch.float64
NQ = 4   # legacy module constant; the quadrature actually used is transport.QUAD_PTS (v0.7)


@lru_cache(maxsize=16)
def _constants(n_slab: float, n_wall: float, NQ: int = 4):
    import iadpython as iad
    s = iad.Sample(a=0.5, b=1.0, g=0.0, n=n_slab, n_above=n_wall, n_below=n_wall, quad_pts=NQ)
    s.update_quadrature()
    R01, R10, T01, T10 = iad.boundary_layer(s, top=True)
    k = int(np.min(np.where(s.nu > s.nu_c())))
    P = np.stack([np.polynomial.legendre.legval(s.nu, np.append(np.zeros(j), [1])) for j in range(NQ)])
    return dict(nu=s.nu.copy(), twonuw=s.twonuw.copy(), R01=R01, R10=R10, T01=T01, T10=T10, k=k, P=P, NQ=NQ)


def _T(x):
    return x.transpose(-1, -2)


def _solve_T(A, B):
    """X with X = solve(A, B) for batched A, B (numpy.linalg.solve semantics)."""
    return torch.linalg.solve(A, B)


def _add_layers_basic(R10, T01, R12, R21, T12, T21, C, E):
    A = E - R10 @ C @ R12
    B = _T(_solve_T(_T(A), _T(T12)))
    return B @ R10 @ C @ T21 + R21, B @ T01


def transmit(tau, albedo, g, n_slab=1.33, n_wall=1.5, device="cpu", chunk=None):
    """Total transmittance UT1 and reflectance UR1 for collimated normal incidence.
    tau, albedo, g: arrays of the same shape (NumPy or tensors). Returns NumPy arrays.
    chunk: elements per batch; by default scaled with 1/NQ^2 so that peak memory stays near the
    v0.6 level (200,000 elements at 4 quadrature points, about 12,500 at 16)."""
    import os
    from . import QUAD_PTS
    # OPF_TRANSPORT_DEVICE=cuda sends every batched adding-doubling call (data generation, re-simulation
    # scoring and all exact-simulator baselines) to that device. Results agree with the CPU to ~1e-12.
    device = os.environ.get("OPF_TRANSPORT_DEVICE") or device
    if chunk is None:
        chunk = max(2_000, int(200_000 * 16 / int(QUAD_PTS) ** 2))
        if str(device).startswith("cuda"):
            chunk *= 8
    shape = np.shape(tau)
    a = np.asarray(albedo, float).ravel()
    b = np.asarray(tau, float).ravel()
    gg = np.asarray(g, float).ravel()
    out_t, out_r = np.empty(b.size), np.empty(b.size)
    for s in range(0, b.size, chunk):
        t, r = _transmit_t(torch.as_tensor(a[s:s + chunk], dtype=F64, device=device),
                           torch.as_tensor(b[s:s + chunk], dtype=F64, device=device),
                           torch.as_tensor(gg[s:s + chunk], dtype=F64, device=device),
                           float(n_slab), float(n_wall))
        out_t[s:s + chunk], out_r[s:s + chunk] = t.cpu().numpy(), r.cpu().numpy()
    return out_t.reshape(shape), out_r.reshape(shape)


@torch.no_grad()
def _transmit_t(a, b, g, n_slab, n_wall):
    from iadpython.constants import AD_MAX_THICKNESS
    dev = a.device
    from . import QUAD_PTS
    c = _constants(round(n_slab, 12), round(n_wall, 12), int(QUAD_PTS))
    NQ = c["NQ"]
    nu = torch.as_tensor(c["nu"], dtype=F64, device=dev)
    twonuw = torch.as_tensor(c["twonuw"], dtype=F64, device=dev)
    P = torch.as_tensor(c["P"], dtype=F64, device=dev)                 # (NQ, NQ): P_k(nu_i)
    II = torch.eye(NQ, dtype=F64, device=dev)
    C, E = torch.diag(twonuw), torch.diag(1 / twonuw)
    B = a.shape[0]

    # simple_single_layer_matrices: b <= 0 -> 1e-9
    b = torch.where(b <= 0, torch.full_like(b, 1e-9), b)
    # delta-M
    af = a * g ** NQ
    aM = (a - af) / (1 - af)
    bM = (1 - af) * b
    if bool((bM > AD_MAX_THICKNESS).any()):
        raise ValueError("optical thickness above AD_MAX_THICKNESS: use the iadpython tier")

    # hg_legendre (lower triangle computed, then mirrored, exactly as iadpython)
    hp = torch.ones(B, NQ, NQ, dtype=F64, device=dev)
    hm = torch.ones(B, NQ, NQ, dtype=F64, device=dev)
    gn = g ** NQ
    nz = g != 0
    for k in range(1, NQ):
        chik = (2 * k + 1) * (g ** k - gn) / (1 - gn)
        chik = torch.where(nz, chik, torch.zeros_like(chik))
        pk = P[k]
        temp = chik[:, None, None] * (pk[:, None] * pk[None, :])
        hp = hp + temp
        hm = hm + (-1) ** k * temp
    low = torch.tril(torch.ones(NQ, NQ, dtype=torch.bool, device=dev))
    hp = torch.where(low, hp, _T(hp))
    hm = torch.where(low, hm, _T(hm))

    # starting_thickness: halve until <= nu[0]  (halving is exact in binary floating point)
    d = bM.clone()
    for _ in range(80):
        m = d > nu[0]
        if not bool(m.any()):
            break
        d = torch.where(m, d / 2, d)

    # IGI start
    temp = (aM * d)[:, None, None] / 4 / nu
    R_igi = temp * _T(hm / nu)
    T_igi = temp * _T(hp / nu) + (1 - d[:, None, None] / nu) / twonuw * II
    # diamond start
    w = twonuw / nu / 2
    temp = (aM * d)[:, None, None] * w / 4
    r_hat = temp * _T(hm / nu)
    t_hat = d[:, None, None] / (2 * nu) * II - temp * _T(hp / nu)
    Cm = _solve_T(_T(II + t_hat), _T(r_hat))
    G = 0.5 * _T(II + t_hat - _T(Cm) @ r_hat)
    D = 1 / twonuw * _T(Cm * twonuw)
    R_dia = _T(torch.linalg.solve(G, D)) / twonuw
    T_dia = _T(torch.linalg.solve(G, II.expand(B, NQ, NQ))) / twonuw - _T(II) / twonuw
    use_igi = ((d < 1e-4) | (d < 0.09 * nu[0]))[:, None, None]
    r = torch.where(use_igi, R_igi, R_dia)
    t = torch.where(use_igi, T_igi, T_dia)

    # double_until(b_start=d, b_end=bM)
    bs = d.clone()
    for _ in range(80):
        act = (torch.abs(bM - bs) > 0.00001) & (bM > bs)
        if not bool(act.any()):
            break
        r2, t2 = _add_layers_basic(r, t, r, r, t, t, C, E)
        A3 = act[:, None, None]
        r, t = torch.where(A3, r2, r), torch.where(A3, t2, t)
        bs = torch.where(act, bs * 2, bs)

    # add_same_slides
    R01 = torch.as_tensor(c["R01"], dtype=F64, device=dev)
    R10 = torch.as_tensor(c["R10"], dtype=F64, device=dev)
    T01 = torch.as_tensor(c["T01"], dtype=F64, device=dev)
    T10 = torch.as_tensor(c["T10"], dtype=F64, device=dev)
    X = II - R10 * r
    AXX = _T(_solve_T(X, _T(t)))
    R20 = (AXX * R10) @ t + r
    X = II - R20 * R10
    BXX = _T(_solve_T(_T(X), torch.diag(T10).expand(B, NQ, NQ)))
    T03 = (BXX @ AXX) * T01
    R30 = (BXX @ R20) * T01 + torch.diag(R01 / twonuw ** 2)

    # UX1_and_UXU
    k = c["k"]
    wk = twonuw[k:]
    URx = torch.einsum("i,bij->bj", wk, R30[:, k:, k:])
    UTx = torch.einsum("i,bij->bj", wk, T03[:, k:, k:])
    return UTx[:, -1], URx[:, -1]
