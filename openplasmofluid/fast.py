"""Fast reference engine: the reference forward model for many designs at once.

    from openplasmofluid.fast import forward_batch
    results = forward_batch(designs, n_nodes=9, device="cuda")   # list of forward() dicts

Same physics, same numbers as openplasmofluid.forward.forward (agreement ~1e-12):
  stage 1-2  exact PyTorch ports (openplasmofluid.diff): Mie / BHCOAT / Kuwata spheroids, Drude and
             size-dependent damping, log-normal quadrature, run per design without autograd
  stage 3    adding-doubling for all designs x wavelengths in one batched call
             (transport.ad_torch, an exact port of the iadpython path)
  stage 4    the reference compute_metrics
Only the adding_doubling tier is accelerated; other tiers fall back to forward().
Requires PyTorch. On a GPU, stage 3 and the series evaluations run on the device.
"""
from __future__ import annotations

from .parallel import safe_pool
import time

import numpy as np

from .forward import __version__, forward
from .grid import WAVELENGTH_NM
from .metrics import compute_metrics
from .transport import SlabSpectra


def available():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _species_t(sp, torch):
    F64 = torch.float64
    out = {"material": sp["material"], "shape": sp.get("shape", "sphere"),
           "shell_material": sp.get("shell_material")}
    for k, default in (("r0_nm", None), ("f_v", None), ("sigma_g", 1.0), ("t_shell_nm", 0.0), ("aspect_ratio", 1.0)):
        out[k] = torch.tensor(float(sp.get(k, default) if sp.get(k, default) is not None else default), dtype=F64)
    if sp.get("n_e_cm3"):
        out["n_e_cm3"] = float(sp["n_e_cm3"])
    return out


def optics_batch(designs, n_nodes=9):
    """Stages 1-2 for each design: arrays (n_designs, n_wl) of tau-ready quantities."""
    import torch
    from .diff import forward_torch as ft
    ka, ks, g, kap, L = [], [], [], [], []
    with torch.no_grad():
        for d in designs:
            if d.get("base_fluid", "water") != "water":
                raise ValueError("fast engine supports the water base fluid only")
            sp = [_species_t(s, torch) for s in d.get("species", [])]
            if sp:
                a_, s_, g_, p_, _ = ft.bulk_optics(sp, n_nodes)
            else:
                a_, s_, g_, p_ = ft.KA_WATER.clone(), torch.zeros_like(ft.KA_WATER), torch.zeros_like(ft.KA_WATER), \
                    torch.zeros_like(ft.KA_WATER)
            ka.append(a_.numpy()), ks.append(s_.numpy()), g.append(g_.numpy()), kap.append(p_.numpy())
            L.append(float(d["L_mm"]))
    return np.array(ka), np.array(ks), np.array(g), np.array(kap), np.array(L)


def forward_batch(designs, tier="adding_doubling", solar="AM1.5G", n_nodes=9, device="cpu", n_wall=1.5):
    if tier != "adding_doubling":
        return [forward(d, tier=tier, solar=solar, n_nodes=n_nodes) for d in designs]
    from .diff.forward_torch import N_SLAB
    from .transport.ad_torch import transmit
    t0 = time.perf_counter()
    ka, ks, g, kap, L = optics_batch(designs, n_nodes)
    kext = ka + ks
    tau = kext * L[:, None] * 1e-3
    albedo = np.divide(ks, kext, out=np.zeros_like(kext), where=kext > 0)
    T_hem, R = transmit(tau, albedo, g, n_slab=N_SLAB, n_wall=n_wall, device=device)
    per = (time.perf_counter() - t0) / max(1, len(designs))
    out = []
    for i in range(len(designs)):
        A = np.clip(1.0 - T_hem[i] - R[i], 0.0, 1.0)
        share = np.divide(kap[i], ka[i], out=np.zeros_like(A), where=ka[i] > 0)
        spectra = SlabSpectra(WAVELENGTH_NM, T_hem[i], np.exp(-tau[i]), R[i], A, A * share, tier)
        out.append({"wl_nm": WAVELENGTH_NM, "spectra": spectra, "metrics": compute_metrics(spectra, solar),
                    "provenance": {"version": __version__, "tier": tier, "solar": solar, "n_nodes": n_nodes,
                                   "engine": f"fast:{device}", "seconds": per}})
    return out


# ---------------------------------------------------------------- many designs, many workers
_W = {}


def _winit(n_nodes, quad_pts=None):
    from .parallel import limit_threads
    import torch  # noqa: F401
    limit_threads(1)
    _W["n_nodes"] = n_nodes
    if quad_pts is not None:
        from . import transport
        transport.QUAD_PTS = int(quad_pts)


def _rinit():
    from .parallel import limit_threads
    limit_threads(1)


def _woptics(chunk):
    return optics_batch(chunk, _W["n_nodes"])


def _woptics_transport(chunk):
    """v0.7: stages 1-3 in the worker. With 16 quadrature directions the batched adding-doubling costs
    ~20x the 4-direction version and dominated the run time when done in the parent process only."""
    from .diff.forward_torch import N_SLAB
    from .transport.ad_torch import transmit
    ka, ks, g, kap, L = optics_batch(chunk, _W["n_nodes"])
    kext = ka + ks
    tau = kext * L[:, None] * 1e-3
    albedo = np.divide(ks, kext, out=np.zeros_like(kext), where=kext > 0)
    T_hem, R = transmit(tau, albedo, g, n_slab=N_SLAB)
    return ka, ks, g, kap, L, T_hem, R


def resolve_engine(engine="auto", tier="adding_doubling"):
    if engine == "auto":
        engine = "fast" if (available() and tier == "adding_doubling") else "reference"
    if engine == "fast" and not available():
        raise SystemExit("--engine fast needs PyTorch (pip install torch)")
    return engine


def simulate_many(designs, tier="adding_doubling", solar="AM1.5G", n_nodes=9, engine="auto", workers=4,
                  device="cpu"):
    """forward() for a list of design dicts; returns the list of result dicts.
    engine "fast": stages 1-2 in `workers` processes (PyTorch, CPU), stage 3 for all designs
    in one batch on `device`; "reference": forward() in a process pool; "auto": fast when
    PyTorch is installed and the tier is adding_doubling."""
    engine = resolve_engine(engine, tier)
    if not designs:
        return []
    if engine == "reference" or tier != "adding_doubling":
        from functools import partial
        if workers <= 1:
            return [forward(d, tier=tier, solar=solar, n_nodes=n_nodes) for d in designs]
        with safe_pool(None, workers, initializer=_rinit) as p:
            return p.map(partial(forward, tier=tier, solar=solar, n_nodes=n_nodes), designs, chunksize=4)
    from .diff.forward_torch import N_SLAB
    from .transport.ad_torch import transmit
    t0 = time.perf_counter()
    # worker processes pay ~2-3 s of start-up (spawn + PyTorch import): only worth it for big batches
    if workers > 1 and len(designs) >= 400:
        from . import transport
        size = int(np.ceil(len(designs) / (workers * 4)))
        chunks = [designs[i:i + size] for i in range(0, len(designs), size)]
        from .parallel import single_thread_env
        in_worker = device == "cpu"          # on a GPU, stage 3 stays in the parent, on the device
        with single_thread_env(), safe_pool("spawn", workers, initializer=_winit,
                                                            initargs=(n_nodes, transport.QUAD_PTS)) as p:
            parts = p.map(_woptics_transport if in_worker else _woptics, chunks)
        cols = [np.concatenate(x) for x in zip(*parts)]
        ka, ks, g, kap, L = cols[:5]
        kext = ka + ks
        tau = kext * L[:, None] * 1e-3
        if in_worker:
            T_hem, R = cols[5], cols[6]
        else:
            albedo = np.divide(ks, kext, out=np.zeros_like(kext), where=kext > 0)
            T_hem, R = transmit(tau, albedo, g, n_slab=N_SLAB, device=device)
    else:
        ka, ks, g, kap, L = optics_batch(designs, n_nodes)
        kext = ka + ks
        tau = kext * L[:, None] * 1e-3
        albedo = np.divide(ks, kext, out=np.zeros_like(kext), where=kext > 0)
        T_hem, R = transmit(tau, albedo, g, n_slab=N_SLAB, device=device)
    per = (time.perf_counter() - t0) / len(designs)
    out = []
    for i in range(len(designs)):
        A = np.clip(1.0 - T_hem[i] - R[i], 0.0, 1.0)
        share = np.divide(kap[i], ka[i], out=np.zeros_like(A), where=ka[i] > 0)
        spectra = SlabSpectra(WAVELENGTH_NM, T_hem[i], np.exp(-tau[i]), R[i], A, A * share, tier)
        out.append({"wl_nm": WAVELENGTH_NM, "spectra": spectra, "metrics": compute_metrics(spectra, solar),
                    "provenance": {"version": __version__, "tier": tier, "solar": solar, "n_nodes": n_nodes,
                                   "engine": f"fast:{device}", "seconds": per}})
    return out
