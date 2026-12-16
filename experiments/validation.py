"""Forward-model validation and dataset statistics reported in the benchmark paper."""
from __future__ import annotations

import time

import numpy as np

from openplasmofluid import design_space as ds
from openplasmofluid.forward import forward
from openplasmofluid.grid import WAVELENGTH_NM as WL
from openplasmofluid.materials import particle_index, water_index

FAMS = ["F1", "F2", "F3A", "F3B", "F4"]
NODES = {"F1": 9, "F2": 7, "F3A": 1, "F3B": 1, "F4": 5}


def run_validation(seed=0):
    from openplasmofluid.particle import gans
    from openplasmofluid.particle.mie import sphere
    from openplasmofluid.transport.adding_doubling import transmit as ad
    from openplasmofluid.transport.monte_carlo import transmit as mc
    rng = np.random.default_rng(seed)
    out = {}
    nh = water_index(WL).real

    # 1. default spheroid model (Kuwata) in the sphere limit vs Mie, small gold spheres
    errs = {}
    for r in (2.0, 5.0, 10.0):
        m = particle_index("Au", WL, radius_nm=r)
        a1 = sphere(m, nh, r, WL)[0]
        a2 = gans.spheroid(m, nh, r, 1.0, WL)[0]
        errs[f"{r:.0f}nm"] = float(np.max(np.abs(a1 - a2)) / a1.max())
    out["gans_vs_mie_maxrel_abs"] = errs

    # 2. Monte Carlo vs adding-doubling, index-matched slab, random optical properties
    tau = 10 ** rng.uniform(-1, 0.7, 30)
    alb = rng.uniform(0.3, 0.99, 30)
    g = rng.uniform(0.0, 0.9, 30)
    Tm, Rm = mc(tau, alb, g, n_photons=40000)
    Ta, Ra = ad(tau, alb, g, n_slab=1.0, n_wall=1.0)
    out["mc_vs_ad"] = {"n_cases": 30, "photons": 40000, "MAE_T": float(np.mean(np.abs(Tm - Ta))),
                       "max_T": float(np.max(np.abs(Tm - Ta))), "MAE_R": float(np.mean(np.abs(Rm - Ra))),
                       "max_R": float(np.max(np.abs(Rm - Ra)))}

    # 3. Size-quadrature convergence for polydisperse core-shells (F2): n nodes vs 11.
    #    At sigma_g = 1.4 the outer nodes of a 15- or 21-node rule reach core radii of
    #    500-1000 nm, where the coated-sphere series overflows for metal shells (from
    #    ~410 nm); 11 nodes stay below ~345 nm and the data's 7 nodes below ~210 nm.
    spec = ds.get("F2")
    dev = {n: [] for n in (3, 5, 7, 9)}
    for _ in range(8):
        raw = spec.sample(rng)
        raw[spec.columns.index("sigma_g")] = 1.4                      # widest allowed distribution
        d = spec.to_design(raw)
        ref = forward(d, n_nodes=11)["metrics"]["T_ePAR"]
        for n in dev:
            dev[n].append(abs(forward(d, n_nodes=n)["metrics"]["T_ePAR"] - ref))
    out["quadrature_F2_sigma1.4_maxabs_dTePAR"] = {str(n): float(np.max(v)) for n, v in dev.items()}

    # 4. Timing of the reference model and the differentiable model, per family
    timing = {}
    try:
        import torch
        from openplasmofluid.diff import DiffForward, train_transport_net
        net = train_transport_net()
    except ImportError:
        torch = None
    diff_err = {}
    for F in FAMS:
        spec = ds.get(F)
        raws = [spec.sample(rng) for _ in range(12)]
        t0 = time.perf_counter()
        refs = [forward(spec.to_design(r), n_nodes=NODES[F]) for r in raws]
        t_ref = (time.perf_counter() - t0) / len(raws)
        timing[F] = {"reference_ms": 1000 * t_ref}
        if torch is None:
            continue
        f_ex = DiffForward(spec, ["T_ePAR"], n_nodes=NODES[F], transport="exact")
        f_nn = DiffForward(spec, ["T_ePAR", "absorbed_particles_W"], n_nodes=NODES[F], transport_net=net)
        e124, eT, eE, eW = [], [], [], []
        t0 = time.perf_counter()
        for r, ref in zip(raws, refs):
            u = torch.tensor(f_nn.u_of(r), requires_grad=True)
            T, M, _ = f_nn(r, u)
            (M.sum() + T.sum()).backward()
            eT.append(float(np.mean(np.abs(T.detach().numpy() - ref["spectra"].T_hem))))
            eE.append(abs(float(M[0]) - ref["metrics"]["T_ePAR"]))
            eW.append(abs(float(M[1]) - ref["metrics"]["absorbed_particles_W"]))
        timing[F]["diff_fwd_bwd_ms"] = 1000 * (time.perf_counter() - t0) / len(raws)
        for r, ref in zip(raws[:4], refs[:4]):
            T, _, _ = f_ex(r, torch.tensor(f_ex.u_of(r)))
            e124.append(float(np.max(np.abs(T.numpy() - ref["spectra"].T_hem))))
        diff_err[F] = {"stages124_max_abs_T": float(np.max(e124)), "net_MAE_T": float(np.mean(eT)),
                       "net_MAE_TePAR": float(np.mean(eE)), "net_max_TePAR": float(np.max(eE)),
                       "net_MAE_absW": float(np.mean(eW))}
    out["timing"] = timing
    out["diff_model"] = diff_err
    try:
        out["transport_net"] = transport_net_check()
    except ImportError:
        pass
    return out


def transport_net_check(n=20_000, seed=12345):
    """Held-out accuracy of the TransportNet against exact adding-doubling, on fresh points drawn
    from its training distribution (independent seed), plus its size and training settings."""
    import torch
    from openplasmofluid.diff.forward_torch import N_SLAB, TransportNet, train_transport_net
    from openplasmofluid.transport.ad_torch import transmit
    net = train_transport_net()
    rng = np.random.default_rng(seed)
    tau = 10 ** rng.uniform(*TransportNet.LT, n)
    om = np.concatenate([rng.random(n // 2), 1 - rng.random(n - n // 2) ** 3])
    g = rng.uniform(-0.3, 0.95, n)
    T, R = (np.asarray(v) for v in transmit(tau, om, g, n_slab=N_SLAB))
    with torch.no_grad():
        Tp, Rp = (v.numpy() for v in net(*(torch.tensor(v, dtype=torch.float64) for v in (tau, om, g))))
    eT, eR = np.abs(Tp - T), np.abs(Rp - R)
    thick = (tau > 100) & (om > 0.99)
    return {
        "n_test": n, "n_params": int(sum(p.numel() for p in net.parameters())),
        "MAE_T": float(eT.mean()), "p99_T": float(np.quantile(eT, 0.99)), "max_T": float(eT.max()),
        "MAE_R": float(eR.mean()), "p99_R": float(np.quantile(eR, 0.99)), "max_R": float(eR.max()),
        "MAE_T_rest": float(eT[~thick].mean()), "MAE_R_rest": float(eR[~thick].mean()),
        "MAE_R_thick_conservative": float(eR[thick].mean()), "share_thick_conservative": float(thick.mean()),
    }


def dataset_stats(exp):
    from loaders import load_split
    from tasks.pareto import front_mask
    out = {}
    for F in exp.cfg["families"]:
        spec = ds.get(F)
        tr = load_split(exp.train_glob(F))
        te = load_split(exp.test_glob(F))
        keys = tr["meta"]["metric_keys"]
        e, w = tr["metrics"][:, keys.index("T_ePAR")], tr["metrics"][:, keys.index("absorbed_particles_W")]
        from baselines.common.encoding import Encoder
        enc = Encoder(spec)
        out[F] = {
            "n_train": int(len(tr["design_raw"])), "n_test": int(len(te["design_raw"])),
            "raw_dim": len(spec.columns), "encoded_dim": enc.dim,
            "n_categorical": len(enc.blocks), "n_continuous": len(enc.cont),
            "n_nodes": int(tr["meta"].get("n_nodes", tr["meta"].get("size_quadrature_nodes", 0))),
            "T_ePAR_pct": [float(np.percentile(e, q)) for q in (5, 50, 95)],
            "absW_pct": [float(np.percentile(w, q)) for q in (5, 50, 95)],
            "share_TePAR_ge_0.7_and_absW_ge_100": float(np.mean((e >= 0.7) & (w >= 100))),
            "train_front_size": int(front_mask(e, w).sum()),
            "max_absW_at_TePAR_ge_0.8": float(w[e >= 0.8].max()) if np.any(e >= 0.8) else 0.0,
        }
    return out
