"""Numerical verification and physical validation checks added in v0.7.

Numerical verification asks whether the code solves the stated equations correctly; physical validation
(experiments/measured.py and the T1H task) asks whether the equations describe real filters. Each check
writes a JSON record, and the report turns them into Supplementary tables.

  python -m experiments.verify --out results/verify.json                 # all checks (about 30-60 min CPU)
  python -m experiments.verify --out /tmp/v.json --quick                 # reduced sample sizes
  python -m experiments.verify --out results/verify.json --checks spheroid transport

Checks
  optics      source, tabulated range, interpolation and extrapolation rule of every material
  spheroid    dipole spheroid models (legacy quasi-static, MLWA, Kuwata) against Mie theory in the sphere
              limit for Au/Ag/Cu at 2-30 nm, and change from legacy at the rod/plate bounds; with
              --tmatrix, against an independent EBCM T-matrix solver (pytmatrix) for spheroids
  transport   adding-doubling with 4/8/16/32 quadrature points, and against Monte Carlo with glass walls
              and Fresnel boundaries, over stratified hard cases (high g, nearly conservative)
  twin        differentiable twin vs reference over stratified extreme designs: error quantiles of T_hem
              and metrics, exact-transport parity, clipping rates and passivity
  coverage    TransportNet training domain vs the (tau, albedo, g) seen in each family
  gradients   autograd vs central differences, including designs whose outputs sit near clipping limits
  dataset     near-duplicate spectra within train and between train and test, F4 permutation duplicates,
              decoder repair frequencies
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from openplasmofluid import design_space as ds
from openplasmofluid import provenance
from openplasmofluid.grid import WAVELENGTH_NM as WL
from openplasmofluid.materials import particle_index, water_index

FAMS = ["F1", "F2", "F3A", "F3B", "F4"]
NODES = {"F1": 9, "F2": 7, "F3A": 1, "F3B": 1, "F4": 7}


# ------------------------------------------------------------------------------------------------ optics
def check_optics() -> dict:
    """Provenance of optical constants; the rules are those implemented in openplasmofluid.materials."""
    from openplasmofluid.materials import tabulated as tb
    from openplasmofluid.materials.drude import DRUDE_PARAMS
    rows = {}
    names = {"Au": "Johnson & Christy 1972", "Ag": "Johnson & Christy 1972", "Cu": "Johnson & Christy 1972",
             "H2O": "Segelstein 1981", "SiO2": "Malitson 1965", "TiO2": "Siefke et al. 2016 (ALD film)"}
    for name, src in names.items():
        t = tb._table(name)
        if t[0] == "table":
            lo, hi = float(t[1].min()), float(t[1].max())
            if name in ("Au", "Ag", "Cu"):
                rule = (f"linear in n, log-linear in k inside the table; beyond {hi:.0f} nm a Drude fit to the "
                        f"data above 1000 nm; below {lo:.0f} nm held constant")
            else:
                rule = f"linear in n, log-linear in k; held constant outside [{lo:.0f}, {hi:.0f}] nm"
        else:
            lo, hi = t[2]
            rule = f"dispersion formula ({t[0]}); evaluated at the range edge outside [{lo:.0f}, {hi:.0f}] nm"
        rows[name] = {"source": src, "file": "refractiveindex.info database (CC0)", "range_nm": [lo, hi],
                      "covers_300_2500": bool(lo <= 300 and hi >= 2500), "rule": rule}
    for name, p in DRUDE_PARAMS.items():
        rows[name] = {"source": "Drude model, representative literature parameters (not fitted to measured "
                                "spectra of the benchmark's particles; see the laboratory protocol)", "params": {
            k: (float(v) if np.isscalar(v) else str(v)) for k, v in dict(p).items()},
            "range_nm": [300, 2500], "covers_300_2500": True,
            "rule": "analytic; carrier density $n_e$ (cm$^{-3}$) is a design variable"}
    return rows


# ---------------------------------------------------------------------------------------------- spheroid
def check_spheroid(tmatrix: bool = False, quick: bool = False) -> dict:
    from openplasmofluid.particle import gans
    from openplasmofluid.particle.mie import sphere
    nh = np.real(water_index(WL))
    out = {"sphere_limit": {}, "bounds_change_from_legacy": {}}
    radii = (2, 5, 10, 15, 20, 25, 30)
    for mat in ("Au", "Ag", "Cu"):
        for r in radii:
            m = particle_index(mat, WL, radius_nm=r)
            ma, ms, _ = sphere(m, nh, r, WL)
            me = ma + ms
            rec = {}
            for model in ("quasistatic", "mlwa", "kuwata"):
                a, s, _ = gans.spheroid(m, nh, r, 1.0, WL, model=model)
                rec[model] = {"ext_maxrel": float(np.max(np.abs(a + s - me)) / me.max()),
                              "abs_maxrel": float(np.max(np.abs(a - ma)) / ma.max()),
                              "peak_shift_nm": float(WL[np.argmax(a + s)] - WL[np.argmax(me)]),
                              "x_max": float(2 * np.pi * nh.max() * r / WL.min())}
            out["sphere_limit"][f"{mat}_{r}nm"] = rec
    # change of the default model relative to the legacy one at the corners of the rod/plate bounds
    rng = np.random.default_rng(0)
    for fam in ("F3A", "F3B"):
        spec = ds.get(fam)
        changes = []
        for _ in range(60 if quick else 400):
            raw = spec.sample(rng)
            d = spec.to_design(raw)["species"][0]
            m = particle_index(d["material"], WL, radius_nm=min(d["r0_nm"], d["r0_nm"] / d["aspect_ratio"]),
                               n_e_cm3=d.get("n_e_cm3"))
            a0, s0, _ = gans.spheroid(m, nh, d["r0_nm"], d["aspect_ratio"], WL, model="quasistatic")
            a1, s1, _ = gans.spheroid(m, nh, d["r0_nm"], d["aspect_ratio"], WL, model="kuwata")
            changes.append(float(np.max(np.abs((a1 + s1) - (a0 + s0))) / max((a1 + s1).max(), 1e-30)))
        c = np.array(changes)
        out["bounds_change_from_legacy"][fam] = {q: float(np.quantile(c, p)) for q, p in
                                                 (("median", .5), ("p95", .95), ("max", 1.0))}
    if tmatrix:
        out["tmatrix"] = _tmatrix_compare(quick)
    return out


TMATRIX_WL_TIMEOUT_S = 60       # one wavelength (both polarisations, 128 orientations)
TMATRIX_DESIGN_TIMEOUT_S = 600  # one design over all wavelengths


def _tmatrix_spectrum(Scatterer, orientation, scatter, m_rel, nh, wl, a_nm, ar):
    """Orientation- and polarisation-averaged extinction (m^2) of a spheroid by EBCM, or None if it fails.
    a_nm: symmetry semi-axis; ar = a/b (rods > 1, plates < 1)."""
    req = a_nm * ar ** (-2.0 / 3.0)                              # volume-equivalent radius
    for ndgs in (2, 6):                                          # retry with a finer integration if needed
        try:
            sc = Scatterer(radius=req, wavelength=wl / nh, m=complex(m_rel), axis_ratio=1.0 / ar,
                           radius_type=Scatterer.RADIUS_EQUAL_VOLUME, ndgs=ndgs)
            sc.or_pdf = orientation.uniform_pdf()
            sc.n_alpha, sc.n_beta = 8, 16
            sc.orient = orientation.orient_averaged_fixed
            c = 0.5 * (scatter.ext_xsect(sc, h_pol=True) + scatter.ext_xsect(sc, h_pol=False)) * 1e-18
            if np.isfinite(c) and c > 0:
                return c
        except Exception:
            pass
    return None


def tmatrix_available() -> bool:
    try:
        import pytmatrix.tmatrix  # noqa: F401
        return True
    except Exception:
        return False


def _tmatrix_compare(quick):
    """Kuwata dipole model vs EBCM T-matrix (Mishchenko code via pytmatrix) for randomly oriented spheroids,
    over the actual design space of F3A (rods) and F3B (plates).

    Cases: a sphere control (must match Mie), the corners of each family's size/aspect box, and a random
    sample of designs drawn like the families (log-uniform size and aspect, family materials, carrier
    density log-uniform in its range). Orientation average: fixed Gauss quadrature (8 x 16) over a uniform
    pdf, both polarisations. Wavelengths where EBCM fails are skipped and counted.
    Error measure: largest |C_ext(Kuwata) - C_ext(T-matrix)| over wavelength, relative to the T-matrix peak,
    and the shift of the peak wavelength (Kuwata minus T-matrix)."""
    try:
        from pytmatrix import orientation, scatter
        from pytmatrix.tmatrix import Scatterer
    except Exception as e:
        return {"skipped": f"pytmatrix not usable: {e!r}"}
    from openplasmofluid.particle import gans
    from openplasmofluid.materials.drude import DRUDE_PARAMS
    from openplasmofluid import design_space
    nh = np.real(water_index(WL))
    idx = np.arange(0, len(WL), 4 if quick else 2)              # 40 or 20 nm steps over 300-2500 nm
    rng = np.random.default_rng(26)

    def spectrum_child(m_all, a_nm, ar, conn):              # runs in a forked child, so it can be killed
        res = []
        for i in idx:
            res.append((int(i), _tmatrix_spectrum(Scatterer, orientation, scatter, m_all[i] / nh[i], nh[i],
                                                   WL[i], a_nm, ar)))
            conn.send(res[-1])
        conn.send(None)
        conn.close()

    def run(mat, a_nm, ar, n_e=None):
        import multiprocessing as mp
        if mat in DRUDE_PARAMS and n_e is None:
            n_e = DRUDE_PARAMS[mat]["n_e"]
        m_all = particle_index(mat, WL, radius_nm=min(a_nm, a_nm / ar), n_e_cm3=n_e)
        t0 = time.time()
        parent, child = mp.get_context("fork").Pipe(duplex=False)
        proc = mp.get_context("fork").Process(target=spectrum_child, args=(m_all, a_nm, ar, child), daemon=True)
        proc.start()
        child.close()
        got, timed_out = {}, False
        while True:                                            # per-wavelength limit and per-design limit
            if not parent.poll(TMATRIX_WL_TIMEOUT_S) or time.time() - t0 > TMATRIX_DESIGN_TIMEOUT_S:
                timed_out = True
                break
            try:
                msg = parent.recv()
            except EOFError:
                break
            if msg is None:
                break
            got[msg[0]] = msg[1]
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        keep = [i for i in idx if got.get(int(i)) is not None]
        ce_t = [got[int(i)] for i in keep]
        failed = len(idx) - len(keep)
        tag = f"{mat} a={a_nm:.1f} nm aspect {ar:.2f}"
        if timed_out:
            print(f"    timeout: {tag} after {time.time() - t0:.0f} s ({len(keep)} of {len(idx)} wavelengths)",
                  flush=True)
        if len(keep) < 5:
            return {"material": mat, "a_nm": a_nm, "aspect": ar, "n_e": n_e,
                    "skipped": "EBCM timed out" if timed_out else "EBCM did not converge", "n_failed": failed}
        a, s_, _ = gans.spheroid(m_all, nh, a_nm, ar, WL)
        ce_k, ce_t, wl = (a + s_)[keep], np.array(ce_t), WL[keep]
        return {"material": mat, "a_nm": a_nm, "aspect": ar, "n_e": n_e,
                "ext_maxrel": float(np.max(np.abs(ce_k - ce_t)) / ce_t.max()),
                "peak_shift_nm": float(wl[np.argmax(ce_k)] - wl[np.argmax(ce_t)]),
                "n_wl": len(keep), "n_failed": failed, "timed_out": timed_out,
                "seconds": round(time.time() - t0, 1)}

    def summary(rows):
        ok = [r for r in rows if "ext_maxrel" in r]
        e = np.array([r["ext_maxrel"] for r in ok])
        sh = np.abs([r["peak_shift_nm"] for r in ok])
        if not len(ok):
            return {"n": 0, "n_skipped": len(rows)}
        return {"n": len(ok), "n_skipped": len(rows) - len(ok),
                "ext_maxrel_median": float(np.median(e)), "ext_maxrel_p95": float(np.percentile(e, 95)),
                "ext_maxrel_max": float(e.max()), "peak_shift_abs_median_nm": float(np.median(sh)),
                "peak_shift_abs_max_nm": float(sh.max()), "frac_maxrel_below_0.05": float(np.mean(e < 0.05))}

    out = {"control_sphere_Au_r20": run("Au", 20.0, 1.0)}
    fam = {"F3A": design_space.FAMILIES["F3A"], "F3B": design_space.FAMILIES["F3B"]}
    n_rand = 8 if quick else 40
    for F, spec in fam.items():
        size_key = "a_nm" if F == "F3A" else "plate_radius_nm"
        (slo, shi), (alo, ahi) = spec.bounds[size_key], spec.bounds["aspect_ratio"]
        mats = spec.categories["material"]

        def sym_axis(size, asp):                               # symmetry semi-axis used by the model
            return size if F == "F3A" else size * asp

        def valid(size, asp):                                  # 2.5 nm minimum semi-axis of the families
            return min(sym_axis(size, asp), sym_axis(size, asp) / asp) >= 2.5 - 1e-9

        corners = []
        for mat in ("Au", "Ag"):
            for size in (slo, shi):
                for asp in (alo, ahi):
                    if valid(size, asp):
                        corners.append(run(mat, sym_axis(size, asp), asp))
        rand = []
        while len(rand) < n_rand:
            size = float(np.exp(rng.uniform(np.log(slo), np.log(shi))))
            asp = float(np.exp(rng.uniform(np.log(alo), np.log(ahi))))
            if not valid(size, asp):
                continue
            mat = mats[rng.integers(len(mats))]
            n_e = (float(np.exp(rng.uniform(*np.log(DRUDE_PARAMS[mat]["n_e_range"]))))
                   if mat in DRUDE_PARAMS else None)
            rand.append(run(mat, sym_axis(size, asp), asp, n_e))
            r = rand[-1]
            print(f"    {F} {len(rand)}/{n_rand} {r['material']} a={r['a_nm']:.1f} aspect {r['aspect']:.2f}: "
                  + (f"{r['ext_maxrel']:.3f}" if "ext_maxrel" in r else r["skipped"]), flush=True)
        out[F] = {"corners": corners, "random": rand,
                  "summary_random": summary(rand), "summary_corners": summary(corners)}
        sr = out[F]["summary_random"]
        if sr.get("n"):
            print(f"  tmatrix {F}: {sr['n']} random designs, max-rel error median {sr['ext_maxrel_median']:.3f},"
                  f" p95 {sr['ext_maxrel_p95']:.3f}, max {sr['ext_maxrel_max']:.3f}; |peak shift| median "
                  f"{sr['peak_shift_abs_median_nm']:.0f} nm, max {sr['peak_shift_abs_max_nm']:.0f} nm;"
                  f" {sr['n_skipped']} skipped", flush=True)
        for c in corners:
            if "ext_maxrel" in c:
                print(f"    corner {F} {c['material']} a={c['a_nm']:.1f} nm aspect {c['aspect']:.2f}: "
                      f"{c['ext_maxrel']:.3f}, shift {c['peak_shift_nm']:+.0f} nm", flush=True)
    c = out["control_sphere_Au_r20"]
    if "ext_maxrel" in c:
        print(f"  tmatrix sphere control: {c['ext_maxrel']:.4f}", flush=True)
    return out


# --------------------------------------------------------------------------------------------- transport
def check_transport(quick: bool = False) -> dict:
    import iadpython as iad
    from openplasmofluid.transport.monte_carlo import transmit_walls
    rng = np.random.default_rng(1)
    n = 24 if quick else 120
    # stratified: a third generic, a third strongly forward-scattering, a third nearly conservative
    tau = 10 ** rng.uniform(-2, 1.5, n)
    a = np.concatenate([rng.uniform(0, 1, n // 3), 1 - 10 ** rng.uniform(-4, -1, n // 3),
                        1 - 10 ** rng.uniform(-4, -2, n - 2 * (n // 3))])
    g = np.concatenate([rng.uniform(-0.3, 0.9, n // 3), rng.uniform(0.85, 0.95, n // 3),
                        rng.uniform(0.6, 0.95, n - 2 * (n // 3))])
    ad = {}
    for q in (4, 8, 16, 32):
        s = iad.Sample(a=a, b=tau, g=g, d=1, n=1.33, n_above=1.5, n_below=1.5, quad_pts=q)
        R, T, _, _ = s.rt()
        ad[q] = (np.asarray(T, float), np.asarray(R, float))
    conv = {str(q): {"max_dT_vs32": float(np.max(np.abs(ad[q][0] - ad[32][0]))),
                     "max_dR_vs32": float(np.max(np.abs(ad[q][1] - ad[32][1])))} for q in (4, 8, 16)}
    photons = 20000 if quick else 200000
    t0 = time.time()
    Tm, Rm = transmit_walls(tau, a, g, n_slab=1.33, n_wall=1.5, n_photons=photons)
    se_T = np.sqrt(np.maximum(Tm * (1 - Tm), 1e-12) / photons)     # binomial standard error (approximate)
    mc = {}
    for q in (4, 16):
        dT, dR = np.abs(ad[q][0] - Tm), np.abs(ad[q][1] - Rm)
        mc[str(q)] = {"MAE_T": float(dT.mean()), "max_T": float(dT.max()), "MAE_R": float(dR.mean()),
                      "max_R": float(dR.max()), "frac_within_3se": float(np.mean(dT <= 3 * se_T + 1e-4))}
    return {"n_cases": n, "photons": photons, "quadrature_convergence": conv, "monte_carlo_glass_walls": mc,
            "mc_seconds": time.time() - t0,
            "ballistic_convention": "T_dir is the internal ballistic transmittance exp(-tau) inside the fluid; the "
                                    "unscattered beam through the glass walls is exp(-tau) times the slide "
                                    "transmittances and is included in T_hem by adding-doubling"}


# ------------------------------------------------------------------------------------------ twin & coverage
def _stratified_designs(spec, n, rng):
    """Random designs with a random half of the continuous columns pushed to their lower or upper bound."""
    out = []
    while len(out) < n:
        raw = spec.sample(rng)
        if isinstance(spec, ds.BlendSpec):
            out.append(raw)
            continue
        for c, (lo, hi) in spec.bounds.items():
            if rng.random() < 0.5:
                raw[spec.columns.index(c)] = lo if rng.random() < 0.5 else hi
        if not spec.violations(raw):
            out.append(raw)
    return out


def check_twin(quick: bool = False) -> dict:
    import torch
    from openplasmofluid.diff import DiffForward, train_transport_net
    from openplasmofluid.diff.forward_torch import TRANSPORT_NET_INFO
    from openplasmofluid.forward import forward
    net = train_transport_net()
    rng = np.random.default_rng(2)
    out = {"transport_net": dict(TRANSPORT_NET_INFO)}
    for F in FAMS:
        spec = ds.get(F)
        raws = _stratified_designs(spec, 15 if quick else 150, rng)
        f_nn = DiffForward(spec, ["T_ePAR", "absorbed_particles_W"], n_nodes=NODES[F], transport_net=net)
        f_ex = DiffForward(spec, ["T_ePAR", "absorbed_particles_W"], n_nodes=NODES[F], transport="ad")
        eT, eE, eW, eX, neg_a, raw_a = [], [], [], [], 0, []
        for r in raws:
            ref = forward(spec.to_design(r), n_nodes=NODES[F])
            with torch.no_grad():
                T, M, _ = f_nn(r, torch.tensor(f_nn.u_of(r)))
                Tx, _, _ = f_ex(r, torch.tensor(f_ex.u_of(r)))
            sp = ref["spectra"]
            eT.append(float(np.mean(np.abs(T.numpy() - sp.T_hem))))
            eX.append(float(np.max(np.abs(Tx.numpy() - sp.T_hem))))
            eE.append(abs(float(M[0]) - ref["metrics"]["T_ePAR"]))
            eW.append(abs(float(M[1]) - ref["metrics"]["absorbed_particles_W"]))
            a_raw = 1.0 - sp.T_hem - sp.R                         # before the clip to [0, 1]
            raw_a.append(float(a_raw.min()))
            neg_a += int(np.any(a_raw < -1e-9))
        q = lambda v: {k: float(np.quantile(v, p)) for k, p in (("p50", .5), ("p95", .95), ("p99", .99), ("max", 1.))}
        out[F] = {"n": len(raws), "net_MAE_T": q(eT), "net_abs_err_TePAR": q(eE), "net_abs_err_absW": q(eW),
                  "exact_transport_max_abs_T": q(eX), "frac_designs_negative_A_before_clip": neg_a / len(raws),
                  "min_raw_A": float(np.min(raw_a))}
    return out


def check_coverage(data_root: str, quick: bool = False) -> dict:
    """Fraction of (tau, albedo, g) points of each family's designs outside the TransportNet training domain."""
    from openplasmofluid.diff.forward_torch import TransportNet
    from openplasmofluid.fast import optics_batch
    from loaders import load_split
    lo_t, hi_t = TransportNet.LT
    rng = np.random.default_rng(3)
    out = {"training_domain": {"log10_tau": [lo_t, hi_t], "albedo": [0, 1], "g": [-0.3, 0.95]}}
    for F in FAMS:
        spec = ds.get(F)
        try:
            data = load_split(str(Path(data_root) / F / "train_*.npz"))
            raws = data["design_raw"][rng.choice(len(data["design_raw"]), 100 if quick else 1000, replace=False)]
        except Exception:  # noqa: BLE001  (no data on disk: sample the design space instead)
            raws = np.array([spec.sample(rng) for _ in range(100 if quick else 1000)])
        ka, ks, g, _, L = optics_batch([spec.to_design(r) for r in raws], NODES[F])
        tau = (ka + ks) * L[:, None] * 1e-3
        om = np.divide(ks, ka + ks, out=np.zeros_like(ks), where=(ka + ks) > 0)
        lt = np.log10(np.maximum(tau, 1e-300))
        out[F] = {"frac_tau_below": float(np.mean(lt < lo_t)), "frac_tau_above": float(np.mean(lt > hi_t)),
                  "frac_g_outside": float(np.mean((g < -0.3) | (g > 0.95))),
                  "tau_quantiles": [float(x) for x in np.quantile(lt, [0, .01, .5, .99, 1])],
                  "albedo_quantiles": [float(x) for x in np.quantile(om, [0, .01, .5, .99, 1])],
                  "g_quantiles": [float(x) for x in np.quantile(g, [0, .01, .5, .99, 1])]}
    return out


def check_gradients(quick: bool = False) -> dict:
    import torch
    from openplasmofluid.diff import DiffForward, train_transport_net
    net = train_transport_net()
    rng = np.random.default_rng(4)
    out = {}
    for F in FAMS:
        spec = ds.get(F)
        f = DiffForward(spec, ["T_ePAR", "absorbed_particles_W"], n_nodes=NODES[F], transport_net=net)
        rel, near = [], 0
        for r in _stratified_designs(spec, 4 if quick else 20, rng):
            u0 = f.u_of(r)
            u = torch.tensor(u0, requires_grad=True)
            T, M, _ = f(r, u)
            near += int(bool((T < 1e-3).any() or (T > 1 - 1e-3).any()))
            obj = M[0] + M[1] / 1000.0
            gA = torch.autograd.grad(obj, u)[0].numpy()
            gF = np.zeros_like(u0)

            def ob(v):
                with torch.no_grad():
                    m = f(r, torch.tensor(v))[1]
                return float(m[0] + m[1] / 1000)
            # h = 1e-4: the coated-sphere series carries ~1e-10 round-off, which a step of 1e-6 amplifies to
            # ~1e-4 in the difference quotient; at a bound of the design box the difference is one-sided
            # (second order) into the box, since the twin does not extend the model beyond its bounds.
            h = 1e-4
            for i in range(len(u0)):
                if u0[i] - h < 0 or u0[i] + h > 1:
                    sgn = 1.0 if u0[i] - h < 0 else -1.0
                    a1, a2 = u0.copy(), u0.copy()
                    a1[i] += sgn * h
                    a2[i] += sgn * 2 * h
                    gF[i] = sgn * (-3 * ob(u0) + 4 * ob(a1) - ob(a2)) / (2 * h)
                else:
                    up, dn = u0.copy(), u0.copy()
                    up[i] += h
                    dn[i] -= h
                    gF[i] = (ob(up) - ob(dn)) / (2 * h)
            rel.append(float(np.linalg.norm(gA - gF) / max(np.linalg.norm(gF), 1e-12)))
        out[F] = {"max_rel_err": float(np.max(rel)), "median_rel_err": float(np.median(rel)),
                  "p95_rel_err": float(np.quantile(rel, 0.95)), "n_designs": len(rel),
                  "n_rel_err_above_1e-3": int(np.sum(np.array(rel) > 1e-3)),
                  "designs_with_outputs_near_0_or_1": near}
    return out


# ----------------------------------------------------------------------------------------------- dataset
def check_dataset(data_root: str, quick: bool = False) -> dict:
    from loaders import load_split
    from baselines.common.encoding import Encoder
    rng = np.random.default_rng(5)
    out = {}
    for F in FAMS:
        try:
            tr = load_split(str(Path(data_root) / F / "train_*.npz"))
            te = load_split(str(Path(data_root) / F / "test_*.npz"))
        except Exception as e:  # noqa: BLE001
            out[F] = {"skipped": f"no data: {e}"}
            continue
        Ttr = tr["T_hem"].astype(np.float32)
        ns = 300 if quick else 2000
        i_tr = rng.choice(len(Ttr), min(ns, len(Ttr)), replace=False)
        i_te = rng.choice(len(te["T_hem"]), min(ns, len(te["T_hem"])), replace=False)

        def nn_mae(Q, exclude_self=None):
            d = []
            for k, q in enumerate(Q):
                mae = np.mean(np.abs(Ttr - q), axis=1)
                if exclude_self is not None:
                    mae[exclude_self[k]] = np.inf
                d.append(mae.min())
            return np.array(d)
        d_in = nn_mae(Ttr[i_tr], exclude_self=i_tr)
        d_x = nn_mae(te["T_hem"][i_te].astype(np.float32))
        rec = {f"train_nn_mae_below_{t}": float(np.mean(d_in < t)) for t in (5e-4, 1e-3, 5e-3)}
        rec.update({f"test_nn_mae_below_{t}": float(np.mean(d_x < t)) for t in (5e-4, 1e-3, 5e-3)})
        rec["test_nn_mae_median"] = float(np.median(d_x))
        if "idealised" in tr:                                      # v0.7
            rec["frac_idealised"] = float(np.mean(tr["idealised"]))
        spec = ds.get(F)
        if isinstance(spec, ds.BlendSpec):
            D = tr["design_raw"]
            canon = np.array([spec.canonicalise(r) for r in D])
            rec["frac_rows_not_in_canonical_order"] = float(np.mean(np.any(np.abs(canon - D) > 0, axis=1)))
        # decoder repair frequency on random soft encodings (how often decoding changes a raw value)
        enc = Encoder(spec)
        X = rng.random((200 if quick else 2000, enc.dim))
        raws, ok = enc.decode(X)
        rec["decoded_valid_fraction"] = float(np.mean([not spec.violations(r) for r in raws]))
        rec["decoder_ok_flag_fraction"] = float(np.mean(ok))
        out[F] = rec
    return out


# -------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checks", nargs="*", default=["optics", "spheroid", "transport", "twin", "coverage",
                                                    "gradients", "dataset"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tmatrix", action="store_true", help="also compare spheroids with pytmatrix (EBCM)")
    ap.add_argument("--merge", action="store_true",
                    help="update only the requested checks in an existing --out file, keep the others")
    a = ap.parse_args(argv)
    res = json.loads(Path(a.out).read_text()) if a.merge and Path(a.out).exists() else {}
    res["provenance"] = provenance.record()
    for c in a.checks:
        t0 = time.time()
        if c == "optics":
            res[c] = check_optics()
        elif c == "spheroid":
            res[c] = check_spheroid(a.tmatrix, a.quick)
        elif c == "transport":
            res[c] = check_transport(a.quick)
        elif c == "twin":
            res[c] = check_twin(a.quick)
        elif c == "coverage":
            res[c] = check_coverage(a.data_root, a.quick)
        elif c == "gradients":
            res[c] = check_gradients(a.quick)
        elif c == "dataset":
            res[c] = check_dataset(a.data_root, a.quick)
        else:
            raise SystemExit(f"unknown check {c}")
        print(f"{c}: {time.time() - t0:.1f} s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
