"""Compare the reference forward model with measured extinction spectra of colloids.

Input: the CSV layout of the Zenodo records by Klinavicius et al. (CC BY 4.0)
  10.5281/zenodo.11091437  silver colloids (batches A-F, mass concentrations for batch F)
  10.5281/zenodo.16920595  gold colloids (batches S1, S2, S10)
  * "Experimental extinction spectra - batch X.csv": wavelength, then one column per colloid
  * "Experimental size distributions - batch X.csv": radius (nm), then the probability density
    of each colloid, from electron microscopy, in the same column order
  * "Experimental mass concentrations - batch F.csv" (optional): sample number; mg/L

For each colloid the model extinction is computed in two ways:
  histogram   C_ext averaged over the measured radius histogram (tests stage 1: particle optics)
  log-normal  the log-normal with the histogram's mean and s.d. of ln r, integrated with the
              same Gauss-Hermite rule as the benchmark (tests what the sphere family can express)
Shape is compared after a single least-squares scale factor (concentrations are mostly unknown);
where the mass concentration is known, the absolute absorbance A = N C_ext L / ln 10 is also
compared, with N from the mass concentration and the mean particle volume.

Usage:
  (as in the paper: silver spectra were measured in a 1 mm cuvette; gold spectra cover 400-900 nm)
  python -m experiments.measured --dir silver --material Ag --out results/measured --path-cm 0.1 --wl-max 900
  python -m experiments.measured --dir gold --material Au --out results/measured_au --wl-min 400 --wl-max 900
  python -m experiments.measured --dir silver --material Ag --out results/measured_ag_yang --path-cm 0.1 --wl-max 900 \\
         --optical-table Ag_Yang.yml        # sensitivity to the optical constants
  python -m experiments.measured figure --ag results/measured/measured.json \\
         --au results/measured_au/measured.json --paper paper
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

DENSITY = {"Ag": 10.49e3, "Au": 19.32e3}            # kg/m^3


# ------------------------------------------------------------------ reading
def read_table(path):
    """Numeric table from a CSV with ',' ';' or tab separators and '.' or ',' decimals.
    Rows that are not fully numeric in their first two fields are skipped (headers)."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if not line.strip():
            continue
        sep = ";" if ";" in line else ("\t" if "\t" in line else ",")
        cells = [c.strip().strip('"') for c in line.split(sep)]
        if sep != ",":
            cells = [c.replace(",", ".") for c in cells]
        vals = []
        for c in cells:
            try:
                vals.append(float(c))
            except ValueError:
                vals.append(np.nan)
        if len(vals) >= 2 and np.isfinite(vals[0]) and np.isfinite(vals[1]):
            rows.append(vals)
    if not rows:
        raise ValueError(f"no numeric rows in {path}")
    w = max(len(r) for r in rows)
    arr = np.full((len(rows), w), np.nan)
    for i, r in enumerate(rows):
        arr[i, :len(r)] = r
    keep = np.isfinite(arr).any(axis=0)
    return arr[:, keep]


def find_batches(d):
    d = Path(d)
    out = {}
    for p in sorted(d.glob("*xtinction spectra*batch*.csv")):
        b = re.search(r"batch\s*([A-Za-z0-9]+)", p.stem).group(1)
        q = next(iter(d.glob(f"*size distributions*batch {b}.csv")), None)
        if q is not None:
            out[b] = (p, q)
    conc = next(iter(d.glob("*mass concentrations*.csv")), None)
    return out, conc


# ------------------------------------------------------------------ model
def c_ext(material, radii_nm, wl_nm):
    """Extinction cross-section (m^2) for each radius: array (len(radii), len(wl))."""
    from openplasmofluid.materials import particle_index, water_index
    from openplasmofluid.particle.mie import sphere
    n_h = np.real(water_index(wl_nm))
    out = np.empty((len(radii_nm), len(wl_nm)))
    for i, r in enumerate(radii_nm):
        ca, cs, _ = sphere(particle_index(material, wl_nm, radius_nm=float(r)), n_h, float(r), wl_nm)
        out[i] = ca + cs
    return out


def gauss_hermite(mu, s, n=9):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return np.exp(mu + s * x), w / w.sum()


def model_spectra(material, r_hist, p_hist, wl):
    """Number-weighted mean C_ext (m^2) and mean particle volume (m^3) for the histogram and
    for its log-normal fit; also returns the fit (median radius, sigma_g)."""
    ok = (p_hist > 0) & np.isfinite(p_hist) & (r_hist > 0)
    r, p = r_hist[ok], p_hist[ok] / p_hist[ok].sum()
    C = c_ext(material, r, wl)
    hist = (p[:, None] * C).sum(0)
    v_hist = (p * 4 / 3 * np.pi * (r * 1e-9) ** 3).sum()
    mu = (p * np.log(r)).sum()
    s = np.sqrt((p * (np.log(r) - mu) ** 2).sum())
    rn, wn = gauss_hermite(mu, s)
    ln = (wn[:, None] * c_ext(material, rn, wl)).sum(0)
    v_ln = (wn * 4 / 3 * np.pi * (rn * 1e-9) ** 3).sum()
    return hist, v_hist, ln, v_ln, float(np.exp(mu)), float(s)


def fit_scale(model, meas):
    return float(np.dot(model, meas) / np.dot(model, model))


# ------------------------------------------------------------------ main
DIPOLE_R_MAX = 45.0     # nm: above this, silver spectra are shaped by higher multipoles and the
                        # global maximum is not the dipole peak, so peak positions are not compared


def summary(res_ag, res_au):
    """Numbers quoted in the paper, from the two measured.json files."""
    ag = [r for r in res_ag["rows"]]
    au = [r for r in res_au["rows"]]
    ag_d = [r for r in ag if r["r_median_nm"] <= DIPOLE_R_MAX]
    au_s = [r for r in au if r["r_median_nm"] <= 30]
    au_l = [r for r in au if r["r_median_nm"] > 30]
    sh = lambda R: np.array([r["peak_hist_nm"] - r["peak_meas_nm"] for r in R])
    er = lambda R: np.array([r["shape_err_hist"] for r in R])
    ratio = np.array([r["abs_ratio_peak_hist"] for r in ag if "abs_ratio_peak_hist" in r])
    lnd = np.array([abs(r["shape_err_lognormal"] - r["shape_err_hist"]) for r in ag + au])
    return {
        "MeasNAu": len(au), "MeasNAg": len(ag), "MeasNAgDipole": len(ag_d),
        "MeasAuSmallN": len(au_s), "MeasAuSmallShiftMax": f"{np.max(np.abs(sh(au_s))):.0f}",
        "MeasAuSmallErr": f"{100 * np.median(er(au_s)):.1f}",
        "MeasAuLargeShiftMin": f"{np.min(sh(au_l)):.0f}", "MeasAuLargeShiftMax": f"{np.max(sh(au_l)):.0f}",
        "MeasAgShift": f"${np.median(sh(ag_d)):.0f}$", "MeasAgShiftLo": f"${np.percentile(sh(ag_d), 25):.0f}$",
        "MeasAgShiftHi": f"${np.percentile(sh(ag_d), 75):.0f}$", "MeasAgErr": f"{100 * np.median(er(ag_d)):.0f}",
        "MeasAgRatioN": len(ratio), "MeasAgRatioMed": f"{np.median(ratio):.2f}",
        "MeasAgRatioLo": f"{ratio.min():.2f}", "MeasAgRatioHi": f"{ratio.max():.2f}",
        "MeasAgRatioIn": int(np.sum((ratio > 0.8) & (ratio < 1.45))),
        "MeasLognormalDiff": f"{100 * np.max(lnd):.1f}",
    }


def figure(res_ag, res_au, fig_path, tex_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.report import INK, INK2, PAL, W_FULL, _panel, _style
    _style()
    fig, axs = plt.subplots(1, 3, figsize=(W_FULL, 2.4), gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.9]))
    # (a) gold, shape: four colloids spanning the size range, offset vertically
    ax = axs[0]
    au = sorted(res_au["curves"], key=lambda c: c["r_median_nm"])
    pick = [au[int(round(q * (len(au) - 1)))] for q in (0.0, 0.35, 0.7, 1.0)]
    for i, c in enumerate(pick):
        wl, m, h = map(np.asarray, (c["wl"], c["meas"], c["hist"]))
        k = 1 / m.max()
        ax.plot(wl, k * m + 0.55 * i, color=PAL[i], lw=2.4, alpha=0.35)
        ax.plot(wl, k * h + 0.55 * i, color=PAL[i], lw=1.0, ls="--")
        ax.text(wl[-1], k * m[-1] + 0.55 * i + 0.08, f"{c['r_median_nm']:.0f} nm", ha="right", fontsize=7,
                fontweight="bold", color=PAL[i])
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Extinction (norm., offset)")
    _panel(ax, "a")
    ax.set_yticklabels([])
    # (b) silver batch F, absolute absorbance without any fitted factor
    ax = axs[1]
    agF = sorted([c for c in res_ag["curves"] if "abs_hist" in c], key=lambda c: c["r_median_nm"])
    pick = [agF[int(round(q * (len(agF) - 1)))] for q in (0.2, 0.45, 0.7, 1.0)]
    for i, c in enumerate(pick):
        wl, m, a = map(np.asarray, (c["wl"], c["meas"], c["abs_hist"]))
        ax.plot(wl, m, color=PAL[i], lw=2.4, alpha=0.35, label=f"{c['r_median_nm']:.0f} nm")
        ax.plot(wl, a, color=PAL[i], lw=1.0, ls="--")
    ax.set_xlim(350, 800)
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Absorbance (1 mm)")
    _panel(ax, "b")
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color=INK2, lw=2.4, alpha=0.35), Line2D([], [], color=INK2, lw=1.0, ls="--")]
    l += ["measured", "model"]
    ax.legend(h, l, fontsize=6.5, loc="upper right", handlelength=1.6)
    # (c) peak positions
    ax = axs[2]
    au_r = res_au["rows"]
    ag_r = [r for r in res_ag["rows"] if r["r_median_nm"] <= DIPOLE_R_MAX]
    ax.scatter([r["peak_meas_nm"] for r in au_r], [r["peak_hist_nm"] for r in au_r], s=12, color=PAL[1],
               label="Au", zorder=3, edgecolor="white", linewidth=0.5)
    ax.scatter([r["peak_meas_nm"] for r in ag_r], [r["peak_hist_nm"] for r in ag_r], s=12, color=PAL[0],
               marker="s", label="Ag", zorder=3, edgecolor="white", linewidth=0.5)
    lo, hi = 385, 570
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("Measured peak (nm)"); ax.set_ylabel("Model peak (nm)")
    _panel(ax, "c")
    ax.legend(loc="upper left")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(fig_path)
    plt.close(fig)
    m = summary(res_ag, res_au)
    Path(tex_path).write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    return m


DATASET_DOI = {"Ag": "10.5281/zenodo.11091437", "Au": "10.5281/zenodo.16920595"}


def all_samples(res_ag, res_au, tex_path, csv_path):
    """v0.7: every measured colloid, including those left out of the peak comparison,
    with dataset identifiers, the reason for exclusion, fitted and unfitted errors and the resolution of
    the peak positions (half the wavelength step of the measured spectra)."""
    import csv
    recs = []
    for mat, res in (("Au", res_au), ("Ag", res_ag)):
        for r in sorted(res["rows"], key=lambda r: (r["batch"], r["colloid"])):
            incl, why = True, ""
            if mat == "Ag" and r["r_median_nm"] > DIPOLE_R_MAX:
                incl, why = False, f"r > {DIPOLE_R_MAX:.0f} nm: maximum not the dipole peak"
            recs.append(dict(material=mat, dataset_doi=DATASET_DOI[mat], batch=r["batch"], colloid=r["colloid"],
                             r_median_nm=r["r_median_nm"], sigma_g=r["sigma_g"], peak_meas_nm=r["peak_meas_nm"],
                             peak_model_nm=r["peak_hist_nm"], shift_nm=r["peak_hist_nm"] - r["peak_meas_nm"],
                             peak_resolution_nm=0.5 * r.get("wl_step_nm", float("nan")),
                             shape_err_fitted=r["shape_err_hist"],
                             shape_err_lognormal=r["shape_err_lognormal"],
                             fit_scale=r.get("fit_scale_hist", float("nan")),
                             unfitted_err=r.get("unfitted_err_hist", float("nan")),
                             abs_ratio=r.get("abs_ratio_peak_hist", float("nan")),
                             in_peak_comparison=incl, exclusion_reason=why))
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    f2 = lambda x, d=0: "--" if not np.isfinite(x) else f"{x:.{d}f}"
    L = [r"\begin{tabular}{llrrrrrrrl}", r"\toprule",
         r"Mat. & ID & $r_{50}$ (nm) & $\sigma_{\ln r}$ & Peak meas. & Peak model & Shift & Err.\ fitted (\%) & "
         r"Abs.\ ratio & Used \\", r"\midrule"]
    for r in recs:
        L.append(f"{r['material']} & {r['batch']}{r['colloid']} & {r['r_median_nm']:.1f} & {r['sigma_g']:.2f} & "
                 f"{r['peak_meas_nm']:.0f} & {r['peak_model_nm']:.0f} & {r['shift_nm']:+.0f} & "
                 f"{100 * r['shape_err_fitted']:.1f} & {f2(r['abs_ratio'], 2)} & "
                 + ("yes" if r["in_peak_comparison"] else r"no$^a$") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    Path(tex_path).write_text("\n".join(L) + "\n")
    return recs


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "figure":
        fp = argparse.ArgumentParser(description="figure and macros from two measured.json files")
        fp.add_argument("--ag", required=True)
        fp.add_argument("--au", required=True)
        fp.add_argument("--paper", required=True, help="paper directory (writes figs/measured.pdf, tables/measured.tex)")
        b = fp.parse_args(argv[1:])
        P = Path(b.paper)
        ag_res, au_res = json.loads(Path(b.ag).read_text()), json.loads(Path(b.au).read_text())
        m = figure(ag_res, au_res, P / "figs" / "measured.pdf", P / "tables" / "measured.tex")
        (P / "data").mkdir(parents=True, exist_ok=True)
        all_samples(ag_res, au_res, P / "tables" / "measured_all.tex", P / "data" / "measured_all.csv")
        print(json.dumps(m, indent=1))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--material", choices=list(DENSITY), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--path-cm", type=float, default=1.0, help="cuvette path length")
    ap.add_argument("--wl-min", type=float, default=350.0)
    ap.add_argument("--wl-max", type=float, default=1000.0)
    ap.add_argument("--optical-table", default=None,
                    help="refractiveindex.info YAML (tabulated nk) to use instead of the built-in Johnson-Christy "
                         "table for --material; used for the sensitivity to the optical constants")
    a = ap.parse_args(argv)
    if a.optical_table:
        import functools
        import openplasmofluid.materials.tabulated as tab
        base = tab._table.__wrapped__
        tab._table = functools.lru_cache(maxsize=None)(
            lambda name: tab._read_rii_yaml(Path(a.optical_table)) if name == a.material else base(name))
        tab._metal_ir_fit.cache_clear()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    batches, conc_file = find_batches(a.dir)
    if not batches:
        raise SystemExit(f"no 'extinction spectra'/'size distributions' pairs found in {a.dir}")
    conc = {}
    if conc_file is not None:
        t = read_table(conc_file)
        conc = {int(round(x)): float(c) for x, c in t[:, :2]}

    rows, curves = [], []
    for b, (fs, fd) in batches.items():
        S, D = read_table(fs), read_table(fd)
        wl_all = S[:, 0]
        sel = (wl_all >= a.wl_min) & (wl_all <= a.wl_max)
        wl = wl_all[sel]
        n_col = min(S.shape[1], D.shape[1]) - 1
        for j in range(n_col):
            meas = S[sel, j + 1]
            p = np.nan_to_num(D[:, j + 1])
            if not np.isfinite(meas).all() or p.sum() <= 0:
                continue
            hist, v_h, ln, v_ln, r_med, sg = model_spectra(a.material, D[:, 0], p, wl)
            k_h, k_ln = fit_scale(hist, meas), fit_scale(ln, meas)
            peak = lambda y: float(wl[int(np.argmax(y))])
            norm = meas.max()
            row = dict(batch=b, colloid=j + 1, r_median_nm=r_med, sigma_g=sg, fit_scale_hist=k_h,
                       wl_step_nm=float(np.median(np.diff(wl))),
                       peak_meas_nm=peak(meas), peak_hist_nm=peak(hist), peak_lognormal_nm=peak(ln),
                       shape_err_hist=float(np.mean(np.abs(k_h * hist - meas)) / norm),
                       shape_err_lognormal=float(np.mean(np.abs(k_ln * ln - meas)) / norm))
            # absolute comparison where the mass concentration is known (sample numbers = column order)
            key = j + 1
            if b == "F" and key in conc:
                N = conc[key] * 1e-3 / (DENSITY[a.material] * v_h)        # mg/L -> kg/m^3; particles/m^3
                A_h = N * hist * a.path_cm * 1e-2 / np.log(10)
                N_ln = conc[key] * 1e-3 / (DENSITY[a.material] * v_ln)
                A_ln = N_ln * ln * a.path_cm * 1e-2 / np.log(10)
                row.update(mass_mg_L=conc[key], abs_ratio_peak_hist=float(A_h.max() / meas.max()),
                           abs_ratio_peak_lognormal=float(A_ln.max() / meas.max()),
                           unfitted_err_hist=float(np.mean(np.abs(A_h - meas)) / norm))   # v0.7: nothing fitted
            rows.append(row)
            cur = dict(batch=b, colloid=j + 1, r_median_nm=r_med, wl=wl.tolist(), meas=meas.tolist(),
                       hist=(k_h * hist).tolist(), lognormal=(k_ln * ln).tolist())
            if "abs_ratio_peak_hist" in row:
                cur["abs_hist"] = A_h.tolist()
            curves.append(cur)
            print(f"{b}{j + 1}: r_med {r_med:5.1f} nm, sigma_g {sg:.2f}, peak meas/hist/ln "
                  f"{row['peak_meas_nm']:.0f}/{row['peak_hist_nm']:.0f}/{row['peak_lognormal_nm']:.0f} nm, "
                  f"shape err {row['shape_err_hist']:.3f}/{row['shape_err_lognormal']:.3f}"
                  + (f", abs ratio {row['abs_ratio_peak_hist']:.2f}" if "abs_ratio_peak_hist" in row else ""))
    (out / "measured.json").write_text(json.dumps(dict(material=a.material, rows=rows, curves=curves), indent=1))
    print(f"{len(rows)} colloids -> {out / 'measured.json'}")


if __name__ == "__main__":
    main()
