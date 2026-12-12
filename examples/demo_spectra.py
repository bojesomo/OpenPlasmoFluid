"""Demo: spectra of five candidate filters, and the PAR-vs-heat trade-off as concentration rises.

Run:  python examples/demo_spectra.py   -> demo_spectra.png, demo_metrics.csv
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openplasmofluid.forward import forward

OUT = Path(__file__).resolve().parent
L_MM = 10.0

# reference categorical palette (light mode), fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

CANDIDATES = {
    "ITO spheres, r 10 nm": dict(material="ITO", r0_nm=10, sigma_g=1.2),
    "Cu2-xS spheres, r 8 nm": dict(material="Cu2-xS", r0_nm=8, sigma_g=1.2),
    "SiO2@Au nanoshell, 60 + 8 nm": dict(material="SiO2", r0_nm=60, shell_material="Au", t_shell_nm=8, sigma_g=1.1),
    "Au spheres, r 10 nm": dict(material="Au", r0_nm=10, sigma_g=1.1),
}
SPECTRA_FV = {  # one representative loading per candidate for panel (a)
    "ITO spheres, r 10 nm": 2e-5,
    "Cu2-xS spheres, r 8 nm": 5e-6,
    "SiO2@Au nanoshell, 60 + 8 nm": 2e-6,
    "Au spheres, r 10 nm": 1e-6,
}
SWEEP = np.logspace(-7, -4, 13)


def design(sp, fv):
    return {"species": [dict(sp, f_v=fv)], "L_mm": L_MM}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    water = forward({"species": [], "L_mm": L_MM})
    rows = [dict(name="water only", f_v=0, **water["metrics"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    fig.patch.set_facecolor("white")

    # (a) spectra
    ax1.axvspan(400, 700, color="#f0f0f0", zorder=0)
    ax1.text(550, 1.02, "PAR", ha="center", va="bottom", fontsize=9, color=INK2)
    ax1.plot(water["wl_nm"], water["spectra"].T_hem, color="#9c9c9c", lw=2, ls="--", label="Water only")
    for (name, sp), c in zip(CANDIDATES.items(), SERIES):
        r = forward(design(sp, SPECTRA_FV[name]))
        ax1.plot(r["wl_nm"], r["spectra"].T_hem, color=c, lw=2,
                 label=f"{name}, f_v {SPECTRA_FV[name]:.0e}")
        rows.append(dict(name=name, f_v=SPECTRA_FV[name], **r["metrics"]))
    ax1.axvspan(750, 1350, color="#257de0", alpha=0.05, zorder=0)
    ax1.text(1050, 1.02, "NIR window for particles", ha="center", va="bottom", fontsize=9, color=INK2)
    ax1.set_xlim(300, 2500)
    ax1.set_ylim(0, 1.08)
    ax1.set_xlabel("Wavelength (nm)", color=INK, fontsize=10)
    ax1.set_ylabel("Hemispherical transmittance, 10 mm channel", color=INK, fontsize=10)
    ax1.set_title("(a) Water already blocks beyond ~1350 nm; particles only matter at 750-1350 nm", loc="left",
                  fontsize=11, color=INK, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=INK)
    style(ax1)

    # (b) trade-off sweep
    ax2.scatter([water["metrics"]["absorbed_particles_W"]], [water["metrics"]["T_PAR"]], s=60,
                color="#9c9c9c", zorder=3, edgecolor="white", linewidth=2)
    ax2.annotate("water only", (0, water["metrics"]["T_PAR"]), xytext=(8, 6), textcoords="offset points",
                 fontsize=8.5, color=INK2)
    for (name, sp), c in zip(CANDIDATES.items(), SERIES):
        xs, ys = [], []
        for fv in SWEEP:
            m = forward(design(sp, fv))["metrics"]
            xs.append(m["absorbed_particles_W"])
            ys.append(m["T_PAR"])
        ax2.plot(xs, ys, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.5, label=name.split(",")[0])
        ax2.annotate(name.split(",")[0], (xs[-4], ys[-4]), xytext=(6, 4), textcoords="offset points",
                     fontsize=8.5, color=INK)
    ax2.set_xlabel("Solar power absorbed by particles (W/m², AM1.5G)", color=INK, fontsize=10)
    ax2.set_ylabel("PAR photon transmittance", color=INK, fontsize=10)
    ax2.set_title("(b) Raising concentration trades PAR for heat", loc="left", fontsize=11,
                  color=INK, fontweight="bold")
    ax2.text(0.02, 0.03, "f_v swept 1e-7 to 1e-4, 13 steps per curve", transform=ax2.transAxes,
             fontsize=8.5, color=INK2)
    ax2.set_ylim(0, 1)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=INK)
    style(ax2)

    fig.tight_layout()
    fig.savefig(OUT / "demo_spectra.png", dpi=160)

    keys = ["name", "f_v", "T_PAR", "PPFD_umol", "R_FR", "blue_frac", "T_NIR", "T_solar",
            "selectivity", "absorbed_W", "absorbed_particles_W"]
    with open(OUT / "demo_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(f"{r['name']:32s} T_PAR {r['T_PAR']:.3f}  T_NIR {r['T_NIR']:.3f}  "
              f"sel {r['selectivity']:.2f}  particle heat {r['absorbed_particles_W']:.0f} W/m2")


if __name__ == "__main__":
    main()
