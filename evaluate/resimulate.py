from __future__ import annotations


from openplasmofluid.parallel import safe_pool
import numpy as np

from openplasmofluid import design_space
from openplasmofluid.forward import forward

_STATE = {}


def _init(family, tier, solar, n_nodes):
    from openplasmofluid.parallel import limit_threads
    limit_threads(1)
    _STATE.update(family=family, tier=tier, solar=solar, n_nodes=n_nodes)


def _sim(raw):
    spec = design_space.get(_STATE["family"])
    raw = np.asarray(raw)
    if spec.violations(raw):
        return None
    design = spec.to_design(raw)
    r = forward(design, tier=_STATE["tier"], solar=_STATE["solar"], n_nodes=_STATE["n_nodes"])
    m = r["metrics"]
    return r["spectra"].T_hem, m["T_ePAR"], m["absorbed_particles_W"], m, design_space.total_f_v(design)


def resimulate(family, proposals, tier="adding_doubling", solar="AM1.5G", workers=4, n_nodes=9, engine="auto",
               device="cpu"):
    """proposals: (n, M, d) raw designs -> list of lists of
    (T_hem, T_ePAR, absorbed_particles_W, metrics dict, total f_v), or None for an invalid design.
    n_nodes must match the size quadrature the data were generated with (task meta)."""
    from openplasmofluid.fast import resolve_engine, simulate_many
    n, M, d = proposals.shape
    flat = proposals.reshape(n * M, d)
    if resolve_engine(engine, tier) == "reference":
        with safe_pool(None, workers, initializer=_init, initargs=(family, tier, solar, n_nodes)) as p:
            res = p.map(_sim, flat.tolist(), chunksize=4)
        return [res[i * M:(i + 1) * M] for i in range(n)]
    spec = design_space.get(family)
    ok = [not spec.violations(r) for r in flat]
    designs = [spec.to_design(r) for r, v in zip(flat, ok) if v]
    sims = iter(simulate_many(designs, tier, solar, n_nodes, "fast", workers, device))
    res = []
    for v, raw in zip(ok, flat):
        if not v:
            res.append(None)
            continue
        design = spec.to_design(raw)
        r = next(sims)
        m = r["metrics"]
        res.append((r["spectra"].T_hem, m["T_ePAR"], m["absorbed_particles_W"], m, design_space.total_f_v(design)))
    return [res[i * M:(i + 1) * M] for i in range(n)]


def diversity(spec, designs):
    if len(designs) < 2:
        return 0.0
    N = spec.normalise(np.array(designs))
    dists = [np.linalg.norm(N[i] - N[j]) for i in range(len(N)) for j in range(i + 1, len(N))]
    return float(np.mean(dists))


TOLERANCES = (0.0025, 0.005, 0.01, 0.02)   # v0.7: 0.0025 added for threshold sensitivity
LOADING_BINS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4)


def score_t1(spec, task, proposals, sims):
    """Re-simulation error, success at several tolerances, skill vs plain water, and a
    breakdown by the loading (volume fraction) of the test design behind each target."""
    targets = task["target_T_hem"]
    top1, best, valid, div = [], [], [], []
    for i, row in enumerate(sims):
        errs = [np.mean(np.abs(s[0] - targets[i])) if s is not None else np.inf for s in row]
        top1.append(errs[0]); best.append(min(errs))
        valid.append(np.mean([s is not None for s in row]))
        div.append(diversity(spec, [proposals[i, j] for j, s in enumerate(row) if s is not None]))
    top1, best = np.array(top1), np.array(best)
    fin = lambda x: float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan")
    out = {"resim_MAE_top1": fin(top1), "resim_MAE_bestM": fin(best)}
    # v0.7: band-resolved, photon-weighted and peak errors of the best proposal
    band = _band_errors(sims, targets, best)
    for k, v in band.items():
        out[k] = fin(v)
    for tol in TOLERANCES:
        out[f"success_rate@MAE<={tol}"] = float(np.mean(best <= tol))
    if "contrast" in task:
        ref = np.asarray(task["contrast"], dtype=float)
        out["water_ref_MAE"] = float(np.mean(ref))
        # skill: 1 = perfect, 0 = no better than the best plain-water channel, < 0 = worse
        out["skill_vs_water"] = float(1 - fin(best) / np.mean(ref)) if np.mean(ref) > 0 else float("nan")
        out["min_contrast"] = float(task.get("min_contrast", np.nan))
    if "reference_f_v" in task:
        fv = np.asarray(task["reference_f_v"], dtype=float)
        by = {}
        for lo, hi in zip(LOADING_BINS[:-1], LOADING_BINS[1:]):
            m = (fv >= lo) & (fv < hi) if hi < LOADING_BINS[-1] else (fv >= lo) & (fv <= hi)
            if m.any():
                row = {"n": int(m.sum()), "resim_MAE_bestM": fin(best[m])}
                if "contrast" in task:
                    row["water_ref_MAE"] = float(np.mean(np.asarray(task["contrast"])[m]))
                by[f"{lo:.0e}-{hi:.0e}"] = row
        out["by_loading"] = by
    out.update(validity=float(np.mean(valid)), diversity=float(np.mean(div)),
               n_targets=len(sims), M=proposals.shape[1])
    out["_per_instance"] = best                     # best-of-M MAE per target (not written to leaderboards)
    out["_per_instance_extra"] = band
    return out


def _band_errors(sims, targets, best):
    """Errors of the best-of-M proposal per target: PAR (400-700 nm) and particle-window (750-1350 nm) MAE,
    AM1.5G photon-weighted MAE over 300-2500 nm, and the shift (nm) of the transmittance minimum in 400-1350 nm."""
    from openplasmofluid.grid import WAVELENGTH_NM as WL
    from openplasmofluid.solar import solar_spectrum
    from openplasmofluid.grid import C, H
    wl_s, E = solar_spectrum("AM1.5G")
    ph = np.interp(WL, wl_s, E * wl_s * 1e-9 / (H * C))
    ph = ph / ph.sum()
    par = (WL >= 400) & (WL <= 700)
    nir = (WL >= 750) & (WL <= 1350)
    win = (WL >= 400) & (WL <= 1350)
    out = {k: [] for k in ("MAE_PAR", "MAE_750_1350", "MAE_photon_weighted", "dip_shift_nm")}
    for i, row in enumerate(sims):
        errs = [np.mean(np.abs(s[0] - targets[i])) if s is not None else np.inf for s in row]
        j = int(np.argmin(errs))
        if row[j] is None:
            for k in out:
                out[k].append(np.inf)
            continue
        d = np.abs(row[j][0] - targets[i])
        out["MAE_PAR"].append(float(d[par].mean()))
        out["MAE_750_1350"].append(float(d[nir].mean()))
        out["MAE_photon_weighted"].append(float((d * ph).sum()))
        out["dip_shift_nm"].append(float(abs(WL[win][np.argmin(row[j][0][win])] - WL[win][np.argmin(targets[i][win])])))
    return {k: np.array(v) for k, v in out.items()}


def score_t2(spec, task, proposals, sims):
    """T2 / T2X: does any proposal meet both lower bounds (T_ePAR, absorbed_particles_W)?

    best_margin is the signed margin of the best proposal (tasks.pareto.margin):
    >= 0 met, < 0 missed by that much. For T2X (beyond the training front)
    near-misses still count through the margin.
    """
    from tasks.pareto import margin as _margin
    C = task["constraints"]
    succ, best, valid, div = [], [], [], []
    for i, row in enumerate(sims):
        m = [float(_margin(s[1], s[2], C[i, 0], C[i, 1])) if s is not None else -np.inf for s in row]
        ok = [x >= 0 for x in m]
        succ.append(any(ok))
        best.append(max(m))
        valid.append(np.mean([s is not None for s in row]))
        div.append(diversity(spec, [proposals[i, j] for j, k in enumerate(ok) if k]))
    best = np.array(best)
    fin = best[np.isfinite(best)]
    out = {"success_rate": float(np.mean(succ)),
           "best_margin_mean": float(np.mean(fin)) if fin.size else float("nan"),
           "best_margin_median": float(np.median(fin)) if fin.size else float("nan"),
           "validity": float(np.mean(valid)), "diversity_of_successes": float(np.mean(div))}
    for k in ("test_share_feasible", "train_share_feasible"):
        if k in task:
            out[f"{k}_mean"] = float(np.mean(task[k]))
    out.update(n_targets=len(sims), M=proposals.shape[1])
    out["_per_instance"] = best                     # best signed margin per target
    return out


def score_t3(spec, task, proposals, sims):
    """T3: per crop profile, the best score among proposals that meet all its constraints.
    score_ratio_vs_data = best proposal score / best feasible score in the data (train if the
    task was built with --train, else test): > 1 beats every design in the data."""
    from openplasmofluid import crops
    profiles = task["profiles"]
    ref = task["train_best_score"] if "train_best_score" in task else task["test_best_score"]
    per, succ, ratios, valid = {}, [], [], []
    for i, row in enumerate(sims):
        p = profiles[i]
        feas = [s for s in row if s is not None and not crops.violations(s[3], p)]
        best = max((crops.score(s[3], p) for s in feas), default=float("nan"))
        succ.append(bool(feas))
        r = best / ref[i] if feas and np.isfinite(ref[i]) and ref[i] > 0 else float("nan")
        ratios.append(r)
        valid.append(np.mean([s is not None for s in row]))
        per[p.get("_name", f"profile_{i}")] = {"feasible": bool(feas), "best_score": best,
                                               "data_best_score": float(ref[i]), "score_ratio_vs_data": r}
    rr = np.array(ratios, float)
    return {"success_rate": float(np.mean(succ)),
            "score_ratio_vs_data_mean": float(np.nanmean(rr)) if np.isfinite(rr).any() else float("nan"),
            "validity": float(np.mean(valid)), "by_profile": per,
            "n_targets": len(sims), "M": proposals.shape[1]}


def score_t4(spec, task, proposals, sims):
    """T4: per loading budget, hypervolume of the proposals that respect the budget, in the
    (T_ePAR, absorbed_particles_W / 1000) plane above the origin, divided by the data front's
    hypervolume under the same budget (train if built with --train, else test)."""
    from tasks.pareto import hypervolume_2d
    budgets = task["budgets"]
    ref = task["train_ref_hv"] if "train_ref_hv" in task else task["test_ref_hv"]
    per, ratios, valid, within, ratios_o = {}, [], [], [], []
    for i, row in enumerate(sims):
        ok = [s for s in row if s is not None and s[4] <= budgets[i] * (1 + 1e-9)]
        hv = hypervolume_2d([s[1] for s in ok], [s[2] for s in ok]) if ok else 0.0
        r = hv / ref[i] if ref[i] > 0 else float("nan")
        ratios.append(r)
        valid.append(np.mean([s is not None for s in row]))
        within.append(len(ok) / len(row))
        per[f"{budgets[i]:g}"] = {"hypervolume": hv, "data_hypervolume": float(ref[i]),
                                  "hv_ratio_vs_data": r, "share_within_budget": len(ok) / len(row)}
        if "train_oracle_hv_M" in task:            # v0.7: equal-cardinality reference (best M-subset of the front)
            o = float(task["train_oracle_hv_M"][i])
            per[f"{budgets[i]:g}"]["oracle_M_hypervolume"] = o
            per[f"{budgets[i]:g}"]["hv_ratio_vs_oracle_M"] = hv / o if o > 0 else float("nan")
            ratios_o.append(hv / o if o > 0 else float("nan"))
    extra = {"hv_ratio_vs_oracle_M_mean": float(np.nanmean(ratios_o))} if ratios_o else {}
    return {**extra, "hv_ratio_vs_data_mean": float(np.nanmean(ratios)), "validity": float(np.mean(valid)),
            "share_within_budget": float(np.mean(within)), "by_budget": per,
            "n_targets": len(sims), "M": proposals.shape[1]}
