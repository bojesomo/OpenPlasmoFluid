"""Revision outputs (v0.7) for the benchmark paper: machine-readable results, paired statistics,
reachability, cost curves, new tasks and verification tables. Called by experiments.report, or

  python -m experiments.report_revision --config experiments/configs/benchmark.yaml --out ../npj_paper

Writes
  <out>/data/leaderboard.csv, leaderboard.json      every leaderboard row, unrounded
  <out>/data/per_target_scores.csv                  per run, per target: score and band errors
  <out>/data/paired_stats.json                      win/tie/loss, bootstrap intervals, effects
  <out>/data/reachability.json                      T2X targets reached / unresolved
  <out>/tables/rev_*.tex                            LaTeX tables for the main text and SI
  <out>/tables/rev_numbers.tex                      claim macros computed from unrounded values
  <out>/figs/cost_curves.pdf                        T1 error vs wall time and vs exact calls
Every value is computed from <results>/leaderboard.jsonl, runs/*.inst.npz, tasks/*.npz, verify.json and
tuning/best.json; missing inputs are skipped with a note, so the script can run on partial results.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

FAMS = ["F1", "F2", "F3A", "F3B", "F4"]
FAM_NAME = {"F1": "Spheres", "F2": "Core--shells", "F3A": "Rods", "F3B": "Plates", "F4": "Blends"}
NAME = {"knn": "$k$-NN lookup", "gbt_search": "GBT surrogate search", "mlp_surrogate": "MLP surrogate + gradients",
        "tandem": "Tandem network", "direct": "Direct regression", "mdn": "Mixture density network",
        "cvae": "Conditional VAE", "flow_matching": "Flow matching", "physics_torch": "Differentiable physics",
        "hybrid": "Hybrid (flow + gradients)", "bo": "Bayesian optimisation", "physics_fd": "Finite-difference L-BFGS-B",
        "de": "Differential evolution", "cmaes": "CMA-ES", "nsga2": "NSGA-II", "de_reach": "DE (reach reference)",
        "generating": "Generating design",
        "pt_no_steps": "DP: no gradient steps", "pt_random_starts": "DP: random starts",
        "pt_exact_transport": "DP: exact transport", "pt_steps_200": "DP: 200 steps",
        "pt_structures": "DP: structure-diverse starts", "pt_structures_exact": "DP: structure starts, exact transport",
        "hybrid_gen_only": "Hybrid: generative starts only", "hybrid_random": "Hybrid: random pool",
        "hybrid_knn": "Hybrid: $k$-NN pool", "hybrid_structures": "Hybrid: structure-diverse pool",
        "hybrid_steps_200": "Hybrid: 200 steps", "hybrid_tuned_200": "Hybrid: tuned flow, 200 steps"}
for _k, _v in (("pt_steps", "DP: {} steps"), ("hybrid_steps", "Hybrid: {} steps"), ("de_b", "DE: {} sims"),
               ("cmaes_b", "CMA-ES: {} sims"), ("bo_b", "BO: {} sims"), ("pfd_b", "FD L-BFGS-B: {} sims")):
    for _n in (10, 25, 50, 100, 200, 500):
        NAME.setdefault(f"{_k}_{_n}" if _k.endswith("steps") else f"{_k}{_n}", _v.format(_n))
# per-target score of each task: (leaderboard key, higher is better, tie tolerance)
TASKS = {"T1": ("resim_MAE_bestM", False, 2.5e-4), "T1N": ("resim_MAE_bestM", False, 2.5e-4),
         "T1P": ("resim_MAE_bestM", False, 2.5e-4), "T1H": ("resim_MAE_bestM", False, 2.5e-4),
         "T2X": ("best_margin_median", True, 1e-3), "T2R": ("best_margin_median", True, 1e-3)}
REFERENCE = "hybrid"          # paired statistics: every method against this one
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def say(*a):
    print("[report_revision]", *a)


def nm(m):
    return NAME.get(m, m.replace("_", r"\_"))


def load_rows(res, cfg=None):
    p = res / "leaderboard.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    if cfg is not None:
        from experiments.run import unique_rows
        rows = unique_rows(rows, cfg)
    return rows


def ing(r, *grids):
    """True if the run belongs to any of the grids."""
    gs = r.get("grids", [r.get("grid")])
    return any(g in gs for g in grids)


def f3(x, d=1, s=1e3):
    return "--" if x is None or not np.isfinite(x) else f"{x * s:.{d}f}"


# ------------------------------------------------------------------ machine-readable exports
def export(res, out, rows):
    D = out / "data"
    D.mkdir(parents=True, exist_ok=True)
    (D / "leaderboard.json").write_text(json.dumps(rows, indent=1))
    flat = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows]
    keys = sorted({k for r in flat for k in r})
    with open(D / "leaderboard.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(flat)
    # per-target scores
    n = 0
    with open(D / "per_target_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "grid", "family", "task", "method", "seed", "target", "score", "MAE_PAR",
                    "MAE_750_1350", "MAE_photon_weighted", "dip_shift_nm"])
        for r in rows:
            p = res / "runs" / f"{r['run_id']}.inst.npz"
            if not p.exists():
                continue
            z = np.load(p)
            sc = z["score"]
            ex = [z[k] if k in z.files else np.full(sc.shape, np.nan)
                  for k in ("MAE_PAR", "MAE_750_1350", "MAE_photon_weighted", "dip_shift_nm")]
            for i in range(sc.size):
                w.writerow([r["run_id"], r.get("grid"), r["family"], r["task"], r["method"], r.get("seed"), i,
                            repr(float(sc[i]))] + [repr(float(e[i])) for e in ex])
                n += 1
    say(f"exported {len(rows)} leaderboard rows and {n} per-target scores")


# ------------------------------------------------------------------ paired statistics
def per_target(res, rows, F, T, m, grid=None):
    """(n_seeds, n_targets) array of per-target scores, seeds in sorted order."""
    rs = sorted([r for r in rows if r["family"] == F and r["task"] == T and r["method"] == m
                 and (grid is None or ing(r, grid)) and not r.get("train_size_req")],
                key=lambda r: r.get("seed", 0))
    arrs = []
    for r in rs:
        p = res / "runs" / f"{r['run_id']}.inst.npz"
        if p.exists():
            arrs.append(np.load(p)["score"].astype(float))
    if not arrs:
        return None
    L = min(a.size for a in arrs)
    return np.array([a[:L] for a in arrs])


def hier_bootstrap(diff, B=2000, seed=0, stat=np.nanmean):
    """diff: (n_seeds, n_targets). Resample seeds, then targets (shared across the resampled seeds)."""
    rng = np.random.default_rng(seed)
    S, N = diff.shape
    out = np.empty(B)
    for b in range(B):
        s = rng.integers(0, S, S)
        t = rng.integers(0, N, N)
        out[b] = stat(diff[np.ix_(s, t)])
    return np.nanquantile(out, [0.025, 0.975]).tolist()


def paired(res, rows, families, tasks, ref=REFERENCE):
    """Each method against `ref`, per family and task, on the targets both attempted. Sign convention:
    delta > 0 means `ref` is better (lower error, or larger margin)."""
    out = {}
    for T in tasks:
        if T not in TASKS:
            continue
        _, higher, tol = TASKS[T]
        for F in families:
            A = per_target(res, rows, F, T, ref, grid=None)
            if A is None:
                continue
            for m in sorted({r["method"] for r in rows if r["family"] == F and r["task"] == T} - {ref}):
                Bm = per_target(res, rows, F, T, m)
                if Bm is None:
                    continue
                L = min(A.shape[1], Bm.shape[1])
                a = np.nanmean(A[:, :L], 0)              # seed-averaged per-target scores
                b = np.nanmean(Bm[:, :L], 0)
                d = (a - b) if higher else (b - a)      # > 0: ref better
                d = np.where(np.isfinite(d), d, 0.0)
                S = min(A.shape[0], Bm.shape[0])
                D2 = ((A[:S, :L] - Bm[:S, :L]) if higher else (Bm[:S, :L] - A[:S, :L]))
                D2 = np.where(np.isfinite(D2), D2, 0.0)
                win, loss = int(np.sum(d > tol)), int(np.sum(d < -tol))
                rec = dict(n_targets=int(L), seeds_ref=int(A.shape[0]), seeds_other=int(Bm.shape[0]),
                           tie_tolerance=tol, ref_wins=win, ties=int(L - win - loss), ref_losses=loss,
                           mean_delta=float(np.mean(d)), median_delta=float(np.median(d)),
                           mean_delta_ci95=hier_bootstrap(D2), median_delta_ci95=hier_bootstrap(D2, stat=np.nanmedian),
                           rank_biserial=float((win - loss) / L) if L else float("nan"),
                           ref_mean=float(np.nanmean(a)), other_mean=float(np.nanmean(b)))
                if not higher and np.nanmean(b) > 0:
                    rec["relative_change_pct"] = float(100 * (np.nanmean(a) - np.nanmean(b)) / np.nanmean(b))
                out[f"{F}|{T}|{m}"] = rec
    return out


def paired_table(path, P, families, T="T1"):
    meths = sorted({k.split("|")[2] for k in P if k.split("|")[1] == T})
    if not meths:
        return
    # p-columns with a line break in each cell, so that the table fits the page width (and can break
    # across pages as a longtable)
    col = r">{\centering\arraybackslash}p{2.15cm}"
    L = [r"\begin{tabular}{>{\raggedright\arraybackslash}p{3.3cm}" + col * len(families) + "}", r"\toprule",
         "Method & " + " & ".join(FAM_NAME[F] for F in families) + r" \\", r"\midrule"]
    for m in meths:
        cells = []
        for F in families:
            r = P.get(f"{F}|{T}|{m}")
            if r is None:
                cells.append("--")
                continue
            lo, hi = r["mean_delta_ci95"]
            cells.append(f"{r['ref_wins']}/{r['ties']}/{r['ref_losses']}\\newline"
                         f"{{\\scriptsize[{lo * 1e3:+.2f}, {hi * 1e3:+.2f}]}}")
        L.append(nm(m) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ reachability (T2X vs T2R)
def reachability(res, rows, families):
    """A T2X target is 'reached' if any proposal of any method and seed met both constraints (margin >= 0),
    including the large-budget DE reference; otherwise it is 'unresolved' (not proven unreachable)."""
    out = {}
    for F in families:
        runs = [r for r in rows if r["family"] == F and r["task"] == "T2X"]
        best, per_m = None, {}
        for r in runs:
            p = res / "runs" / f"{r['run_id']}.inst.npz"
            if not p.exists():
                continue
            s = np.load(p)["score"].astype(float)
            s = np.where(np.isfinite(s), s, -np.inf)
            best = s if best is None else np.maximum(best[:s.size], s[:best.size])
            per_m.setdefault(r["method"], []).append(s)
        if best is None:
            continue
        reached = best >= 0
        rec = dict(n_targets=int(best.size), reached=int(reached.sum()), unresolved=int((~reached).sum()),
                   reached_by_reference_only=0, by_method={})
        ref = per_m.get("de_reach")
        if ref is not None:
            others = np.max([np.max(v, 0)[:best.size] for k, v in per_m.items() if k != "de_reach"] or
                            [np.full(best.size, -np.inf)], 0)
            rec["reached_by_reference_only"] = int(np.sum((np.max(ref, 0)[:best.size] >= 0) & (others < 0)))
        for m, v in per_m.items():
            sm = np.mean([x[:best.size] >= 0 for x in v], 0)           # success averaged over seeds
            rec["by_method"][m] = dict(success_all=float(np.mean(sm)),
                                       success_on_reached=float(np.mean(sm[reached])) if reached.any() else None,
                                       median_margin_unresolved=float(np.median(np.mean(v, 0)[:best.size][~reached]))
                                       if (~reached).any() else None)
        t2r = [r for r in rows if r["family"] == F and r["task"] == "T2R"]
        rec["T2R_success_by_method"] = {m: float(np.mean([r["success_rate"] for r in t2r if r["method"] == m]))
                                        for m in {r["method"] for r in t2r}}
        out[F] = rec
    return out


def reach_table(path, R, families, methods):
    """Families as columns; two blocks of rows: success (%) on the reached T2X targets and on T2R."""
    if not R:
        return
    fams = [F for F in families if F in R]
    pc = lambda x: "--" if x is None else f"{100 * x:.0f}"
    L = [r"\begin{tabular}{l" + "c" * len(fams) + "}", r"\toprule",
         "Method & " + " & ".join(FAM_NAME[F] for F in fams) + r" \\", r"\midrule",
         "T2X targets reached / total & " + " & ".join(f"{R[F]['reached']}/{R[F]['n_targets']}" for F in fams)
         + r" \\", r"\midrule",
         rf"\multicolumn{{{len(fams) + 1}}}{{l}}{{\textit{{Success on the reached T2X targets (\%)}}}} \\"]
    for m in methods:
        cells = [pc(R[F]["by_method"].get(m, {}).get("success_on_reached")) for F in fams]
        if any(c != "--" for c in cells):
            L.append(nm(m) + " & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", rf"\multicolumn{{{len(fams) + 1}}}{{l}}{{\textit{{Success on the certified T2R targets (\%)}}}} \\"]
    for m in methods:
        cells = [pc(R[F]["T2R_success_by_method"].get(m)) for F in fams]
        if any(c != "--" for c in cells):
            L.append(nm(m) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ simple per-task tables
def comparison_rows(rows):
    """Runs at the full training-set size: all grids except data_efficiency (and any run that asked for a
    reduced training set)."""
    return [r for r in rows if not ing(r, "data_efficiency") and not r.get("train_size_req")]


def mean_over_seeds(rows, F, T, m, key, grid=None):
    v = [r[key] for r in rows if r["family"] == F and r["task"] == T and r["method"] == m and key in r
         and r[key] is not None and (grid is None or ing(r, grid)) and not r.get("train_size_req")]
    v = [float(x) for x in v if np.isfinite(float(x))]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), len(v)) if v else None


def t1h_reference_row(path, res, families):
    """Add the error of the generating design (stored in the T1H task files) as a reference row."""
    path = Path(path)
    if not path.exists():
        return
    src = path.read_text()
    head = src.split(r"\midrule", 1)[0]
    cols = re.findall(r"& ([^&\\]+)", head.split("Method", 1)[1].split(r"\\")[0])
    name_to_F = {v: k for k, v in FAM_NAME.items()}
    vals = []
    for c in cols:
        f = Path(res) / "tasks" / f"{name_to_F.get(c.strip(), c.strip())}_T1H.npz"
        vals.append(f"{1e3 * float(np.mean(np.load(f, allow_pickle=True)['generating_design_MAE'])):.2f}"
                    if f.exists() else "---")
    if all(v == "---" for v in vals):
        return
    row = "Generating design & " + " & ".join(vals) + r" \\" + "\n" + r"\addlinespace[2pt]" + "\n"
    path.write_text(src.replace(r"\midrule" + "\n", r"\midrule" + "\n" + row, 1))


def metric_table(path, rows, families, T, methods, key, scale=1e3, digits=1, higher=False, grid=None):
    fams = [F for F in families if any(r["family"] == F and r["task"] == T for r in rows)]
    if not fams:
        return
    L = [r"\begin{tabular}{l" + "c" * len(fams) + "}", r"\toprule",
         "Method & " + " & ".join(FAM_NAME[F] for F in fams) + r" \\", r"\midrule"]
    best = {}
    for F in fams:
        vals = {m: mean_over_seeds(rows, F, T, m, key, grid) for m in methods}
        vals = {m: v[0] for m, v in vals.items() if v}
        if vals:
            best[F] = (max if higher else min)(vals.values())
    for m in methods:
        cells = []
        for F in fams:
            v = mean_over_seeds(rows, F, T, m, key, grid)
            if not v:
                cells.append("--")
                continue
            s = f"{v[0] * scale:.{digits}f}"
            if np.isfinite(v[1]):
                s += rf"{{\scriptsize$\pm${v[1] * scale:.{digits}f}}}"
            if F in best and abs(v[0] - best[F]) < 1e-15:
                s = rf"\textbf{{{s}}}"
            cells.append(s)
        if any(c != "--" for c in cells):
            L.append(nm(m) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


def band_table(path, rows, families, methods, T="T1"):
    keys = [("resim_MAE_bestM", "All"), ("MAE_PAR", "PAR"), ("MAE_750_1350", "750--1350"),
            ("MAE_photon_weighted", "Photon-w."), ("dip_shift_nm", "Dip shift (nm)")]
    fams = [F for F in families if any(r["family"] == F and r["task"] == T for r in rows)]
    L = [r"\begin{tabular}{ll" + "c" * len(keys) + "}", r"\toprule",
         "Family & Method & " + " & ".join(k[1] for k in keys) + r" \\", r"\midrule"]
    for F in fams:
        for m in methods:
            cells = []
            for k, _ in keys:
                v = mean_over_seeds(rows, F, T, m, k)
                cells.append("--" if not v else (f"{v[0]:.1f}" if k == "dip_shift_nm" else f"{v[0] * 1e3:.2f}"))
            if any(c != "--" for c in cells):
                L.append(f"{FAM_NAME[F]} & {nm(m)} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    path.write_text("\n".join(L) + "\n")


def ood_label(F, rule):
    k, v = rule.split("=", 1)
    what = {"material": f"{v.replace('Cu2-xS', 'Cu$_{2-x}$S')} held out", "shell": f"{v} shells held out",
            "kind": f"{v}s held out", "size_above": f"$r_0>{v}$\\,nm held out"}.get(k, rule.replace("_", " "))
    return rf"\shortstack{{{FAM_NAME.get(F, F)}:\\{what}}}"


def ood_table(path, rows, methods):
    rs = [r for r in rows if ing(r, "ood")]
    if not rs:
        return
    splits = sorted({(r["family"], r["ood_rule"]) for r in rs})
    L = [r"\begin{tabular}{l" + "c" * len(splits) + "}", r"\toprule",
         "Method & " + " & ".join(ood_label(F, rule) for F, rule in splits) + r" \\", r"\midrule"]
    for m in methods:
        cells = []
        for F, rule in splits:
            v = [r["resim_MAE_bestM"] for r in rs if r["family"] == F and r["ood_rule"] == rule and r["method"] == m]
            cells.append(f"{np.mean(v) * 1e3:.2f}" if v else "--")
        if any(c != "--" for c in cells):
            L.append(nm(m) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


def t3_table(path, rows, families, methods):
    rs = [r for r in rows if r["task"] == "T3" and isinstance(r.get("by_profile"), dict)]
    profs = sorted({p for r in rs for p in r["by_profile"]})
    if not profs:
        return
    fams = [F for F in families if any(r["family"] == F for r in rs)]
    L = [r"\begin{tabular}{ll" + "c" * len(profs) + "}", r"\toprule",
         "Family & Method & " + " & ".join(p.replace("_", " ") for p in profs) + r" \\", r"\midrule"]
    for F in fams:
        for m in methods:
            cells = []
            for p in profs:
                v = [r["by_profile"][p]["score_ratio_vs_data"] for r in rs if r["family"] == F and r["method"] == m
                     and p in r["by_profile"]]
                v = [x for x in v if x is not None and np.isfinite(x)]
                cells.append(f"{np.mean(v):.3f}" if v else "--")
            if any(c != "--" for c in cells):
                L.append(f"{FAM_NAME[F]} & {nm(m)} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    path.write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ cost
NO_TRAINING = {"knn", "bo", "physics_fd", "de", "cmaes", "nsga2", "de_reach", "physics_torch"}


def per_target_seconds(r):
    """Wall time of a method's run divided by its number of targets: the cost axis of the equal-cost
    comparison (Fig. 7) and the 'Run' column of the cost table. The run time is measured inside the method's
    process, from after the data are loaded to the saving of the proposals; it therefore includes the training
    of the method's own models (every run trains them from scratch; nothing is shared between runs or tasks)
    and the search, but not the re-simulation scoring, the generation of the training data or the one-off
    training of the shared TransportNet. Rows from before v0.7 lack wall_seconds; the runner's
    method_seconds (the same interval plus process start-up and data loading) is used instead."""
    return float(r.get("wall_seconds") or r.get("method_seconds") or np.nan) / max(1, int(r.get("n_targets") or 1))


def cost_table(path, res, rows, families, methods):
    """Cost per family and method on T1 (means over the seeds of the main and exact-simulator grids):
    Gen., one-off generation of the family's training data (h), shared by every method that uses it;
    Train, training time inside each run (s), where the method records it separately; Run, wall time of
    the run per target (s), as on the cost axis of Fig. 7 (see per_target_seconds); Exact and Twin,
    simulations per run; Score, re-simulation scoring of all proposals (s)."""
    gen = {}
    for F in families:
        s = 0.0
        for f in (res / "data" / F).glob("train_*.npz"):
            try:
                s += float(json.loads(str(np.load(f, allow_pickle=True)["meta"]))["seconds"])
            except Exception:  # noqa: BLE001
                pass
        gen[F] = s
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"Family & Method & Gen.\ (h) & Train (s) & Run (s/target) & Exact & Twin & Score (s) \\",
         r"\midrule"]
    for F in families:
        for m in methods:
            rs = [r for r in rows if r["family"] == F and r["task"] == "T1" and r["method"] == m
                  and ing(r, "main", "exact_model")]
            if not rs:
                continue
            g = lambda k: np.mean([float(r.get(k) or 0) for r in rs])
            uses_data = m not in ("physics_fd_cold",)
            tr = [r.get("train_seconds") for r in rs if r.get("train_seconds") is not None]
            tr_s = f"{np.mean(tr):.0f}" if tr else ("0" if m in NO_TRAINING else "in run")
            L.append(f"{FAM_NAME[F]} & {nm(m)} & {gen[F] / 3600 if uses_data else 0:.2f} & {tr_s} & "
                     f"{np.mean([per_target_seconds(r) for r in rs]):.2f} & {g('forward_calls'):.0f} & "
                     f"{g('twin_evals'):.0f} & {g('score_seconds'):.0f}" + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    path.write_text("\n".join(L) + "\n")


def fig_cost_curves(path, rows, families):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = [r for r in rows if ing(r, "cost_curves", "main", "exact_model") and r["task"] == "T1"]
    fams = [F for F in families if any(r["family"] == F and ing(r, "cost_curves") for r in rs)]
    if not fams:
        return
    groups = {"Differentiable physics": r"^(physics_torch|pt_steps_\d+)$", "Hybrid": r"^(hybrid|hybrid_steps_\d+)$",
              "Differential evolution": r"^(de|de_b\d+)$", "CMA-ES": r"^(cmaes|cmaes_b\d+)$",
              "Bayesian optimisation": r"^(bo|bo_b\d+)$", "Finite-difference L-BFGS-B": r"^(physics_fd|pfd_b\d+)$",
              "Flow matching": r"^flow_matching$", "$k$-NN lookup": r"^knn$"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2})
    fig, axes = plt.subplots(1, len(fams), figsize=(3.2 * len(fams), 3.0), squeeze=False)
    for ax, F in zip(axes[0], fams):
        for (lab, pat), c in zip(groups.items(), PAL):
            pts = defaultdict(list)
            for r in rs:
                if r["family"] == F and re.match(pat, r["method"]):
                    t = per_target_seconds(r)
                    pts[r["method"]].append((t, float(r["resim_MAE_bestM"])))
            xy = sorted((np.mean([p[0] for p in v]), np.mean([p[1] for p in v])) for v in pts.values())
            if xy:
                x, y = zip(*xy)
                ax.plot(x, np.array(y) * 1e3, "-o", color=c, lw=2, ms=4, label=lab, mec="white", mew=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter
        plain = FuncFormatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(plain)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_title(FAM_NAME[F], color=INK)
        ax.set_xlabel("Wall time per target (s)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel(r"T1 MAE ($\times10^{-3}$)")
    h, lbl = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.legend(h, lbl, loc="lower center", ncol=min(4, max(2, 2 * len(fams))), frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=8)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ verification tables (SI)
def verify_tables(T, res):
    p = res / "verify.json"
    if not p.exists():
        say("no verify.json; run  python -m experiments.run --config ... --stage verify")
        return {}
    v = json.loads(p.read_text())
    def esc(s):   # escape text, leave $...$ math alone
        parts = str(s).split("$")
        return "$".join(q if i % 2 else q.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")
                        .replace("^", r"\textasciicircum{}") for i, q in enumerate(parts))
    # optical constants provenance
    rows = [r"\begin{tabular}{p{1.4cm}p{3.6cm}p{1.9cm}p{6.2cm}}", r"\toprule",
            r"Material & Source & Range (nm) & Interpolation and extrapolation \\", r"\midrule"]
    for k, o in v.get("optics", {}).items():
        rng = o.get("range_nm", ["", ""])
        rows.append(f"{esc(k)} & {esc(o.get('source', ''))} & {rng[0]:g}--{rng[1]:g} & {esc(o.get('rule', ''))}" + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (T / "rev_optics.tex").write_text("\n".join(rows) + "\n")
    # spheroid sphere limit
    sl = v.get("spheroid", {}).get("sphere_limit", {})
    if sl:
        # largest error over wavelength relative to the Mie peak value, for extinction and for absorption
        rows = [r"\begingroup\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lccccccccc}", r"\toprule",
                r" & \multicolumn{3}{c}{Quasi-static} & \multicolumn{3}{c}{MLWA} & \multicolumn{3}{c}{Kuwata et al.} \\",
                r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
                r"Particle & $C_\mathrm{ext}$ & $C_\mathrm{abs}$ & Peak & $C_\mathrm{ext}$ & $C_\mathrm{abs}$ & Peak"
                r" & $C_\mathrm{ext}$ & $C_\mathrm{abs}$ & Peak \\",
                r" & (\%) & (\%) & (nm) & (\%) & (\%) & (nm) & (\%) & (\%) & (nm) \\",
                r"\midrule"]
        for k, rec in sl.items():
            mat, r = k.split("_")
            cells = []
            for model in ("quasistatic", "mlwa", "kuwata"):
                q = rec.get(model, {})
                cells += [f"{100 * q.get('ext_maxrel', np.nan):.1f}", f"{100 * q.get('abs_maxrel', np.nan):.1f}",
                          f"{q.get('peak_shift_nm', np.nan):+.0f}"]
            rows.append(f"{mat}, $a={r.replace('nm', '')}$~nm & " + " & ".join(cells) + r" \\")
        rows += [r"\bottomrule", r"\end{tabular}", r"\endgroup"]
        (T / "rev_spheroid.tex").write_text("\n".join(rows) + "\n")
    # transport convergence and Monte Carlo
    tr = v.get("transport", {})
    if tr:
        rows = [r"\begin{tabular}{lcccc}", r"\toprule",
                r"Quadrature points & max $|\Delta\Them|$ vs 32 & max $|\Delta R|$ vs 32 & MAE $\Them$ vs MC & max $|\Delta\Them|$ vs MC \\",
                r"\midrule"]
        for q, rec in tr.get("quadrature_convergence", {}).items():
            mc = tr.get("monte_carlo_glass_walls", {}).get(q, {})
            e = lambda x: "--" if x is None or not np.isfinite(x) else f"{x:.1e}"
            rows.append(f"{q} & {e(rec['max_dT_vs32'])} & {e(rec['max_dR_vs32'])} & "
                        f"{e(mc.get('MAE_T'))} & {e(mc.get('max_T'))}" + r" \\")
        rows += [r"\bottomrule", r"\end{tabular}"]
        (T / "rev_transport.tex").write_text("\n".join(rows) + "\n")

    # twin, coverage, gradients, dataset: flattened key-value tables
    def flat(d, pre=""):
        for k, x in d.items():
            if isinstance(x, dict):
                yield from flat(x, f"{pre}{k} / ")
            elif isinstance(x, (int, float)) and not isinstance(x, bool):
                yield f"{pre}{k}", x
    for sec in ("twin", "coverage", "gradients", "dataset"):
        d = v.get(sec)
        if not isinstance(d, dict):
            continue
        rows = [r"\begin{tabular}{p{9.5cm}r}", r"\toprule", r"Quantity & Value \\", r"\midrule"]
        rows += [f"{esc(k)} & {x:.3g}" + r" \\" for k, x in flat(d)]
        rows += [r"\bottomrule", r"\end{tabular}"]
        (T / f"rev_{sec}.tex").write_text("\n".join(rows) + "\n")
    return v


# ------------------------------------------------------------------ claim macros (unrounded)
def macros(path, res, rows, P, R, V, families):
    M = {}
    def put(name, val, fmt="{:.1f}"):
        M[name] = fmt.format(val) if isinstance(val, (int, float, np.floating)) and np.isfinite(val) else r"\TBD{?}"
    roman = {"F1": "FOne", "F2": "FTwo", "F3A": "FThreeA", "F3B": "FThreeB", "F4": "FFour"}
    # hybrid vs differentiable physics, exact percentages
    gains = {}
    for F in families:
        a = mean_over_seeds(rows, F, "T1", "hybrid", "resim_MAE_bestM", "main")
        b = mean_over_seeds(rows, F, "T1", "physics_torch", "resim_MAE_bestM", "main")
        if a and b:
            gains[F] = 100 * (b[0] - a[0]) / b[0]
            put(f"RevHybGainTOne{roman[F]}", gains[F])
            put(f"RevHybTOne{roman[F]}", a[0] * 1e3, "{:.2f}")
            put(f"RevPhysTOne{roman[F]}", b[0] * 1e3, "{:.2f}")
    if gains:
        put("RevHybGainTOneLo", min(gains.values()))
        put("RevHybGainTOneHi", max(gains.values()))
    # T1P fold improvement over the generating design, from unrounded values
    folds = {}
    for F in families:
        tp = res / "tasks" / f"{F}_T1P.npz"
        h = mean_over_seeds(rows, F, "T1P", "hybrid", "resim_MAE_bestM", "mismatch")
        if tp.exists() and h:
            g = float(np.mean(np.load(tp, allow_pickle=True)["generating_design_MAE"]))
            folds[F] = g / h[0]
            put(f"RevTOnePFold{roman[F]}", folds[F])
    if folds:
        put("RevTOnePFoldLo", min(folds.values()))
        put("RevTOnePFoldHi", max(folds.values()))
    # T1N reference (noise clipped to [0, 1])
    for F in families:
        tp = res / "tasks" / f"{F}_T1N.npz"
        if tp.exists():
            put(f"RevTOneNRef{roman[F]}", float(np.mean(np.load(tp, allow_pickle=True)["generating_design_MAE"])) * 1e3,
                "{:.2f}")
    # reachability
    for F, r in R.items():
        put(f"RevReached{roman[F]}", r["reached"], "{:d}")
        put(f"RevTwoXN{roman[F]}", r["n_targets"], "{:d}")
    # T1H: reference = error of the generating design under the alternative (model-mismatch) model
    for F in families:
        tp = res / "tasks" / f"{F}_T1H.npz"
        if tp.exists():
            put(f"RevTOneHRef{roman[F]}", float(np.mean(np.load(tp, allow_pickle=True)["generating_design_MAE"])) * 1e3,
                "{:.2f}")
    for F in families:
        for m in ("hybrid", "physics_torch", "knn", "flow_matching"):
            v = mean_over_seeds(rows, F, "T1H", m, "resim_MAE_bestM")
            if v:
                put(f"RevTOneH{roman[F]}{m.replace('_', '').capitalize()}", v[0] * 1e3, "{:.2f}")
    # win/tie/loss vs physics_torch on T1
    for F in families:
        r = P.get(f"{F}|T1|physics_torch")
        if r:
            put(f"RevWins{roman[F]}", r["ref_wins"], "{:d}")
            put(f"RevTies{roman[F]}", r["ties"], "{:d}")
            put(f"RevLosses{roman[F]}", r["ref_losses"], "{:d}")
    # verification
    sl = V.get("spheroid", {}).get("sphere_limit", {}) if V else {}
    if sl:
        put("RevKuwataMaxErr", 100 * max(x["kuwata"]["ext_maxrel"] for x in sl.values()))
        put("RevLegacyMaxErr", max(x["quasistatic"]["ext_maxrel"] for x in sl.values()))
        put("RevLegacyMaxAbsErr", max(x["quasistatic"]["abs_maxrel"] for x in sl.values()))
        put("RevKuwataMaxAbsErr", 100 * max(x["kuwata"]["abs_maxrel"] for x in sl.values()))
    qc = V.get("transport", {}).get("quadrature_convergence", {}) if V else {}
    if qc:
        put("RevQuadFourErr", qc.get("4", {}).get("max_dT_vs32", np.nan), "{:.4f}")
        put("RevQuadSixteenErr", qc.get("16", {}).get("max_dT_vs32", np.nan), "{:.1e}")
    lines = ["% generated by experiments.report_revision: do not edit"]
    lines += [rf"\providecommand{{\{k}}}{{}}\renewcommand{{\{k}}}{{{v}}}" for k, v in sorted(M.items())]
    path.write_text("\n".join(lines) + "\n")
    return M


# ------------------------------------------------------------------ tuning compute
def tuning_table(path, res):
    p = res / "tuning" / "best.json"
    if not p.exists():
        return
    best = json.loads(p.read_text())
    L = [r"\begin{tabular}{llrrr}", r"\toprule",
         r"Family & Method & Selected config. & Selection freq. & Tuning compute (h) \\", r"\midrule"]
    for k, b in sorted(best.items()):
        fr = b.get("selection_frequency")
        L.append(f"{b['family']} & {nm(b['method'])} & {b['config']} & "
                 f"{(fr[b['config']] if fr else float('nan')):.2f} & {b.get('tuning_seconds', float('nan')) / 3600:.2f}"
                 + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ page-breaking versions of long tables (SI)
def to_longtable(src: str) -> str | None:
    m = re.search(r"\\begin\{tabular\}\{(.*?)\}\s*\n", src)
    if not m or "\\toprule" not in src:
        return None
    spec = m.group(1)
    body = src[m.end():src.rindex("\\end{tabular}")]
    top = body.index("\\toprule") + len("\\toprule")
    mid = body.index("\\midrule", top)
    header = body[top:mid].strip()
    rest = body[mid + len("\\midrule"):]
    rest = rest[:rest.rindex("\\bottomrule")].strip() if "\\bottomrule" in rest else rest.strip()
    ncol = len(re.findall(r"[lcrpXmb](?:\{[^}]*\})?", re.sub(r"@\{[^}]*\}|>\{[^}]*\}|<\{[^}]*\}", "", spec)))
    return (f"\\begin{{longtable}}{{{spec}}}\n"
            f"\\revLTcap\\\\\n\\toprule\n{header}\n\\midrule\n\\endfirsthead\n"
            f"\\multicolumn{{{ncol}}}{{l}}{{\\small\\itshape Supplementary Table~\\thetable{{}} (continued)}}\\\\\n"
            f"\\toprule\n{header}\n\\midrule\n\\endhead\n"
            f"\\midrule\n\\multicolumn{{{ncol}}}{{r}}{{\\small\\itshape continued on the next page}}\\\\\n\\endfoot\n"
            f"\\bottomrule\n\\endlastfoot\n{rest}\n\\end{{longtable}}\n")


def write_long_tables(tables="tables"):
    t = Path(tables)
    (t / "long").mkdir(exist_ok=True)
    n = 0
    for f in sorted(t.glob("*.tex")):
        s = f.read_text()
        if not s.lstrip().startswith("\\begin{tabular}"):
            continue
        lt = to_longtable(s)
        if lt:
            (t / "long" / f.name).write_text(lt)
            n += 1
    print(f"{n} long tables written to {t / 'long'}")



def run(cfg, out):
    res, out = Path(cfg["out"]), Path(out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    all_rows = load_rows(res, cfg)
    if not all_rows:
        say(f"no leaderboard in {res}")
        return
    # Every table, statistic and figure below compares methods trained on the full training set. Runs of the
    # data_efficiency grid (smaller training sets) are reported only by experiments.report's data-efficiency
    # figure; mixing them in would average, e.g., a k-NN on 1,000 designs with one on 100,000.
    rows = comparison_rows(all_rows)
    say(f"{len(rows)} of {len(all_rows)} runs used for the comparison tables "
        f"({len(all_rows) - len(rows)} data-efficiency runs excluded)")
    fams = [F for F in FAMS if F in cfg["families"]]
    T = out / "tables"
    export(res, out, all_rows)
    P = paired(res, rows, fams, list(TASKS))
    (out / "data" / "paired_stats.json").write_text(json.dumps(P, indent=1))
    for t in ("T1", "T2X", "T2R", "T1H"):
        paired_table(T / f"rev_paired_{t}.tex", P, fams, t)
    R = reachability(res, rows, fams)
    (out / "data" / "reachability.json").write_text(json.dumps(R, indent=1))
    main_m = ["knn", "gbt_search", "mlp_surrogate", "tandem", "direct", "mdn", "cvae", "flow_matching",
              "physics_torch", "hybrid", "bo", "physics_fd", "de", "cmaes", "de_reach"]
    reach_table(T / "rev_reachability.tex", R, fams, main_m)
    metric_table(T / "rev_t2r.tex", rows, fams, "T2R", main_m, "success_rate", 100, 0, True)
    metric_table(T / "rev_t1h.tex", rows, fams, "T1H", main_m, "resim_MAE_bestM", 1e3, 2)
    t1h_reference_row(T / "rev_t1h.tex", res, fams)
    metric_table(T / "rev_t4_oracle.tex", rows, fams, "T4", main_m + ["nsga2"], "hv_ratio_vs_oracle_M_mean", 1, 3, True)
    metric_table(T / "rev_t1_tol0025.tex", rows, fams, "T1", main_m, "success_rate@MAE<=0.0025", 100, 0, True)
    band_table(T / "rev_band_errors.tex", rows, fams, ["knn", "flow_matching", "physics_torch", "hybrid", "de", "cmaes"])
    t3_table(T / "rev_t3_profiles.tex", rows, fams, main_m)
    ood_table(T / "rev_ood.tex", rows, ["knn", "flow_matching", "physics_torch", "hybrid", "de"])
    hyb = ["physics_torch", "pt_structures", "pt_structures_exact", "pt_steps_200", "hybrid", "hybrid_gen_only",
           "hybrid_random", "hybrid_knn", "hybrid_structures", "hybrid_steps_200", "hybrid_tuned_200"]
    gf = lambda g: [F for F in fams if F in cfg["grids"].get(g, {}).get("families", fams)]   # grid's families
    metric_table(T / "rev_hybrid_ablation_T1.tex", rows, gf("hybrid_ablation"), "T1", hyb, "resim_MAE_bestM", 1e3, 2,
                 grid="hybrid_ablation")
    metric_table(T / "rev_hybrid_ablation_T2X.tex", rows, gf("hybrid_ablation"), "T2X", hyb, "best_margin_median",
                 1e3, 1, True, grid="hybrid_ablation")
    for t in ("T1", "T2X"):
        key, hi = ("resim_MAE_bestM", False) if t == "T1" else ("best_margin_median", True)
        metric_table(T / f"rev_ablation_{t}.tex", rows, gf("ablation"), t,
                     ["physics_torch", "pt_no_steps", "pt_random_starts", "pt_exact_transport", "pt_steps_200"],
                     key, 1e3, 2, hi, grid="ablation")
    cost_table(T / "rev_cost.tex", res, rows, fams, main_m)
    tuning_table(T / "rev_tuning_compute.tex", res)
    V = verify_tables(T, res)
    try:
        fig_cost_curves(out / "figs" / "cost_curves.pdf", rows, fams)
    except Exception as e:  # noqa: BLE001
        say(f"cost-curve figure skipped: {e}")
    macros(T / "rev_numbers.tex", res, rows, P, R, V, fams)
    for f in ("manifest.json", "verify.json"):
        if (res / f).exists():
            (out / "data" / f).write_text((res / f).read_text())
    write_long_tables(out / "tables")
    say(f"revision tables, data and figures written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run(yaml.safe_load(Path(a.config).read_text()), a.out)


if __name__ == "__main__":
    main()
