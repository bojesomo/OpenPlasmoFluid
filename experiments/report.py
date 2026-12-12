"""LaTeX tables and PDF figures for the benchmark paper, from an experiment's results.

  python -m experiments.report --config experiments/configs/benchmark.yaml --out ../paper

Writes <out>/tables/*.tex (booktabs; \\input by the paper) and <out>/figs/*.pdf. Every
number in the tables comes from <results>/leaderboard.jsonl, stats.json or
validation.json, so re-running the experiments and this script refreshes the paper.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

METHODS = [  # (key, display name, group)
    ("knn", "$k$-NN lookup", "data"),
    ("gbt_search", "GBT surrogate search", "data"),
    ("mlp_surrogate", "MLP surrogate + gradients", "data"),
    ("tandem", "Tandem network", "data"),
    ("direct", "Direct regression", "data"),
    ("mdn", "Mixture density network", "data"),
    ("cvae", "Conditional VAE", "data"),
    ("flow_matching", "Flow matching", "data"),
    ("physics_torch", "Differentiable physics", "diff"),
    ("hybrid", "Hybrid (flow + gradients)", "diff"),
    ("bo", "Bayesian optimisation", "exact"),
    ("physics_fd", "Finite-difference L-BFGS-B", "exact"),
    ("de", "Differential evolution", "exact"),
    ("cmaes", "CMA-ES", "exact"),
    ("nsga2", "NSGA-II", "exact"),
]
NAME = {k: n for k, n, _ in METHODS}
FAMS = ["F1", "F2", "F3A", "F3B", "F4"]
# categorical palette (dataviz reference instance), fixed order
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def load(cfg):
    out = Path(cfg["out"])
    rows = [json.loads(x) for x in (out / "leaderboard.jsonl").read_text().splitlines() if x.strip()]
    from experiments.run import unique_rows
    rows = unique_rows(rows, cfg)
    stats = json.loads((out / "stats.json").read_text()) if (out / "stats.json").exists() else {}
    val = json.loads((out / "validation.json").read_text()) if (out / "validation.json").exists() else {}
    return out, rows, stats, val


def full_size(rows, cfg):
    n = cfg["data"]["train"]["n"] * len(cfg["data"]["train"]["seeds"])
    return [r for r in rows if "data_efficiency" not in r.get("grids", [r.get("grid")]) and r.get("train_size", n) == n]


def collect(rows, task, key):
    """(method, family) -> list of values over seeds."""
    d = defaultdict(list)
    for r in rows:
        if r["task"] == task and key in r and r[key] is not None:
            d[(r["method"], r["family"])].append(float(r[key]))   # NaN = ran, no feasible proposal
    return d


def fmt(vals, scale=1.0, digits=1, bold=False):
    if not vals:
        return "---"
    if not np.all(np.isfinite(vals)):
        return "n.f."
    m = np.mean(vals) * scale
    s = f"{m:.{digits}f}"
    if len(vals) > 1:
        s += f"{{\\scriptsize$\\pm${np.std(vals) * scale:.{digits}f}}}"
    return f"\\textbf{{{s}}}" if bold else s


def best_set(d, fams, higher):
    best = {}
    for F in fams:
        vals = {m: np.mean(v) for (m, f), v in d.items()
                if f == F and v and np.all(np.isfinite(v)) and m != "generating"}     # reference rows never bold
        if vals:
            b = max(vals.values()) if higher else min(vals.values())
            best[F] = {m for m, v in vals.items() if abs(v - b) <= 1e-12 + 1e-9 * abs(b)}
    return best


def table(path, caption, label, blocks, fams):
    """blocks: list of (title, d, scale, digits, higher)."""
    cols = "l" + "c" * len(fams)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{cols}}}", r"\toprule", "Method & " + " & ".join(fams) + r" \\"]
    shown = {k for k, _, _ in METHODS}
    for blk in blocks:
        title, d, scale, digits, higher = blk[:5]
        sig = blk[5] if len(blk) > 5 else {}
        lines += [r"\midrule", f"\\multicolumn{{{len(fams) + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\"]
        best = best_set({k: v for k, v in d.items() if k[0] in shown}, fams, higher)
        group = None
        for k, name, g in METHODS:
            if not any((k, F) in d for F in fams):
                continue
            if group is not None and g != group:
                lines.append(r"\addlinespace[2pt]")
            group = g
            cells = [fmt(d.get((k, F), []), scale, digits, k in best.get(F, set()))
                     + ("$^{\\dagger}$" if sig.get(F) == k else "") for F in fams]
            lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n")


def _num(n):
    return f"{n:,}".replace(",", "{,}")


def _list(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def setup_text(cfg, rows):
    """The experimental-setup paragraph and figure captions, written from the configuration."""
    d, t, g, m = cfg["data"], cfg["tasks"], cfg["grids"], cfg["methods"]
    n_train = d["train"]["n"] * len(d["train"]["seeds"])
    n_test = d["test"]["n"] * len(d["test"]["seeds"])
    hw = cfg.get("hardware", "the hardware described here")
    # configuration name as printed in captions (older result folders used "paper_revision")
    name = {"paper_revision": "benchmark"}.get(cfg["name"], cfg["name"]).replace("_", "\\_")
    main = g.get("main", {})
    seeds_main = main.get("seeds", [0])

    def budget(meth):
        a = m.get(meth, [])
        return a[a.index("--budget") + 1] if "--budget" in a else None
    exact = [k for k in ("bo", "physics_fd") if any(k in gg["methods"] for gg in g.values())]
    exact_fams = sorted({F for gg in g.values() if set(exact) & set(gg["methods"]) for F in gg["families"]},
                        key=FAMS.index)
    parts = [f"The results below come from the configuration \\texttt{{{name}}}, run on {hw}. "
             f"Per family it uses {_num(n_train)} training designs ({'one shard' if len(d['train']['seeds']) == 1 else str(len(d['train']['seeds'])) + ' shards'}) and {_num(n_test)} test designs (Table~\\ref{{tab:data}}); "
             f"T1 has {t['T1']['n']} targets, T2X up to {t['T2X']['n']} targets, T3 {'one' if len(t['T3']['profiles']) == 1 else len(t['T3']['profiles'])} crop profile"
             f"{'s' if len(t['T3']['profiles']) > 1 else ''} and T4 three loading budgets."]
    if main:
        base = [x for x in main["tasks"] if not t.get(x, {}).get("mismatch")]
        tasks_txt = "all four tasks" if len(base) == 4 else _list(base)
        parts.append(f" The main grid runs {len(main['methods'])} methods on {_list(main['families'])} for {tasks_txt} "
                     f"with {'one seed' if len(seeds_main) == 1 else str(len(seeds_main)) + ' seeds'}.")
    if exact:
        b = budget(exact[0])
        parts.append(f" The exact-simulator baselines have a budget of {b} simulations per instance"
                     + (f" and run on {_list(exact_fams)}." if set(exact_fams) != set(cfg['families']) else "."))
    if "seeds" in g:
        gs = g["seeds"]
        parts.append(f" Learned methods are repeated with seed{'s' if len(gs['seeds']) > 1 else ''} "
                     f"{_list([str(x) for x in gs['seeds']])} on {_list(gs['tasks'])} for {_list(gs['families'])}.")
    if "data_efficiency" in g:
        de = g["data_efficiency"]
        sizes = _list([_num(x) for x in de["train_sizes"]])
        parts.append(f" A data-efficiency study trains {len(de['methods'])} data-only methods on random subsets of "
                     f"{sizes} training designs ({_list(de['families'])}; {_list(de['tasks'])}).")
    mm_tasks = [k for k, v in t.items() if v.get("mismatch")]
    mm_grids = [gg for gg in g.values() if set(gg.get("tasks", [])) & set(mm_tasks)]
    if mm_grids:
        meths = {mm for gg in mm_grids for mm in gg["methods"]}
        fams_mm = sorted({F for gg in mm_grids for F in gg["families"]}, key=FAMS.index)
        n_mm = sorted({t[k]["n"] for k in mm_tasks if "n" in t[k]})
        exact_mm = sorted({F for gg in mm_grids if set(exact) & set(gg["methods"]) for F in gg["families"]},
                          key=FAMS.index)
        extra = (f", the exact-simulator baselines on {_list(exact_mm)}" if exact_mm and exact_mm != fams_mm else "")
        parts.append(f" The model-mismatch variants {_list(mm_tasks)} ({'/'.join(map(str, n_mm))} targets each) are run "
                     f"for {len(meths)} methods on {_list(fams_mm)}{extra}, with "
                     + ("one seed." if len({x for gg in mm_grids for x in gg["seeds"]}) == 1
                        else f"seeds {_list([str(x) for x in sorted({x for gg in mm_grids for x in gg['seeds']})])}."))
    abl = [gg for k, gg in g.items() if k.startswith("ablation")]
    if abl:
        var = sorted({x for gg in abl for x in gg["methods"] if x != "physics_torch"})
        fams_a = sorted({F for gg in abl for F in gg["families"]}, key=FAMS.index)
        tasks_a = [x for x in ("T1", "T2X", "T1N", "T1P", "T3", "T4") if any(x in gg["tasks"] for gg in abl)]
        part = [gg for gg in abl if set(gg["families"]) != set(fams_a)]
        short = {"pt_steps_200": "the 200-step variant", "pt_no_steps": "the variant without steps",
                 "pt_random_starts": "the random-start variant", "pt_exact_transport": "the exact-transport variant"}
        extra = "".join(f"; {_list([short.get(x, x) for x in gg['methods']])} only on {_list(gg['families'])}"
                        for gg in part)
        parts.append(f" An ablation runs {len(var)} variants of differentiable physics on {_list(fams_a)} "
                     f"({_list(tasks_a)}, seed 0{extra}; Table~\\ref{{tab:ablation}}).")
    parts.append(" Other settings are the defaults in the released code and configuration file.")
    # splits and the provenance recorded in the shards themselves
    n_tr_shards, n_te_shards = len(d["train"]["seeds"]), len(d["test"]["seeds"])
    def seeds_txt(xs):
        xs = sorted(xs)
        return f"{xs[0]}--{xs[-1]}" if len(xs) > 2 and xs == list(range(xs[0], xs[-1] + 1)) else ", ".join(map(str, xs))
    def shards(n_sh, n, seeds, what):
        head = f"one {what} shard" if n_sh == 1 else f"{n_sh} {what} shards"
        seed_word = "seed" if len(seeds) == 1 else "seeds"
        total = f"; {_num(n_sh * n)} designs in total" if n_sh > 1 else ""
        return f"{head} of {_num(n)} designs ({seed_word} {seeds_txt(seeds)}{total})"
    splits = (f"Per family, the split used here has {shards(n_tr_shards, d['train']['n'], d['train']['seeds'], 'training')} "
              f"and {shards(n_te_shards, d['test']['n'], d['test']['seeds'], 'test')}. "
              "Methods that need validation data for training hold out part of the training data "
              "(10\\% in the released baselines).")
    tun = cfg.get("tuning")
    if tun:
        splits += (f" A separate validation shard of {_num(tun['val']['n'])} designs (seed {tun['val']['seed']}) for "
                   f"{_list(tun['families'])} is used only to select hyperparameters in the tuning study.")
    engine, version = "reference", "unknown"
    try:
        from loaders import load_split
        meta = load_split(str(Path(cfg["out"]) / "data" / cfg["families"][0] / "train_*.npz"))["meta"]
        engine = str(meta.get("engine", "reference")).split(":")[0]
        version = str(meta.get("version", "unknown"))
    except Exception:
        pass
    secs = sum(r.get("method_seconds", 0) + r.get("eval_seconds", 0) for r in rows)
    macros = {
        "ExpSetup": "".join(parts),
        "ExpConfigName": name,
        "ExpRuns": _num(len(rows)),
        "ExpHours": f"{secs / 3600:.1f}",
        "ExpHardware": hw,
        "ExpBudget": str(budget(exact[0])) if exact else "---",
        "ExpTrainN": _num(n_train),
        "ExpSplits": splits,
        "ExpEngine": engine,
        "ExpDataVersion": version,
    }
    if "data_efficiency" in g:
        de = g["data_efficiency"]
        macros["ExpDataEffCaption"] = (
            f"Data efficiency on F1/T1: (a) re-simulation MAE and (b) success rate of the data-only methods trained on random "
            f"subsets of {_list([_num(x) for x in de['train_sizes']])} designs and on the full {_num(n_train)} "
            f"(mean over seeds {_list([str(x) for x in de['seeds']])}).")
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())


SIG_KEYS = {"T1": ("resim_MAE_bestM", False), "T1N": ("resim_MAE_bestM", False),
            "T1P": ("resim_MAE_bestM", False), "T2X": ("best_margin_median", True)}
SIG_NOTE = ("$^{\\dagger}$: better than the second-best method on the paired per-target scores "
            "(Wilcoxon signed-rank, Holm-adjusted $p<0.05$; Table~\\ref{tab:significance}).")


def significance(cfg, R, fams):
    """Winner vs runner-up per (task, family), as in the tables' bold entries."""
    from experiments.stats import run_tests
    shown = [k for k, _, _ in METHODS if k != "generating"]
    plan = []
    for task, (key, higher) in SIG_KEYS.items():
        if task not in cfg["tasks"]:
            continue
        d = collect(R, task, key)
        for F in fams:
            means = {m: np.mean(d[(m, F)]) for m in shown if d.get((m, F)) and np.all(np.isfinite(d[(m, F)]))}
            if len(means) < 2:
                continue
            ranked = sorted(means, key=means.get, reverse=higher)
            plan.append((F, task, ranked[0], ranked[1]))
    try:
        return run_tests(cfg["out"], R, plan, workers=int(cfg.get("workers", 4)))
    except Exception as exc:                                      # noqa: BLE001
        print(f"[report] significance tests skipped: {exc}")
        return []


def significance_table(path, res, fams):
    name = {k: n for k, n, _ in METHODS}
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Paired tests between the best and the second-best method per family and task. $\Delta$: median "
             r"per-target difference in favour of the best method (MAE $\times10^{3}$ for T1, T1N and T1P; margin "
             r"$\times10^{3}$ for T2X), with a 95\% bootstrap interval; share: fraction of targets on which the best "
             r"method is better; $p$: two-sided Wilcoxon signed-rank test, Holm-adjusted over all rows.}",
             r"\label{tab:significance}", r"\begin{tabular}{llllrcrr}", r"\toprule",
             r"Task & Family & Best & Second & $\Delta\times10^{3}$ & 95\% CI & Share & $p$ \\", r"\midrule"]
    task_prev = None
    for r in res:
        if task_prev is not None and r["task"] != task_prev:
            lines.append(r"\addlinespace[2pt]")
        task_prev = r["task"]
        p = r["p_holm"]
        ptxt = ("$<10^{-4}$" if p < 1e-4 else f"{p:.4f}" if p < 1e-3 else f"{p:.3f}" if p < 0.1
                else f"{p:.2f}")
        lines.append(f"{r['task']} & {r['family']} & {name.get(r['winner'], r['winner'])} & "
                     f"{name.get(r['runner_up'], r['runner_up'])} & {1e3 * r['median_diff']:.2f} & "
                     f"[{1e3 * r['ci_lo']:.2f}, {1e3 * r['ci_hi']:.2f}] & {r['share_better']:.2f} & {ptxt} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n")


ABLATION = [("physics_torch", "Default: 4 data + 1 random start, 50 steps", "abl"),
            ("pt_no_steps", "No gradient steps (starts only)", "abl"),
            ("pt_random_starts", "5 random starts, no data starts", "abl"),
            ("pt_exact_transport", "Exact transport instead of TransportNet", "abl"),
            ("pt_steps_200", "200 steps", "abl"),
            ("hybrid", "Hybrid: 4 data starts + flow-matching samples", "abl"),
            ("hybrid_gen_only", "Hybrid: flow-matching samples only", "abl")]


def ablation_table(path, cfg, R):
    abl = [gg for k, gg in cfg["grids"].items() if k.startswith("ablation")]
    if not abl:
        return False
    g = {"families": sorted({F for gg in abl for F in gg["families"]}, key=FAMS.index),
         "tasks": [x for x in ("T1", "T2X", "T1N", "T1P", "T3", "T4") if any(x in gg["tasks"] for gg in abl)]}
    seeds = sorted({sd for gg in abl for sd in gg.get("seeds", [0])})
    rows = [r for r in R if r["seed"] in seeds and r["method"] in {k for k, _, _ in ABLATION}
            and r["family"] in g["families"]]
    seed_txt = "seed 0" if seeds == [0] else f"mean over {len(seeds)} seeds"
    if not any(r["method"] != "physics_torch" for r in rows):
        return False
    fams = [F for F in FAMS if F in g["families"]]
    blocks = []
    if "T1" in g["tasks"]:
        blocks.append(("T1 re-simulation MAE $\\times 10^{3}$ $\\downarrow$", collect(rows, "T1", "resim_MAE_bestM"),
                       1e3, 1, False))
    if "T2X" in g["tasks"]:
        blocks += [("T2X success rate $\\uparrow$", collect(rows, "T2X", "success_rate"), 1, 2, True),
                   ("T2X median best margin $\\times 10^{3}$ $\\uparrow$", collect(rows, "T2X", "best_margin_median"),
                    1e3, 1, True)]
    if "T1" in g["tasks"]:
        blocks.append(("T1 wall time of the method (s) $\\downarrow$", collect(rows, "T1", "method_seconds"), 1, 0, False))
    global METHODS
    saved = METHODS
    METHODS = ABLATION
    try:
        table(path, f"Ablation of differentiable physics ({seed_txt}). Each row changes one setting of the default "
              "configuration (Table~\\ref{tab:models}); the default row repeats the main results; the last two rows are the hybrid baseline "
              "and its variant without training-design starts, when they were run. "
              "Best per family in bold.", "tab:ablation", blocks, fams)
    finally:
        METHODS = saved
    return True


def _flag_txt(k, v):
    names = {"--learning-rate": "lr", "--max-iter": "iterations", "--max-leaf-nodes": "leaves",
             "--sur-width": "$f_\\theta$ width", "--sur-depth": "$f_\\theta$ depth", "--sur-lr": "$f_\\theta$ lr",
             "--sur-wd": "$f_\\theta$ weight decay", "--search-lr": "search lr", "--steps": "steps",
             "--inv-width": "inverse width", "--inv-depth": "inverse depth", "--inv-lr": "inverse lr",
             "--tandem-epochs": "tandem epochs", "--gen-width": "width", "--gen-depth": "depth", "--gen-lr": "lr",
             "--components": "$K$", "--gen-epochs": "epochs", "--zdim": "latent", "--beta": "$\\beta$",
             "--euler-steps": "Euler steps", "--lr": "lr", "--starts": "data starts"}
    val = f"{v:g}" if isinstance(v, float) else str(v)
    return f"{names.get(k, k)} {val}"


def tuning_tables(T, cfg, R):
    """Default vs tuned on the test tasks, and the search spaces with the selected settings."""
    tc = cfg.get("tuning")
    root = Path(cfg["out"]) / "tuning"
    if not tc or not (root / "best.json").exists():
        return None
    from experiments.tuning import DEFAULTS, SPACES
    best = json.loads((root / "best.json").read_text())
    if not best:
        return None
    seeds = set(tc.get("test_seeds", [0]))
    name = {k: n for k, n, _ in METHODS}
    fams = [F for F in FAMS if F in tc["families"]]
    meths = [m for m in tc["methods"] if m in SPACES]

    def val(F, task, m, key):
        x = [r[key] for r in R if r["family"] == F and r["task"] == task and r["method"] == m and r["seed"] in seeds
             and r.get(key) is not None and np.isfinite(r[key])]
        return float(np.mean(x)) if x else None

    def pair(F, task, m, key, scale, dig, higher):
        b = best.get(f"{F}:{m}")
        d = val(F, task, m, key)
        if b is None or d is None:
            return "---", "---", None
        t_ = d if b["config"] == 0 else val(F, task, f"{m}@tuned", key)
        if t_ is None:
            return f"{scale * d:.{dig}f}", "---", None
        better = (t_ > d) if higher else (t_ < d)
        tt = f"{scale * t_:.{dig}f}" if b["config"] else "="
        return f"{scale * d:.{dig}f}", (f"\\textbf{{{tt}}}" if better and b["config"] else tt), (d, t_)

    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Hyperparameter tuning. Each method evaluated " + str(tc.get("configs", 6)) +
             r" configurations (the default included) on validation targets from a separate shard and kept the one "
             r"with the best mean rank over validation T1 and T2X; the columns give the default and the selected "
             r"configuration on the test tasks (seed" + ("s " if len(seeds) > 1 else " ") +
             ", ".join(map(str, sorted(seeds))) + r"). ``='': the default was selected; bold: the tuned configuration "
             r"is better on the test task. Selected settings: Table~\ref{tab:tuning_spaces}.}",
             r"\label{tab:tuning}", r"\begin{tabular}{llcccccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{T1 MAE $\times10^{3}\downarrow$} & \multicolumn{2}{c}{T2X success $\uparrow$} & "
             r"\multicolumn{2}{c}{T2X margin $\times10^{3}\uparrow$} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"Family & Method & default & tuned & default & tuned & default & tuned \\", r"\midrule"]
    stats = dict(n=0, changed=0, t1_gain=[], best_default={}, best_tuned={})
    for fi, F in enumerate(fams):
        if fi:
            lines.append(r"\midrule")
        for j, m in enumerate(meths):
            cells = []
            for task, key, sc, dg, hi in (("T1", "resim_MAE_bestM", 1e3, 1, False), ("T2X", "success_rate", 1, 2, True),
                                          ("T2X", "best_margin_median", 1e3, 1, True)):
                a, b, dv = pair(F, task, m, key, sc, dg, hi)
                cells += [a, b]
                if dv and task == "T1":
                    if best.get(f"{F}:{m}", {}).get("config", 0):
                        stats["t1_gain"].append((dv[0] - dv[1]) / dv[0])
                    stats["best_default"].setdefault(F, []).append((dv[0], m))
                    stats["best_tuned"].setdefault(F, []).append((dv[1], m))
            bb = best.get(f"{F}:{m}")
            if bb:
                stats["n"] += 1
                stats["changed"] += int(bb["config"] != 0)
            lines.append(f"{F if j == 0 else ''} & {name.get(m, m)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (T / "tuning.tex").write_text("\n".join(lines) + "\n")

    # search spaces and selections
    sp = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
          r"\caption{Tuning search spaces (defaults underlined) and the configuration selected per family; "
          r"``default'' means no sampled configuration ranked better on validation.}",
          r"\label{tab:tuning_spaces}",
          r"\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{0.34\linewidth}@{}}",
          r"\toprule", r"Method & Search space & Selected \\", r"\midrule"]
    for m in meths:
        space = "; ".join(_flag_txt(k, "") .rstrip() + " " + ", ".join(
            (f"\\underline{{{x:g}}}" if x == DEFAULTS[m][k] else f"{x:g}") for x in v) for k, v in SPACES[m].items())
        sel = []
        for F in fams:
            b = best.get(f"{F}:{m}")
            if not b:
                continue
            ch = [_flag_txt(k, v) for k, v in b["args"].items() if v != DEFAULTS[m][k]]
            sel.append(f"{F}: " + (", ".join(ch) if b["config"] else "default"))
        sp.append(f"{name.get(m, m)} & {space} & {'; '.join(sel)} \\\\")
    sp += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    (T / "tuning_spaces.tex").write_text("\n".join(sp) + "\n")
    return stats


def hybrid_macros(path, R):
    """Hybrid vs differentiable physics, from whatever rows exist (written only if hybrid ran)."""
    if not any(r["method"] == "hybrid" for r in R):
        return False

    def seeds(task, m, F):
        return {r["seed"] for r in R if r["task"] == task and r["method"] == m and r["family"] == F}

    def mean(task, m, F, key):
        common = seeds(task, "hybrid", F) & seeds(task, "physics_torch", F)
        x = [r[key] for r in R if r["task"] == task and r["method"] == m and r["family"] == F
             and r["seed"] in common and r.get(key) is not None and np.isfinite(r[key])]
        return float(np.mean(x)) if x else None

    mac = {}
    for task, key, low in (("T1", "resim_MAE_bestM", True), ("T1N", "resim_MAE_bestM", True),
                           ("T1P", "resim_MAE_bestM", True), ("T2X", "best_margin_median", False)):
        tag = {"T1": "TOne", "T1N": "TOneN", "T1P": "TOneP", "T2X": "TTwoX"}[task]
        gains, better, n = [], 0, 0
        for F in FAMS:
            h, p = mean(task, "hybrid", F, key), mean(task, "physics_torch", F, key)
            if h is None or p is None:
                continue
            n += 1
            better += int(h < p if low else h > p)
            if low:
                gains.append(100 * (p - h) / p)
            else:
                gains.append(1e3 * (h - p))            # margin gain in units of 1e-3
            fl = F.replace("3A", "ThreeA").replace("3B", "ThreeB").replace("1", "One").replace("2", "Two") \
                .replace("4", "Four")
            sc = 1e3
            mac[f"Hyb{tag}{fl}"] = f"{sc * h:.1f}"
            mac[f"Phys{tag}{fl}"] = f"{sc * p:.1f}"
        if n:
            mac[f"Hyb{tag}Better"], mac[f"Hyb{tag}N"] = better, n
            mac[f"Hyb{tag}GainLo"], mac[f"Hyb{tag}GainHi"] = f"{min(gains):.0f}", f"{max(gains):.0f}"
    for F in FAMS:
        h = mean("T1", "hybrid", F, "success_rate@MAE<=0.005")
        p = mean("T1", "physics_torch", F, "success_rate@MAE<=0.005")
        if h is not None and p is not None:
            fl = F.replace("3A", "ThreeA").replace("3B", "ThreeB").replace("1", "One").replace("2", "Two") \
                .replace("4", "Four")
            mac[f"HybSuccTOne{fl}"], mac[f"PhysSuccTOne{fl}"] = f"{100 * h:.0f}", f"{100 * p:.0f}"
    th = [r["method_seconds"] for r in R if r["method"] == "hybrid" and r["family"] == "F1" and r["task"] == "T1"
          and r["seed"] == 0 and r.get("method_seconds")]
    tp = [r["method_seconds"] for r in R if r["method"] == "physics_torch" and r["family"] == "F1"
          and r["task"] == "T1" and r["seed"] == 0 and r.get("method_seconds")]
    if th and tp:
        mac["HybCostRatio"] = f"{th[0] / tp[0]:.1f}"
    Path(path).write_text("".join("\\newcommand{\\" + k + "}{" + str(v) + "}\n" for k, v in mac.items()))
    return True


def tables(out_dir, cfg, rows, stats, val):
    T = Path(out_dir) / "tables"
    T.mkdir(parents=True, exist_ok=True)
    (T / "setup.tex").write_text(setup_text(cfg, rows))
    fams = [F for F in FAMS if F in cfg["families"]]
    R = full_size(rows, cfg)
    sig_res = significance(cfg, R, fams)
    sig = defaultdict(dict)                    # task -> {family: winning method} where significant
    for r in sig_res:
        if r["significant"]:
            sig[r["task"]][r["family"]] = r["winner"]
    note = (" " + SIG_NOTE) if sig_res else ""
    if sig_res:
        significance_table(T / "significance.tex", sig_res, fams)
    t1 = cfg["tasks"]["T1"]
    table(T / "t1.tex",
          f"T1 spectrum inversion ({t1['n']} targets per family, best of $M={t1['M']}$ proposals, scored by "
          "re-simulation). Top: mean absolute error of the re-simulated spectrum ($\\times10^{3}$, lower is better). "
          "Bottom: share of targets matched within MAE $\\le 0.005$ (higher is better). Mean $\\pm$ s.d. over seeds "
          "where several seeds were run; best per family in bold; a dash marks a method that was not run." + note, "tab:t1",
          [("Re-simulation MAE $\\times 10^{3}$ $\\downarrow$", collect(R, "T1", "resim_MAE_bestM"), 1e3, 1, False,
            sig["T1"]),
           ("Success rate (MAE $\\le 0.005$) $\\uparrow$", collect(R, "T1", "success_rate@MAE<=0.005"), 1, 2, True)], fams)
    t2 = cfg["tasks"]["T2X"]
    table(T / "t2x.tex",
          f"T2X extrapolative objective targets (up to {t2['n']} targets per family beyond the training Pareto front, "
          f"$M={t2['M']}$). Top: share of targets met on both objectives after re-simulation. Bottom: median best "
          "signed margin ($\\times10^{3}$; 0 means the target is just met, higher is better)." + note, "tab:t2x",
          [("Success rate $\\uparrow$", collect(R, "T2X", "success_rate"), 1, 2, True),
           ("Median best margin $\\times 10^{3}$ $\\uparrow$", collect(R, "T2X", "best_margin_median"), 1e3, 1, True,
            sig["T2X"])],
          fams)
    table(T / "t3t4.tex",
          "T3 crop-profile design (score of the best feasible proposal relative to the best design in the data) and "
          "T4 Pareto design under three loading budgets (hypervolume of the $M=8$ proposals relative to the data's "
          "front). Values above 1 improve on every design in the dataset; n.f.: no proposal met the profile's "
          "constraints.", "tab:t3t4",
          [("T3 score / best in data $\\uparrow$", collect(R, "T3", "score_ratio_vs_data_mean"), 1, 3, True),
           ("T4 hypervolume / data $\\uparrow$", collect(R, "T4", "hv_ratio_vs_data_mean"), 1, 3, True)], fams)

    ablation_table(T / "ablation.tex", cfg, R)
    hybrid_macros(T / "hybrid_numbers.tex", R)
    tstats = tuning_tables(T, cfg, R)
    if tstats:
        g = np.array(tstats["t1_gain"]) if tstats["t1_gain"] else np.array([0.0])
        flip = []
        for F in tstats["best_default"]:
            bd = min(tstats["best_default"][F])[1]
            bt = min(tstats["best_tuned"][F])[1]
            flip.append(bd != bt)
        gap = []
        for F in tstats["best_tuned"]:
            tuned = {m: v for v, m in tstats["best_tuned"][F]}
            data = [v for m, v in tuned.items() if m not in ("physics_torch", "hybrid")]   # data-only methods
            if "physics_torch" in tuned and data:
                gap.append(min(data) / tuned["physics_torch"])
        macros_t = {"TuneN": tstats["n"], "TuneChanged": tstats["changed"],
                    "TuneTOneGainLo": f"{100 * np.min(g):.0f}", "TuneTOneGainHi": f"{100 * np.max(g):.0f}",
                    "TuneBestChanged": sum(flip), "TuneFams": len(flip), "TuneBestSame": len(flip) - sum(flip),
                    "TuneConfigs": int(cfg["tuning"].get("configs", 6)),
                    "TuneGap": f"{min(gap):.1f}" if gap else "---"}
        (T / "tuning_numbers.tex").write_text("".join("\\newcommand{\\" + k + "}{" + str(v) + "}\n"
                                                      for k, v in macros_t.items()))

    mm = [T for T in ("T1N", "T1P") if T in cfg["tasks"]]
    if mm and any(r["task"] in mm for r in R):
        blocks = []
        names = {"T1N": "T1N noisy targets", "T1P": "T1P polydisperse targets"}
        for task in mm:
            d = collect(R, task, "resim_MAE_bestM")
            tp = Path(cfg["out"])
            for F in fams:                      # the design that generated each target, as a reference row
                f = tp / "tasks" / f"{F}_{task}.npz"
                if f.exists():
                    d[("generating", F)] = [float(np.mean(np.load(f, allow_pickle=True)["generating_design_MAE"]))]
            blocks.append((f"{names[task]}: re-simulation MAE $\\times 10^{{3}}$ $\\downarrow$", d, 1e3, 1, False,
                           sig[task]))
        mm_seeds = sorted({r["seed"] for r in R if r["task"] in mm})
        mm_M = cfg["tasks"][mm[0]].get("M", 5)
        mm_note = (f"Best of $M={mm_M}$, seed {mm_seeds[0]}." if len(mm_seeds) == 1 else
                   f"Best of $M={mm_M}$; mean $\\pm$ s.d. over seeds {_list([str(x) for x in mm_seeds])}.")
        global METHODS
        saved = METHODS
        METHODS = [("generating", "Generating design", "ref")] + METHODS
        table(T / "t1_mismatch.tex",
              "T1 under model mismatch. T1N adds Gaussian noise (s.d. 0.005) to each target; T1P re-simulates each "
              "target with its size distributions widened by 0.25 in $\\sigma_g$, beyond what any family allows. "
              "\\emph{Generating design}: error of the design that produced the target, re-simulated with the "
              "family's own model, which is what recovering it exactly would score. " + mm_note + note,
              "tab:t1mm", blocks, fams)
        METHODS = saved

    # cost table (F1, T1, seed 0)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             f"\\caption{{Cost of each baseline on F1/T1 (seed 0, {cfg.get('hardware', 'the hardware described in the text')}): "
             r"wall time to train and produce all proposals, and exact reference-model calls per target during search. "
             r"Scoring re-simulation is excluded.}", r"\label{tab:cost}", r"\begin{tabular}{lrr}", r"\toprule",
             r"Method & Wall time (s) & Exact calls / target \\", r"\midrule"]
    n_t1 = cfg["tasks"]["T1"]["n"]
    for k, name, _ in METHODS:
        rr = [r for r in R if r["method"] == k and r["family"] == "F1" and r["task"] == "T1" and r["seed"] == 0]
        if rr:
            lines.append(f"{name} & {rr[0]['method_seconds']:.0f} & {rr[0].get('forward_calls', 0) / n_t1:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (T / "cost.tex").write_text("\n".join(lines) + "\n")

    # dataset table
    if stats:
        names = {"F1": "Spheres", "F2": "Core--shell", "F3A": "Rods", "F3B": "Plates", "F4": "Blends ($\\le$3)"}
        lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4.5pt}",
                 r"\caption{Design families and the dataset used here. Dims: raw design columns / encoded model "
                 r"inputs (categorical blocks + continuous). $T_\mathrm{ePAR}$ and particle-absorbed power $P_p$ "
                 r"(W\,m$^{-2}$): median [5th--95th percentile] over the training split. Front: designs on the "
                 r"training Pareto front of ($T_\mathrm{ePAR}$, $P_p$).}", r"\label{tab:data}",
                 r"\begin{tabular}{llcccccc}", r"\toprule",
                 r"Family & Particles & Dims & Cat./cont. & Train / test & $T_\mathrm{ePAR}$ & $P_p$ & Front \\",
                 r"\midrule"]
        for F in fams:
            s = stats[F]
            e, w = s["T_ePAR_pct"], s["absW_pct"]
            lines.append(f"{F} & {names[F]} & {s['raw_dim']} / {s['encoded_dim']} & {s['n_categorical']} / "
                         f"{s['n_continuous']} & {s['n_train']:,} / {s['n_test']:,} & {e[1]:.2f} [{e[0]:.2f}, {e[2]:.2f}]"
                         f" & {w[1]:.0f} [{w[0]:.0f}, {w[2]:.0f}] & {s['train_front_size']} \\\\".replace(",", "{,}"))
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (T / "data.tex").write_text("\n".join(lines) + "\n")

    if val:
        v = val
        lines = [r"\begin{table}[t]", r"\centering", r"\small",
                 r"\caption{Forward-model checks. Reference: cost of one reference simulation. Differentiable "
                 r"model: maximum spectrum deviation of the PyTorch stages 1, 2 and 4 from the reference (exact "
                 r"transport), and accuracy and cost (forward + backward) with the learned transport network. "
                 r"Twelve random designs per family.}", r"\label{tab:validation}",
                 r"\begin{tabular}{lccccc}", r"\toprule",
                 r" & Reference & Stages 1,2,4 & \multicolumn{2}{c}{With TransportNet} & Fwd + bwd \\",
                 r"Family & (ms) & max $|\Delta T|$ & MAE $T$ & MAE $T_\mathrm{ePAR}$ & (ms) \\",
                 r"\midrule"]
        for F in fams:
            t, d = v["timing"][F], v.get("diff_model", {}).get(F, {})
            lines.append(f"{F} & {t['reference_ms']:.0f} & {d.get('stages124_max_abs_T', float('nan')):.0e} & "
                         f"{d.get('net_MAE_T', float('nan')):.1e} & {d.get('net_MAE_TePAR', float('nan')):.1e} & "
                         f"{t.get('diff_fwd_bwd_ms', float('nan')):.0f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (T / "validation.tex").write_text("\n".join(lines) + "\n")
        # numbers used in the text
        mv = v["mc_vs_ad"]
        q = v["quadrature_F2_sigma1.4_maxabs_dTePAR"]
        g = v["gans_vs_mie_maxrel_abs"]
        macros = {
            "MCvsADMAET": f"{mv['MAE_T']:.4f}", "MCvsADMaxT": f"{mv['max_T']:.3f}", "MCvsADMAER": f"{mv['MAE_R']:.4f}",
            "QuadSeven": f"{q['7']:.1e}", "QuadFive": f"{q['5']:.1e}", "QuadThree": f"{q['3']:.1e}",
            "GansTwo": f"{100 * g['2nm']:.1f}", "GansTen": f"{100 * g['10nm']:.1f}",
        }
        tn = v.get("transport_net")
        if tn is None:                       # validation.json from before v0.6.2: compute it now (seconds)
            try:
                from experiments.validation import transport_net_check
                tn = transport_net_check()
            except Exception as exc:          # noqa: BLE001
                print(f"[report] TransportNet check skipped: {exc}")
        if tn:
            def e(x):
                m, p = f"{x:.1e}".split("e")
                return f"{m}\\times10^{{{int(p)}}}"
            macros.update({
                "TNetParams": f"{tn['n_params']:,}".replace(",", "{,}"),
                "TNetNTest": f"{tn['n_test']:,}".replace(",", "{,}"),
                "TNetMAET": e(tn["MAE_T"]), "TNetPNineNineT": e(tn["p99_T"]), "TNetMaxT": f"{tn['max_T']:.3f}",
                "TNetMAER": e(tn["MAE_R"]), "TNetPNineNineR": e(tn["p99_R"]), "TNetMaxR": f"{tn['max_R']:.2f}",
                "TNetMAETRest": e(tn["MAE_T_rest"]), "TNetMAERRest": e(tn["MAE_R_rest"]),
                "TNetMAERThick": e(tn["MAE_R_thick_conservative"]),
                "TNetShareThick": f"{100 * tn['share_thick_conservative']:.0f}",
            })
        (T / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in macros.items()))


# ------------------------------------------------------------------ figures
LBL_E = "$\\mathbf{T}_\\mathbf{ePAR}$"                     # bold symbols for axis labels
LBL_T = "$\\mathbf{T}_\\mathbf{hem}$"
LBL_P = "$\\mathbf{P}_\\mathbf{p}$ (W m$^\\mathbf{-2}$)"
W_FULL, W_HERO = 6.38, 2.68          # inches: A4 text width (2.4 cm margins) and the Fig. 1 spectrum panel


def _style():
    """House style for every figure: sans-serif, bold labels and titles, black text and spines."""
    import matplotlib as mpl
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist if f.fname.lower().endswith(".ttf")}   # TrueType only
    fam = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "TeX Gyre Heros", "DejaVu Sans") if f in have),
               "DejaVu Sans")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [fam], "font.size": 8,
        "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic",
        "mathtext.bf": f"{fam}:bold", "mathtext.sf": fam, "mathtext.cal": fam, "mathtext.tt": fam,
        "axes.labelsize": 8.5, "axes.labelweight": "bold", "axes.titlesize": 8.5, "axes.titleweight": "bold",
        "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 0.8, "axes.labelpad": 3,
        "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False, "axes.titlepad": 5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.color": INK, "ytick.color": INK,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "legend.fontsize": 7, "legend.frameon": True, "legend.facecolor": "white",
        "legend.edgecolor": "none", "legend.framealpha": 0.85, "legend.fancybox": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.3, "lines.markersize": 4, "text.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "figure.dpi": 150})


def _panel(ax, letter, title=""):
    """Panel label "(a)", "(b)", ... at the top left, outside the axes. Panels carry no titles;
    the figure caption describes each panel. `title` is accepted for compatibility and ignored."""
    ax.text(0.0, 1.03, f"({letter.strip('()')})", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, fontweight="bold")


def figures(out_dir, cfg, rows, res):
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from loaders import load_split
    from tasks.pareto import front_mask
    _style()
    Fd = Path(out_dir) / "figs"
    Fd.mkdir(parents=True, exist_ok=True)
    fams = [F for F in FAMS if F in cfg["families"]]
    names = {"F1": "F1 spheres", "F2": "F2 core–shell", "F3A": "F3A rods", "F3B": "F3B plates", "F4": "F4 blends"}

    # 1. example spectra
    fig, axs = plt.subplots(1, len(fams), figsize=(W_FULL, 1.75), sharey=True)
    rng = np.random.default_rng(0)
    for ax, F in zip(axs, fams):
        te = load_split(str(res / "data" / F / "test_*.npz"))
        wl = te["wl_nm"]
        ax.axvspan(400, 750, color=PAL[2], alpha=0.16, lw=0)
        ax.axvspan(750, 1350, color=PAL[1], alpha=0.12, lw=0)
        for i in rng.choice(len(te["T_hem"]), 20, replace=False):
            ax.plot(wl, te["T_hem"][i], color=PAL[0], lw=0.6, alpha=0.55)
        _panel(ax, "abcde"[fams.index(F)])
        ax.set_xlabel("Wavelength (nm)")
        ax.set_xlim(300, 2500)
        ax.set_xticks([500, 1500, 2500])
    axs[0].set_ylabel(LBL_T)
    axs[0].set_ylim(0, 1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(Fd / "spectra.pdf")
    plt.close(fig)

    # 2. objective space with training front
    fig, axs = plt.subplots(1, len(fams), figsize=(W_FULL, 1.85), sharey=True)
    for ax, F in zip(axs, fams):
        tr = load_split(str(res / "data" / F / "train_*.npz"))
        k = tr["meta"]["metric_keys"]
        e, w = tr["metrics"][:, k.index("T_ePAR")], tr["metrics"][:, k.index("absorbed_particles_W")]
        ax.scatter(e, w, s=1.5, color=PAL[0], alpha=0.25, lw=0, rasterized=True)
        m = front_mask(e, w)
        o = np.argsort(e[m])
        ax.plot(e[m][o], w[m][o], color=PAL[1], lw=1.2, label="training front")
        _panel(ax, "fghij"[fams.index(F)])
        ax.set_xlabel(LBL_E)
        ax.set_xlim(0, 1)
    axs[0].set_ylabel(LBL_P)
    axs[-1].legend(loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(Fd / "objectives.pdf", dpi=300)
    plt.close(fig)

    # 3. data efficiency (every family of the grid, T1; mean +/- s.d. over seeds)
    fig_data_efficiency(rows, cfg, Fd / "data_efficiency.pdf")

    # 4. T1 examples: target vs best re-simulated proposal
    from evaluate.resimulate import resimulate
    task = np.load(res / "tasks" / "F1_T1.npz", allow_pickle=True)
    meta = json.loads(str(task["meta"]))
    show = [k for k in ("knn", "flow_matching", "physics_torch") if (res / "runs" / f"F1_T1_{k}_s0.npz").exists()]
    if show:
        idx = [0, 1, 2]
        fig, axs = plt.subplots(1, 3, figsize=(W_FULL, 2.05), sharey=True)
        wl = np.arange(300.0, 2501.0, 10.0)
        sims = {}
        for k in show:
            P = np.load(res / "runs" / f"F1_T1_{k}_s0.npz")["design_raw"][idx]
            sims[k] = resimulate("F1", P, meta["tier"], meta["solar"], workers=2, n_nodes=int(meta.get("n_nodes", 9)))
        short = {"knn": "k-NN", "flow_matching": "Flow matching", "physics_torch": "Differentiable physics"}
        for j, (ax, i) in enumerate(zip(axs, idx)):
            tgt = task["target_T_hem"][i]
            ax.plot(wl, tgt, color=INK, lw=2.4, alpha=0.3, label="target" if j == 0 else None)
            lines = []
            for c, k in enumerate(show):
                errs = [np.mean(np.abs(s[0] - tgt)) if s else np.inf for s in sims[k][j]]
                b = int(np.argmin(errs))
                ax.plot(wl, sims[k][j][b][0], color=PAL[c], lw=1.1, label=short[k] if j == 0 else None)
                lines.append(f"{ {'knn': 'k-NN', 'flow_matching': 'flow', 'physics_torch': 'diff. phys.'}[k]} {errs[b] * 1e3:.1f}")
            ax.text(2480, 0.62, "MAE ×10³\n" + "\n".join(lines), ha="right", va="top", fontsize=6.5, color=INK,
                    linespacing=1.25)
            ax.set_xlabel("Wavelength (nm)")
            _panel(ax, "abc"[j])
        axs[0].set_ylabel(LBL_T)
        fig.legend(loc="lower center", ncol=len(show) + 1, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1))
        fig.savefig(Fd / "t1_examples.pdf")
        plt.close(fig)


# ---------------------------------------------------------- overview figures
def _resim(res, F, T, method, idx=None):
    """Re-simulated outputs of a run's proposals: list over instances of lists over proposals."""
    from evaluate.resimulate import resimulate
    f = res / "runs" / f"{F}_{T}_{method}_s0.npz"
    if not f.exists():
        return None
    task = np.load(res / "tasks" / f"{F}_{T}.npz", allow_pickle=True)
    meta = json.loads(str(task["meta"]))
    P = np.load(f)["design_raw"]
    if idx is not None:
        P = P[idx]
    return resimulate(F, P, meta["tier"], meta["solar"], workers=2, n_nodes=int(meta.get("n_nodes", 9)))


def fig_tasks(Fd, cfg, res, F="F1", show_method="physics_torch"):
    """One figure, four panels: what each task asks and what a method returned."""
    import matplotlib.pyplot as plt
    from loaders import load_split
    from openplasmofluid import crops
    from tasks.pareto import front_mask, total_fv_array
    from openplasmofluid import design_space
    tr = load_split(str(res / "data" / F / "train_*.npz"))
    k = tr["meta"]["metric_keys"]
    e, w = tr["metrics"][:, k.index("T_ePAR")], tr["metrics"][:, k.index("absorbed_particles_W")]
    fig, axs = plt.subplots(1, 4, figsize=(W_FULL, 2.3))
    wl = np.arange(300.0, 2501.0, 10.0)
    name = NAME[show_method].replace("$k$-NN lookup", "k-NN")

    # (a) T1
    ax = axs[0]
    t1 = np.load(res / "tasks" / f"{F}_T1.npz", allow_pickle=True)
    i = 0
    lb = res / "runs"
    if (lb / f"{F}_T1_knn_s0.npz").exists() and (lb / f"{F}_T1_{show_method}_s0.npz").exists():
        n_try = min(12, len(t1["target_T_hem"]))
        sk, sm = _resim(res, F, "T1", "knn", list(range(n_try))), _resim(res, F, "T1", show_method, list(range(n_try)))
        def best(props, tg):
            return min(np.mean(np.abs(x[0] - tg)) for x in props if x)
        gaps = [best(sk[q], t1["target_T_hem"][q]) - best(sm[q], t1["target_T_hem"][q]) for q in range(n_try)]
        i = int(np.argmax(gaps))
    tgt = t1["target_T_hem"][i]
    ax.axvspan(400, 750, color=PAL[2], alpha=0.14, lw=0)
    ax.plot(wl, tgt, color=INK, lw=2.4, alpha=0.3, label="target")
    res_ax = ax.inset_axes([0.12, 0.06, 0.55, 0.26])      # v0.7: residuals of the best proposals
    res_ax.axhline(0, color=INK2, lw=0.5)
    for c, m in enumerate(("knn", show_method)):
        sims = _resim(res, F, "T1", m, [i])
        if sims:
            errs = [np.mean(np.abs(x[0] - tgt)) if x else np.inf for x in sims[0]]
            b = int(np.argmin(errs))
            ax.plot(wl, sims[0][b][0], color=PAL[c], lw=1.0,
                    label=NAME[m].replace("$k$-NN lookup", "k-NN").replace("Differentiable physics", "Diff. physics"))
            res_ax.plot(wl, sims[0][b][0] - tgt, color=PAL[c], lw=0.8)
    res_ax.set_xticks([]); res_ax.tick_params(labelsize=5, length=1.5)
    res_ax.set_ylabel("resid.", fontsize=5, labelpad=1)
    res_ax.patch.set_alpha(0.85)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(LBL_T)
    ax.set_xticks([500, 1500, 2500])
    ax.legend(fontsize=6, loc="center right", handlelength=1.2)
    _panel(ax, "a")

    # (b) T2X
    ax = axs[1]
    ax.scatter(e, w, s=1.2, color="#c9c9c9", lw=0, rasterized=True)
    fm = front_mask(e, w)
    o = np.argsort(e[fm])
    ax.plot(e[fm][o], w[fm][o], color=PAL[0], lw=1.2, label="training front")
    t2 = np.load(res / "tasks" / f"{F}_T2X.npz", allow_pickle=True)
    C = t2["constraints"]
    ax.scatter(C[:, 0], C[:, 1], marker="x", s=12, color=INK, lw=0.8, label="targets", zorder=3)
    sims = _resim(res, F, "T2X", show_method)
    if sims:
        for (c1, c2), props in zip(C, sims):
            ok = [x for x in props if x]
            if not ok:
                continue
            marg = [min(x[1] - c1, (x[2] - c2) / c2) for x in ok]
            b = ok[int(np.argmax(marg))]
            met = max(marg) >= 0
            ax.scatter(b[1], b[2], s=9, facecolor=PAL[1] if met else "white", edgecolor=PAL[1], lw=0.7, zorder=4)
        ax.scatter([], [], s=9, facecolor=PAL[1], edgecolor=PAL[1], label="proposal, met")
        ax.scatter([], [], s=9, facecolor="white", edgecolor=PAL[1], label="proposal, missed")
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel(LBL_E)
    ax.set_ylabel(LBL_P)
    ax.legend(fontsize=6, loc="upper right", handlelength=1.0, handletextpad=0.4)
    _panel(ax, "b")

    # (c) T3
    ax = axs[2]
    prof = crops.load(cfg["tasks"]["T3"]["profiles"][0])
    cols = {kk: tr["metrics"][:, j] for j, kk in enumerate(k)}
    ok = crops.feasible_mask(cols, prof)
    sc = crops.score_array(cols, prof)
    ax.scatter(e[~ok], w[~ok], s=1.2, color="#dcdcdc", lw=0, rasterized=True, label="infeasible")
    ax.scatter(e[ok], w[ok], s=1.2, color=PAL[0], alpha=0.45, lw=0, rasterized=True, label="feasible")
    xs = np.linspace(0.3, 1.0, 10)
    for lev in np.linspace(np.percentile(sc[ok], 50), sc[ok].max(), 3):
        ax.plot(xs, (lev - xs) * 1000, color=INK2, lw=0.5, ls="--")
    j = int(np.argmax(np.where(ok, sc, -np.inf)))
    ax.scatter(e[j], w[j], marker="*", s=55, facecolor="white", edgecolor=INK, lw=0.8, zorder=4, label="best in data")
    sims = _resim(res, F, "T3", show_method)
    if sims:
        best = max((x for x in sims[0] if x), key=lambda x: crops.score_array({kk: np.array([x[3][kk]]) for kk in x[3]}, prof)[0])
        ax.scatter(best[1], best[2], marker="*", s=70, color=PAL[1], zorder=5, label="proposal")
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(bottom=0, top=max(w[ok].max() * 1.6, 50))
    ax.set_xlabel(LBL_E)
    ax.legend(fontsize=6, loc="upper right", markerscale=1.0, handletextpad=0.3)
    for h in ax.get_legend().legend_handles[:2]:
        h.set_sizes([12])
    _panel(ax, "c")

    # (d) T4
    ax = axs[3]
    t4 = np.load(res / "tasks" / f"{F}_T4.npz", allow_pickle=True)
    spec = design_space.get(F)
    fv = total_fv_array(spec, tr["design_raw"])
    sims = _resim(res, F, "T4", show_method)
    for c, bgt in enumerate(t4["budgets"]):
        sel = fv <= bgt
        fm = front_mask(e[sel], w[sel])
        o = np.argsort(e[sel][fm])
        ax.step(e[sel][fm][o], w[sel][fm][o], where="post", color=PAL[c], lw=1.0, alpha=0.55,
                label=f"$f_v\\leq${bgt:.0e}".replace("e-0", "e-"))
        if sims:
            pts = np.array([(x[1], x[2]) for x in sims[c] if x])
            if len(pts):
                ax.scatter(pts[:, 0], pts[:, 1], s=10, color=PAL[c], edgecolor="white", lw=0.4, zorder=4)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel(LBL_E)
    ax.legend(fontsize=6, loc="upper right", handlelength=1.2)
    _panel(ax, "d")
    fig.tight_layout(pad=0.3, w_pad=0.4)
    fig.savefig(Fd / "tasks.pdf", dpi=300)
    plt.close(fig)


def fig_hero_spectrum(Fd, res, F="F1"):
    """Spectrum panel of Fig. 1: sunlight, the bands that matter, water alone and one filter."""
    import matplotlib.pyplot as plt
    from loaders import load_split
    from openplasmofluid import crops
    from openplasmofluid.solar import solar_spectrum
    from openplasmofluid.fast import forward_batch
    from openplasmofluid import design_space
    wl_s, E = solar_spectrum("AM1.5G")
    tr = load_split(str(res / "data" / F / "train_*.npz"))
    k = tr["meta"]["metric_keys"]
    cols = {kk: tr["metrics"][:, j] for j, kk in enumerate(k)}
    prof = crops.load("leafy_greens")          # v0.7: a sourced profile
    ok = crops.feasible_mask(cols, prof)
    j = int(np.argmax(np.where(ok, crops.score_array(cols, prof), -np.inf)))
    d = design_space.get(F).to_design(tr["design_raw"][j])
    water = forward_batch([{"species": [], "L_mm": d["L_mm"], "base_fluid": "water"}], n_nodes=1)[0]
    wl = tr["wl_nm"]
    fig, ax = plt.subplots(figsize=(W_HERO, 2.2))
    ax.fill_between(wl_s, 0, E / E.max(), color="#e2e2e2", lw=0, label="AM1.5G sunlight (norm.)")
    ax.axvspan(400, 750, color=PAL[2], alpha=0.16, lw=0)
    ax.axvspan(750, 1350, color=PAL[1], alpha=0.12, lw=0)
    ax.text(575, 1.03, "ePAR\npass", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.text(1050, 1.03, "NIR\nabsorb", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.text(1900, 1.03, "water absorbs", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.plot(wl, water["spectra"].T_hem, color=INK2, lw=1.0, ls="--", label=f"water only ({d['L_mm']:.0f} mm)")
    sp = d["species"][0]
    lab = f"{sp['material']} nanofluid"
    ax.plot(wl, tr["T_hem"][j], color=PAL[0], lw=1.5, label=lab)
    # v0.7: the particle contribution alone, as the ratio to the water-only channel
    Tw = np.asarray(water["spectra"].T_hem)
    ratio = np.where(Tw > 0.05, tr["T_hem"][j] / np.maximum(Tw, 1e-9), np.nan)
    ax.plot(wl, np.clip(ratio, 0, 1), color=PAL[1], lw=1.0, ls=":", label="particles alone (filter / water)")
    ax.set_xlim(300, 2500)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Transmittance")
    ax.legend(fontsize=6.3, loc="center right", bbox_to_anchor=(1.0, 0.6))
    fig.tight_layout(pad=0.2)
    fig.savefig(Fd / "hero_spectrum.pdf")
    plt.close(fig)


def fig_leaderboard(Fd, cfg, rows):
    """Heatmap: every method x (task, family), scaled per column from worst (0) to best (1)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    R = full_size(rows, cfg)
    fams = [F for F in FAMS if F in cfg["families"]]
    keys = [("T1", "resim_MAE_bestM", False), ("T2X", "best_margin_median", True),
            ("T3", "score_ratio_vs_data_mean", True), ("T4", "hv_ratio_vs_data_mean", True)]
    keys.insert(2, ("T2R", "best_margin_median", True))                       # v0.7
    keys += [(T, "resim_MAE_bestM", False) for T in ("T1N", "T1P", "T1H") if T in cfg["tasks"]]
    keys = [kk for kk in keys if any(r["task"] == kk[0] for r in R)]
    meths = [m for m, _, _ in METHODS if any(r["method"] == m for r in R)]
    cols = [(T, F) for T, _, _ in keys for F in fams]
    Z = np.full((len(meths), len(cols)), np.nan)
    RAW = np.full_like(Z, np.nan)                       # v0.7: raw values printed in the cells
    RAW_SCALE = {"resim_MAE_bestM": 1e3, "best_margin_median": 1e3}
    for ci, (T, F) in enumerate(cols):
        key, hi = next((kk, h) for t, kk, h in keys if t == T)
        d = collect(R, T, key)
        v = np.array([np.mean(d[(m, F)]) if d.get((m, F)) and np.all(np.isfinite(d[(m, F)])) else np.nan for m in meths])
        RAW[:, ci] = v * RAW_SCALE.get(key, 1.0)
        if np.sum(np.isfinite(v)) < 2:
            continue
        lo, up = np.nanmin(v), np.nanmax(v)
        Z[:, ci] = (v - lo) / (up - lo + 1e-12) if hi else (up - v) / (up - lo + 1e-12)
    order = np.argsort(-np.nanmean(Z, 1))
    Z, RAW, meths = Z[order], RAW[order], [meths[i] for i in order]
    cmap = LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#8db8ef", "#257de0", "#0d3f86"])
    cmap.set_bad("#f6f6f6")
    fig, ax = plt.subplots(figsize=(W_FULL, 0.3 * len(meths) + 1.0))
    im = ax.imshow(Z, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for ri in range(len(meths)):
        for ci in range(len(cols)):
            if np.isnan(Z[ri, ci]):
                ax.text(ci, ri, "–", ha="center", va="center", fontsize=6, color="#9a9a9a")
            else:
                rv = RAW[ri, ci]
                txt = f"{rv:.1f}" if abs(rv) >= 0.995 else f"{rv:.2f}"
                ax.text(ci, ri, txt, ha="center", va="center", fontsize=4.2,
                        color="white" if Z[ri, ci] > 0.55 else INK,
                        fontweight="bold" if Z[ri, ci] >= 1 - 1e-9 else "normal")
    ax.set_yticks(range(len(meths)))
    ax.set_yticklabels([NAME[m].replace("$k$-NN lookup", "k-NN lookup") for m in meths], fontsize=7.5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([F for _, F in cols], fontsize=7, rotation=90)
    for gi, (T, _, _) in enumerate(keys):
        ax.text(gi * len(fams) + (len(fams) - 1) / 2, -0.8, T, ha="center", va="bottom", fontsize=8.5,
                fontweight="bold", color=INK)
        if gi:
            ax.axvline(gi * len(fams) - 0.5, color="white", lw=2)
    ax.grid(False)
    for sp_ in ax.spines.values():
        sp_.set_visible(True)
        sp_.set_linewidth(0.8)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Relative score (best = 1)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7, length=0)
    cb.outline.set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(Fd / "leaderboard.pdf")
    plt.close(fig)


# Tables that appear in the main text of the npj Computational Materials version; all others go to the SI.
NPJ_MAIN_TABLES = ("data", "t1", "t2x", "t3t4", "t1_mismatch", "ablation")
# Labels that live in the Supplementary Information (supp.tex) and are referenced from main-text tables.
NPJ_SI_LABELS = ("significance", "models", "tuning_spaces", "validation", "cost", "tuning", "sampling", "materials")
# Tighter column spacing for the narrower Springer Nature text block (T1 and T3/T4 are the widest tables).
NPJ_TABCOLSEP = {"t1": "1.5pt", "t3t4": "1.5pt"}



def fig_data_efficiency(rows, cfg, path):
    """T1 error and success against training-set size, one column per family of the data_efficiency grid,
    mean +/- s.d. over seeds; the full training set comes from the main grid."""
    import matplotlib
    import matplotlib.pyplot as plt
    g = cfg["grids"].get("data_efficiency", {})
    fams = [F for F in g.get("families", ["F1"]) if any(r["family"] == F and r["task"] == "T1" for r in rows)]
    seeds = g.get("seeds", [0])
    full = None
    meths = [k for k, _, _ in METHODS if k in g.get("methods", [])]
    if not fams or not meths:
        return
    fig, axs = plt.subplots(2, len(fams), figsize=(W_FULL, 3.9), squeeze=False)
    for c, F in enumerate(fams):
        for i, k in enumerate(meths):
            by = defaultdict(list)
            for r in rows:
                if r["family"] != F or r["task"] != "T1" or r["method"] != k or r["seed"] not in seeds:
                    continue
                gs = r.get("grids", [r.get("grid")])
                if "data_efficiency" in gs or "main" in gs:
                    n = r.get("train_size")
                    if n:
                        by[int(n)].append((r["resim_MAE_bestM"], r["success_rate@MAE<=0.005"]))
            if not by:
                continue
            n = sorted(by)
            for row, idx, sc in ((0, 0, 1e3), (1, 1, 1.0)):
                m = np.array([np.mean([v[idx] for v in by[x]]) for x in n]) * sc
                sd = np.array([np.std([v[idx] for v in by[x]], ddof=1) if len(by[x]) > 1 else 0 for x in n]) * sc
                axs[row][c].errorbar(n, m, yerr=sd, fmt="-o", ms=3, lw=1.2, capsize=1.5, color=PAL[i],
                                     label=NAME[k].replace("$k$-NN lookup", "k-NN"))
        for row in (0, 1):
            ax = axs[row][c]
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: {1e3: "1k", 1e4: "10k", 1e5: "100k"}.get(v, "")))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axs[0][c].set_title({"F1": "Spheres", "F2": "Core-shells", "F3A": "Rods", "F3B": "Plates",
                             "F4": "Blends"}.get(F, F))
        axs[0][c].set_yscale("log")
        axs[0][c].yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        axs[0][c].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axs[0][c].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axs[1][c].set_ylim(0, 1.02)
        axs[1][c].set_xlabel("Training designs")
    axs[0][0].set_ylabel("T1 MAE ($\\times10^{3}$)")
    axs[1][0].set_ylabel("Success (MAE $\\leq$ 0.005)")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, rect=(0, 0.12, 1, 1))
    fig.savefig(path)
    plt.close(fig)

def npj_tables(out):
    """Adapt the generated tables to the npj (Springer Nature sn-jnl) layout, in place.

    Main-text tables: footnotesize, tighter columns, [!htbp] placement (they are collected at the end of the
    manuscript), and references to SI tables rewritten as "Supplementary Table~\\ref{SI-tab:...}", which
    resolve through xr (\\externaldocument[SI-]{supp}). SI tables keep their own labels."""
    import re
    T = Path(out) / "tables"
    for name in NPJ_MAIN_TABLES:
        f = T / f"{name}.tex"
        if not f.exists():
            continue
        s = f.read_text()
        s = s.replace("\\begin{table}[t]", "\\begin{table}[!htbp]", 1)
        s = s.replace("\\small", "\\footnotesize", 1)
        s = re.sub(r"\\setlength\{\\tabcolsep\}\{[0-9.]+pt\}",
                   lambda m: f"\\setlength{{\\tabcolsep}}{{{NPJ_TABCOLSEP.get(name, '3pt')}}}", s, count=1)
        for lab in NPJ_SI_LABELS:
            s = re.sub(r"(?<!Supplementary )Table~\\ref\{tab:" + lab + r"\}",
                       f"Supplementary Table~\\\\ref{{SI-tab:{lab}}}", s)
        f.write_text(s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="paper directory (tables/ and figs/ are written there)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--npj", action="store_true",
                    help="adapt tables to the npj Computational Materials (sn-jnl) manuscript layout")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    res, rows, stats, val = load(cfg)
    tables(a.out, cfg, rows, stats, val)
    if not a.no_figures:
        figures(a.out, cfg, rows, res)
        Fd = Path(a.out) / "figs"
        _style()
        fig_hero_spectrum(Fd, res)
        fig_tasks(Fd, cfg, res)
        fig_leaderboard(Fd, cfg, rows)
    if a.npj:
        npj_tables(a.out)
    from experiments.report_revision import run as run_revision      # v0.7 revision outputs
    run_revision(cfg, a.out)
    print(f"tables and figures written to {a.out}" + (" (npj layout)" if a.npj else ""))


if __name__ == "__main__":
    main()
