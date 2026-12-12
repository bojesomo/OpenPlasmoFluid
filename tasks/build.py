from __future__ import annotations

from openplasmofluid.parallel import safe_pool
import argparse
import json

import numpy as np

from evaluate.reference import water_reference
from loaders import load_split

from openplasmofluid import crops, design_space

from .pareto import (front_layers, front_mask, hypervolume_2d, metric_columns, objectives,
                     share_feasible, total_fv_array)

# T2: targets sit just inside the test split's trade-off front.
T2_SLACK = {"T_ePAR": 0.005, "absorbed_particles_W": 0.02}      # absolute, relative
# T2X: targets sit beyond the training data's trade-off front.
T2X_STEP = {"T_ePAR": 0.01, "absorbed_particles_W": 0.05}       # absolute, relative
# T2R (v0.7): targets just below held-out designs that lie beyond the training front (reachable by construction)
T2R_SLACK = {"T_ePAR": 0.002, "absorbed_particles_W": 0.005}
MIN_ABSORBED_W = 10.0   # skip the water-like corner of the front, where nothing is asked of particles
DEFAULT_MIN_CONTRAST = {"T1": 0.02}
DEFAULT_T4_BUDGETS = (1e-6, 1e-5, 1e-4)   # total particle volume fraction allowed per T4 instance


def _common(d, task):
    return {"task": task, "family": d["meta"]["family"], "version": d["meta"]["version"],
            "tier": d["meta"]["tier"], "solar": d["meta"]["solar"],
            "n_nodes": int(d["meta"].get("size_quadrature_nodes", 9))}


def build_t3(test_pattern: str, profiles: list, train_pattern: str | None = None) -> dict:
    """T3: one instance per crop profile. Maximise the profile's score subject to its
    constraints. References: best feasible score among test (and train) designs."""
    loaded = []
    for name in profiles:
        p = crops.load(name)
        if not crops.is_usable(p):
            raise ValueError(f"profile {name!r} sets no constraints or score weights, or is still marked "
                             "'template: true'; fill it in from sources first "
                             "(or try --profiles example_demo, whose values are illustrative only)")
        loaded.append(p)
    d = load_split(test_pattern)
    tr = load_split(train_pattern) if train_pattern else None
    for name, p in zip(profiles, loaded):
        if p.get("solar_spectrum", d["meta"]["solar"]) != d["meta"]["solar"]:
            print(f"warning: profile {name!r} names solar {p['solar_spectrum']!r} but the data use "
                  f"{d['meta']['solar']!r}; scoring uses the data's spectrum")
        p["_name"] = name
    out = _common(d, "T3")
    out["profiles"] = loaded
    def refs(split):
        cols = metric_columns(split["metrics"], split["meta"]["metric_keys"])
        best, share = [], []
        for p in loaded:
            ok = crops.feasible_mask(cols, p)
            sc = crops.score_array(cols, p)
            best.append(float(sc[ok].max()) if ok.any() else np.nan)
            share.append(float(ok.mean()))
        return np.array(best), np.array(share)
    out["test_best_score"], out["test_share_feasible"] = refs(d)
    if tr is not None:
        out["train_best_score"], out["train_share_feasible"] = refs(tr)
        out["train_size_at_build"] = int(len(tr["metrics"]))
    return out


def build_t4(test_pattern: str, budgets=DEFAULT_T4_BUDGETS, train_pattern: str | None = None) -> dict:
    """T4: one instance per loading budget. Maximise (T_ePAR, absorbed_particles_W) jointly
    with total volume fraction <= budget; scored by the hypervolume of the proposals
    relative to the data's own front under the same budget."""
    d = load_split(test_pattern)
    tr = load_split(train_pattern) if train_pattern else None
    spec = design_space.get(d["meta"]["family"])
    out = _common(d, "T4")
    out["budgets"] = np.asarray(budgets, float)
    def ref_hv(split):
        e, w = objectives(split["metrics"], split["meta"]["metric_keys"])
        fv = total_fv_array(spec, split["design_raw"])
        return np.array([hypervolume_2d(e[fv <= b], w[fv <= b]) for b in budgets])
    out["test_ref_hv"] = ref_hv(d)
    out["hv_reference_point"] = np.array([0.0, 0.0])      # (T_ePAR, absorbed kW/m2), v0.7: stated explicitly
    if tr is not None:
        out["train_ref_hv"] = ref_hv(tr)
        out["train_size_at_build"] = int(len(tr["metrics"]))
        # v0.7: equal-cardinality reference, the best M-point subset of the training front (greedy hypervolume)
        e, w = objectives(tr["metrics"], tr["meta"]["metric_keys"])
        fv = total_fv_array(spec, tr["design_raw"])
        out["train_oracle_hv_M"] = np.array([greedy_hv_subset(e[fv <= b], w[fv <= b], ORACLE_M)[1] for b in budgets])
        out["oracle_M"] = ORACLE_M
    return out


ORACLE_M = 8


def greedy_hv_subset(e, w, M, w_scale=1e-3):
    """Indices and hypervolume of an M-point subset of the front chosen greedily by hypervolume gain."""
    m = np.where(front_mask(e, w))[0]
    chosen = []
    for _ in range(min(M, len(m))):
        best, best_hv = None, -1.0
        for j in m:
            if j in chosen:
                continue
            hv = hypervolume_2d(e[chosen + [j]], w[chosen + [j]], w_scale)
            if hv > best_hv:
                best, best_hv = j, hv
        chosen.append(best)
    return np.array(chosen, int), (hypervolume_2d(e[chosen], w[chosen], w_scale) if chosen else 0.0)


def build_constraint_task(task: str, test_pattern: str, n: int, seed: int,
                          train_pattern: str | None = None, min_absorbed_w: float = MIN_ABSORBED_W) -> dict:
    """T2: constraints just inside the TEST split's Pareto front (achievable; hard to match by chance).
    T2X: constraints beyond the TRAIN split's Pareto front (no training design meets them;
    only methods that search the physics can; feasibility is not guaranteed).
    """
    d = load_split(test_pattern)
    keys = d["meta"]["metric_keys"]
    e_te, w_te = objectives(d["metrics"], keys)
    tr = load_split(train_pattern) if train_pattern else None
    if tr is not None and tr["meta"]["family"] != d["meta"]["family"]:
        raise ValueError("train and test shards are from different families")
    rng = np.random.default_rng(seed)
    out = _common(d, task)
    out.update(min_absorbed_W=float(min_absorbed_w), constraint_names=["T_ePAR_min", "absorbed_particles_W_min"])
    if task == "T2":
        layer = front_layers(e_te, w_te)
        cand = np.where(w_te >= min_absorbed_w)[0]
        cand = cand[np.lexsort((rng.random(cand.size), layer[cand]))]   # front first, random within a layer
        idx = np.sort(cand[:n])
        C = np.stack([e_te[idx] - T2_SLACK["T_ePAR"],
                      w_te[idx] * (1 - T2_SLACK["absorbed_particles_W"])], axis=1)
        out.update(test_index=idx, reference_design_raw=d["design_raw"][idx],
                   reference_front_layer=layer[idx], max_layer_used=int(layer[idx].max()) if len(idx) else 0)
    elif task == "T2R":
        # v0.7: certifiably reachable targets beyond the training front. Each target is placed just below a
        # held-out design (from --test, typically an extra hold-out pool) that lies beyond the training front,
        # so at least one valid design meets it (the certificate), while no training design does.
        if tr is None:
            raise ValueError("T2R needs --train")
        e_tr, w_tr = objectives(tr["metrics"], tr["meta"]["metric_keys"])
        cand = np.where(w_te >= min_absorbed_w)[0]
        C_all = np.stack([e_te[cand] - T2R_SLACK["T_ePAR"], w_te[cand] * (1 - T2R_SLACK["absorbed_particles_W"])], 1)
        beyond = share_feasible(e_tr, w_tr, C_all) == 0.0
        cand, C_all = cand[beyond], C_all[beyond]
        if len(cand) < n:
            print(f"warning: only {len(cand)} held-out designs lie beyond the training front; building {len(cand)} "
                  "targets (add hold-out shards with --test to get more)")
        pick = np.sort(rng.choice(len(cand), size=min(n, len(cand)), replace=False)) if len(cand) else np.array([], int)
        idx = cand[pick]
        C = C_all[pick]
        out.update(test_index=idx, certificate_design_raw=d["design_raw"][idx],
                   n_beyond_front=int(len(cand)), n_pool=int(len(e_te)))
    elif task == "T2X":
        if tr is None:
            raise ValueError("T2X needs --train: its targets lie beyond the training data's front")
        e_tr, w_tr = objectives(tr["metrics"], tr["meta"]["metric_keys"])
        front = np.where(front_mask(e_tr, w_tr) & (w_tr >= min_absorbed_w))[0]
        if len(front) < n:
            print(f"warning: the training front has only {len(front)} points above "
                  f"{min_absorbed_w} W/m2; building {len(front)} targets")
        idx = np.sort(rng.choice(front, size=min(n, len(front)), replace=False))
        C = np.stack([e_tr[idx] + T2X_STEP["T_ePAR"],
                      w_tr[idx] * (1 + T2X_STEP["absorbed_particles_W"])], axis=1)
        out.update(train_front_index=idx, train_front_size=int(len(front)))
    else:
        raise ValueError(task)
    out["constraints"] = C
    out["test_share_feasible"] = share_feasible(e_te, w_te, C)
    if tr is not None:
        e_tr, w_tr = objectives(tr["metrics"], tr["meta"]["metric_keys"])
        out["train_share_feasible"] = share_feasible(e_tr, w_tr, C)
        out["train_size_at_build"] = int(len(e_tr))
    return out


def build(task: str, test_pattern: str, n: int, seed: int, min_contrast: float | None = None,
          train_pattern: str | None = None, profiles=("example_demo",), budgets=DEFAULT_T4_BUDGETS) -> dict:
    """T1: pick n targets at random from the test split (T2 and T2X: see build_constraint_task).

    min_contrast: keep only test designs whose spectrum is at least this far (MAE)
    from the best plain-water channel. Default 0.02 for T1 (targets that plain water
    already explains say nothing about a method) and 0 for T2.
    """
    if task in ("T2", "T2X", "T2R"):
        return build_constraint_task(task, test_pattern, n, seed, train_pattern)
    if task == "T3":
        return build_t3(test_pattern, list(profiles), train_pattern)
    if task == "T4":
        return build_t4(test_pattern, budgets, train_pattern)
    if task != "T1":
        raise NotImplementedError(f"{task} is planned; implemented: T1, T2, T2X, T3, T4")
    d = load_split(test_pattern)
    if min_contrast is None:
        min_contrast = DEFAULT_MIN_CONTRAST[task]
    contrast, _ = water_reference(d["T_hem"], d["meta"]["tier"], d["meta"]["solar"])
    eligible = np.where(contrast >= min_contrast)[0]
    if len(eligible) < n:
        print(f"warning: only {len(eligible)} of {len(contrast)} test designs have contrast >= "
              f"{min_contrast}; using all of them")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(eligible, size=min(n, len(eligible)), replace=False))
    out = _common(d, task)
    out.update({"test_index": idx,
           "reference_design_raw": d["design_raw"][idx], "contrast": contrast[idx],
           "min_contrast": float(min_contrast),
           "eligible_share": float(len(eligible) / len(contrast))})
    if "f_v" in d["meta"]["design_columns"]:
        out["reference_f_v"] = d["design_raw"][idx, d["meta"]["design_columns"].index("f_v")]
    out["target_T_hem"] = d["T_hem"][idx]
    return out


MISMATCH = ("none", "noise", "polydisperse", "highfid")


def _hf_init():
    from openplasmofluid import transport
    from openplasmofluid.materials import set_optics
    from openplasmofluid.parallel import limit_threads
    limit_threads(1)
    set_optics("alt")
    transport.QUAD_PTS = 32


def _hf_one(args):
    from openplasmofluid.forward import forward
    design, tier, solar, n_nodes = args
    return forward(design, tier=tier, solar=solar, n_nodes=n_nodes)["spectra"].T_hem


def simulate_highfid(designs, tier, solar, n_nodes=15, workers=4):
    """Reference engine with alternative optical constants (Olmon Au, Yang Ag, McPeak Cu; Drude damping x1.3),
    32-point adding-doubling and a finer size quadrature: a model the benchmark's judge does not share."""
    with safe_pool("spawn", workers, initializer=_hf_init) as p:
        return np.array(p.map(_hf_one, [(d, tier, solar, n_nodes) for d in designs], chunksize=4))


def apply_mismatch(t: dict, variant: str, seed: int, noise: float = 0.005, sigma_add: float = 0.25) -> dict:
    """Model-mismatch variants of T1: targets that the scoring model cannot reproduce exactly.

    noise         Gaussian noise of standard deviation `noise` on every target value, clipped to [0, 1]
                  like a measured transmittance. Clipping matters where T is near 0 (beyond ~1350 nm in
                  water) or 1, so the realised mean absolute noise is below sigma*sqrt(2/pi) = 0.0040.
    highfid       (v0.7) targets simulated with a model the judge does not share: alternative optical
                  constants for Au/Ag/Cu, perturbed Drude damping, 32-point transport and 15 size nodes.
    polydisperse  each target re-simulated with every species' log-normal width widened to
                  sigma_g + sigma_add, beyond the range any family allows, like a real batch that
                  is more polydisperse than the design model assumes.
    Scoring is unchanged (re-simulated spectrum vs the given target). The task file also keeps
    the clean targets and the error of the design that generated each target
    (`generating_design_MAE`), the floor a method would hit by recovering that design exactly."""
    if variant == "none":
        return t
    clean = t["target_T_hem"].copy()
    if variant == "noise":
        rng = np.random.default_rng([seed, 7])
        t["target_T_hem"] = np.clip(clean + rng.normal(0.0, noise, clean.shape), 0.0, 1.0)
        t["noise_std"] = float(noise)
    elif variant == "polydisperse":
        from openplasmofluid.fast import simulate_many
        spec = design_space.get(t["family"])
        designs = []
        for raw in t["reference_design_raw"]:
            d = spec.to_design(raw)
            for sp in d["species"]:
                sp["sigma_g"] = float(sp.get("sigma_g", 1.0)) + sigma_add
            designs.append(d)
        res = simulate_many(designs, tier=t["tier"], solar=t["solar"], n_nodes=max(7, int(t["n_nodes"])),
                            workers=4)
        t["target_T_hem"] = np.array([r["spectra"].T_hem for r in res])
        t["sigma_add"] = float(sigma_add)
    elif variant == "highfid":
        spec = design_space.get(t["family"])
        designs = [spec.to_design(raw) for raw in t["reference_design_raw"]]
        t["target_T_hem"] = simulate_highfid(designs, t["tier"], t["solar"], n_nodes=15)
        t["highfid"] = "alt optical constants (Olmon Au, Yang Ag, McPeak Cu), Drude damping x1.3, 32-pt AD, 15 nodes"
    else:
        raise ValueError(f"unknown mismatch variant {variant!r}; choose from {MISMATCH}")
    t["clean_target_T_hem"] = clean
    t["generating_design_MAE"] = np.mean(np.abs(clean - t["target_T_hem"]), axis=1)
    t["mismatch"] = variant
    return t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["T1", "T2", "T2X", "T2R", "T3", "T4"])
    ap.add_argument("--test", required=True, help="glob of test shards")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-contrast", type=float, default=None,
                    help="T1 only: minimum MAE from the best plain-water channel (default 0.02)")
    ap.add_argument("--train", default=None,
                    help="glob of train shards: required for T2X; for T2 adds train_share_feasible")
    ap.add_argument("--profiles", default="example_demo",
                    help="T3: comma-separated crop profiles (names in openplasmofluid/crops or YAML paths)")
    ap.add_argument("--budgets", default=",".join(f"{b:g}" for b in DEFAULT_T4_BUDGETS),
                    help="T4: comma-separated total volume-fraction budgets")
    ap.add_argument("--mismatch", choices=MISMATCH, default="none",
                    help="T1 only: noisy targets, or targets simulated with wider size distributions than "
                         "the family allows (model mismatch)")
    ap.add_argument("--noise", type=float, default=0.005, help="--mismatch noise: standard deviation")
    ap.add_argument("--sigma-add", type=float, default=0.25, help="--mismatch polydisperse: added to sigma_g")
    ap.add_argument("--name", default=None, help="task name recorded in scores (default: the task, e.g. T1N)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.mismatch != "none" and a.task != "T1":
        ap.error("--mismatch applies to T1 only")
    t = build(a.task, a.test, a.n, a.seed, a.min_contrast, a.train,
              profiles=a.profiles.split(","), budgets=[float(x) for x in a.budgets.split(",")])
    t = apply_mismatch(t, a.mismatch, a.seed, a.noise, a.sigma_add)
    t["name"] = a.name or {"none": a.task, "noise": "T1N", "polydisperse": "T1P", "highfid": "T1H"}[a.mismatch]
    meta = {k: v for k, v in t.items() if not isinstance(v, np.ndarray) and k != "constraint_names"}
    meta["constraint_names"] = t.get("constraint_names")
    np.savez_compressed(a.out, meta=json.dumps(meta), **{k: v for k, v in t.items() if isinstance(v, np.ndarray)})
    if a.task == "T3":
        for i, p in enumerate(t["profiles"]):
            print(f"T3 profile {p['_name']}: {t['test_share_feasible'][i]:.1%} of test designs feasible, "
                  f"best test score {t['test_best_score'][i]:.4g}")
        print(f"-> {a.out}")
    elif a.task == "T4":
        print(f"T4 budgets {list(t['budgets'])}: test reference hypervolume {np.round(t['test_ref_hv'], 4).tolist()}"
              f" -> {a.out}")
    elif a.task == "T1":
        extra = ""
        if "generating_design_MAE" in t:
            extra = (f"; {t['mismatch']} mismatch: the generating designs now miss their targets by MAE "
                     f"{np.mean(t['generating_design_MAE']):.4f} on average")
        print(f"{t['name']} on {t['family']}: {len(t['test_index'])} targets with contrast >= {t['min_contrast']} "
              f"({t['eligible_share']:.0%} of the test split eligible){extra} -> {a.out}")
    else:
        msg = f"{a.task} on {t['family']}: {len(t['constraints'])} targets; mean share of test designs meeting " \
              f"them {np.mean(t['test_share_feasible']):.4f}"
        if "train_share_feasible" in t:
            msg += f", of train designs {np.mean(t['train_share_feasible']):.4f}"
        print(msg + f" -> {a.out}")


if __name__ == "__main__":
    main()
