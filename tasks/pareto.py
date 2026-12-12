"""Shared helpers for the constraint tasks T2 and T2X.

Objectives (both maximised): T_ePAR (photon-weighted, 400-750 nm) and
absorbed_particles_W (solar power absorbed by the particles, W m^-2).
"""
from __future__ import annotations

import numpy as np

OBJECTIVES = ("T_ePAR", "absorbed_particles_W")
ABS_FLOOR_W = 1.0  # floor for the relative margin on absorbed power


def objectives(metrics: np.ndarray, metric_keys: list) -> tuple[np.ndarray, np.ndarray]:
    return (metrics[:, metric_keys.index("T_ePAR")],
            metrics[:, metric_keys.index("absorbed_particles_W")])


def front_mask(e: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Non-dominated points when maximising both e and w (O(n log n), 2 objectives)."""
    order = np.lexsort((-w, -e))  # e descending, ties by w descending
    mask = np.zeros(len(e), bool)
    best_w = -np.inf
    for i in order:
        if w[i] > best_w:
            mask[i] = True
            best_w = w[i]
    return mask


def front_layers(e: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Non-dominated sorting: layer 1 is the Pareto front, layer 2 the front of the rest, ..."""
    layer = np.zeros(len(e), int)
    remaining = np.arange(len(e))
    k = 1
    while remaining.size:
        m = front_mask(e[remaining], w[remaining])
        layer[remaining[m]] = k
        remaining = remaining[~m]
        k += 1
    return layer


def margin(e, w, c_e, c_w):
    """Signed margin to the constraints (e >= c_e, w >= c_w): >= 0 means both are met.

    The smaller of the absolute ePAR margin and the relative absorbed-power margin.
    """
    return np.minimum(np.asarray(e) - c_e, (np.asarray(w) - c_w) / max(c_w, ABS_FLOOR_W))


def share_feasible(e, w, constraints) -> np.ndarray:
    """For each constraint pair, the share of (e, w) points that meet it."""
    return np.array([np.mean((e >= c[0]) & (w >= c[1])) for c in constraints])


def hypervolume_2d(e, w, w_scale: float = 1e-3) -> float:
    """Area dominated by the points (maximising e and w*w_scale) above the origin."""
    e = np.asarray(e, float)
    w = np.asarray(w, float) * w_scale
    keep = (e > 0) & (w > 0)
    e, w = e[keep], w[keep]
    if e.size == 0:
        return 0.0
    m = front_mask(e, w)
    e, w = e[m], w[m]
    order = np.argsort(w)            # w ascending -> e descending along the front
    e, w = e[order], w[order]
    return float(np.sum(e * np.diff(np.concatenate([[0.0], w]))))


def total_fv_array(spec, design_raw) -> np.ndarray:
    """Total particle volume fraction of each raw design."""
    from openplasmofluid.design_space import total_f_v
    return np.array([total_f_v(spec.to_design(r)) for r in np.asarray(design_raw)])


def metric_columns(metrics: np.ndarray, metric_keys: list) -> dict:
    return {k: metrics[:, i] for i, k in enumerate(metric_keys)}
