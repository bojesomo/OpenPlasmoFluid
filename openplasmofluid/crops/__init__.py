"""Crop profiles for task T3: constraints and a scalar score on stage-4 metrics.

v0.7: three literature-informed profiles (leafy_greens, fruiting_vegetables, ornamentals) with sources in
each file; their values are benchmark settings, not agronomic recommendations. example_demo.yaml holds ILLUSTRATIVE values so that
T3 runs end to end; they are not agronomic recommendations.
"""
from __future__ import annotations

from pathlib import Path

import yaml

PROFILES = Path(__file__).parent
_MIN = {"T_PAR_min": "T_PAR", "T_ePAR_min": "T_ePAR", "R_FR_min": "R_FR", "blue_frac_min": "blue_frac",
        "T_UVA_min": "T_UVA"}
_MAX = {"R_FR_max": "R_FR", "T_UVA_max": "T_UVA"}
_SCALE = {"absorbed_particles_W": 1e-3, "absorbed_W": 1e-3, "transmitted_W": 1e-3, "PPFD_umol": 1e-3,
          "absorbed_particles_NIR_W": 1e-3, "absorbed_particles_PAR_W": 1e-3, "absorbed_particles_IR_W": 1e-3}


def available() -> list:
    return sorted(p.stem for p in PROFILES.glob("*.yaml"))


def load(name_or_path) -> dict:
    p = Path(name_or_path)
    if not p.exists():
        p = PROFILES / f"{name_or_path}.yaml"
    return yaml.safe_load(p.read_text())


def violations(metrics: dict, profile: dict) -> list:
    out = []
    cons = profile.get("constraints", {}) or {}
    for key, m in _MIN.items():
        v = cons.get(key)
        if v is not None and metrics[m] < v:
            out.append(f"{m}={metrics[m]:.3g} < {v}")
    for key, m in _MAX.items():
        v = cons.get(key)
        if v is not None and metrics[m] > v:
            out.append(f"{m}={metrics[m]:.3g} > {v}")
    return out


def score(metrics: dict, profile: dict) -> float:
    w = profile.get("score_weights", {}) or {}
    return float(sum(wt * metrics[k] * _SCALE.get(k, 1.0) for k, wt in w.items()))


def is_usable(profile: dict) -> bool:
    """True when the profile is not marked as a template and sets a constraint or score weight."""
    if profile.get("template"):
        return False
    cons = profile.get("constraints", {}) or {}
    return any(v is not None for v in cons.values()) or bool(profile.get("score_weights"))


def feasible_mask(columns: dict, profile: dict):
    """Vectorised violations(): columns maps metric name -> array. True where all constraints hold."""
    import numpy as np
    n = len(next(iter(columns.values())))
    ok = np.ones(n, bool)
    cons = profile.get("constraints", {}) or {}
    for key, m in _MIN.items():
        if cons.get(key) is not None:
            ok &= np.asarray(columns[m]) >= cons[key]
    for key, m in _MAX.items():
        if cons.get(key) is not None:
            ok &= np.asarray(columns[m]) <= cons[key]
    return ok


def score_array(columns: dict, profile: dict):
    """Vectorised score()."""
    import numpy as np
    w = profile.get("score_weights", {}) or {}
    n = len(next(iter(columns.values())))
    out = np.zeros(n)
    for k, wt in w.items():
        out += wt * np.asarray(columns[k]) * _SCALE.get(k, 1.0)
    return out
