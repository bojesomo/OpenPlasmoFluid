"""Design-space schemas: bounds, constraints, sampling and normalisation per family.

Each family is a FamilySpec. A design is stored two ways:
  - raw row:   1-D float array, columns = spec.columns (SI-ish units as named)
  - design:    dict accepted by openplasmofluid.forward.forward()
Categorical columns are integer ids into the spec's material lists.

Implemented: F1 (MonoSphere), F2 (CoreShell), F3A (Rods) and F3B (Plates), both on the
Kuwata dipole spheroids, and F4 (Blend of up to three species, see BlendSpec).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .materials import DIELECTRICS, DRUDE_PARAMS

LOG_COLS = {"r0_nm", "r_core_nm", "t_shell_nm", "a_nm", "plate_radius_nm", "f_v", "n_e_cm3"}
# v0.7: continuum optics and size-corrected bulk permittivities become doubtful below a few nanometres;
# every spheroid's shortest semi-axis must be at least 2.5 nm (5 nm thick plates, 5 nm wide rods).
MIN_PLATE_HALF_THICKNESS_NM = 2.5
MIN_ROD_SEMI_MINOR_NM = 2.5


@dataclass
class FamilySpec:
    name: str
    columns: list
    bounds: dict                      # continuous column -> (lo, hi)
    categories: dict = field(default_factory=dict)   # categorical column -> list of names
    fixed: dict = field(default_factory=dict)        # constant species fields
    max_total_fv: float = 1e-4

    # ---------------------------------------------------------------- sampling
    def sample(self, rng: np.random.Generator) -> np.ndarray:
        while True:
            row = {}
            for c in self.columns:
                if c in self.categories:
                    row[c] = int(rng.integers(len(self.categories[c])))
                elif c == "n_e_cm3":
                    row[c] = 0.0  # set below once material known
                else:
                    lo, hi = self.bounds[c]
                    row[c] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if c in LOG_COLS \
                        else float(rng.uniform(lo, hi))
            mat = self._drude_material(row)
            if mat is not None:
                lo, hi = DRUDE_PARAMS[mat]["n_e_range"]
                row["n_e_cm3"] = float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
            arr = np.array([row[c] for c in self.columns], dtype=float)
            if not self.violations(arr):
                return arr

    def _drude_material(self, row):
        for c in ("material", "core"):
            if c in row and c in self.categories:
                m = self.categories[c][int(row[c])]
                if m in DRUDE_PARAMS:
                    return m
        return None

    # ------------------------------------------------------------ constraints
    def violations(self, raw: np.ndarray) -> list:
        """Hard-constraint violations for a raw row (empty list = valid)."""
        row = dict(zip(self.columns, raw))
        out = []
        for c, (lo, hi) in self.bounds.items():
            if not (lo * (1 - 1e-9) <= row[c] <= hi * (1 + 1e-9)):
                out.append(f"{c}={row[c]:.4g} outside [{lo}, {hi}]")
        for c, names in self.categories.items():
            if not (0 <= int(round(row[c])) < len(names)):
                out.append(f"{c} id {row[c]} out of range")
        if "core" in row and "shell" in row and not out:
            core = self.categories["core"][int(row["core"])]
            shell = self.categories["shell"][int(row["shell"])]
            if core == shell or (core in DIELECTRICS and shell in DIELECTRICS):
                out.append(f"non-plasmonic or degenerate pair {core}@{shell}")
        if "plate_radius_nm" in row and not out:
            if row["plate_radius_nm"] * row["aspect_ratio"] < MIN_PLATE_HALF_THICKNESS_NM:
                out.append(f"plate thinner than {2 * MIN_PLATE_HALF_THICKNESS_NM:g} nm")
        if "a_nm" in row and not out:
            if row["a_nm"] / row["aspect_ratio"] < MIN_ROD_SEMI_MINOR_NM * (1 - 1e-9):
                out.append(f"rod narrower than {2 * MIN_ROD_SEMI_MINOR_NM:g} nm")
        if row.get("f_v", 0) > self.max_total_fv:
            out.append("total volume fraction above independent-scattering limit")
        return out

    # ------------------------------------------------------------- conversion
    def to_design(self, raw: np.ndarray) -> dict:
        row = dict(zip(self.columns, raw))
        sp = dict(self.fixed)
        if "material" in row:
            sp["material"] = self.categories["material"][int(round(row["material"]))]
        if "core" in row:
            sp["material"] = self.categories["core"][int(round(row["core"]))]
            sp["shell_material"] = self.categories["shell"][int(round(row["shell"]))]
        for c, key in [("r0_nm", "r0_nm"), ("r_core_nm", "r0_nm"), ("t_shell_nm", "t_shell_nm"),
                       ("sigma_g", "sigma_g"), ("f_v", "f_v"), ("a_nm", "r0_nm"),
                       ("aspect_ratio", "aspect_ratio")]:
            if c in row:
                sp[key] = float(row[c])
        if "plate_radius_nm" in row:  # oblate spheroid: symmetry semi-axis = half-thickness
            sp["r0_nm"] = float(row["plate_radius_nm"] * row["aspect_ratio"])
        if row.get("n_e_cm3", 0) > 0:
            sp["n_e_cm3"] = float(row["n_e_cm3"])
        return {"species": [sp], "L_mm": float(row["L_mm"]), "base_fluid": "water"}

    def normalise(self, D: np.ndarray) -> np.ndarray:
        D = np.atleast_2d(D)
        N = np.zeros_like(D, dtype=float)
        for j, c in enumerate(self.columns):
            if c in self.categories:
                N[:, j] = D[:, j] / max(len(self.categories[c]) - 1, 1)
            elif c == "n_e_cm3":
                N[:, j] = np.where(D[:, j] > 0, (np.log10(np.maximum(D[:, j], 1)) - 20) / 2.5, 0.0)
            else:
                lo, hi = self.bounds[c]
                N[:, j] = np.log(D[:, j] / lo) / np.log(hi / lo) if c in LOG_COLS else (D[:, j] - lo) / (hi - lo)
        return N

    def denormalise(self, N: np.ndarray) -> np.ndarray:
        N = np.atleast_2d(N)
        D = np.zeros_like(N, dtype=float)
        for j, c in enumerate(self.columns):
            if c in self.categories:
                D[:, j] = np.clip(np.round(N[:, j] * (len(self.categories[c]) - 1)), 0, len(self.categories[c]) - 1)
            elif c == "n_e_cm3":
                D[:, j] = np.where(N[:, j] > 0, 10 ** (N[:, j] * 2.5 + 20), 0.0)
            else:
                lo, hi = self.bounds[c]
                D[:, j] = lo * (hi / lo) ** N[:, j] if c in LOG_COLS else lo + N[:, j] * (hi - lo)
        return D


SPHERE_MATERIALS = ["Au", "Ag", "Cu", "ITO", "ATO", "CsWO3", "Cu2-xS"]

FAMILIES = {
    "F1": FamilySpec(
        name="F1",
        columns=["material", "r0_nm", "f_v", "L_mm", "n_e_cm3"],
        bounds={"r0_nm": (2.0, 100.0), "f_v": (1e-8, 1e-4), "L_mm": (2.0, 20.0)},
        categories={"material": SPHERE_MATERIALS},
        fixed={"sigma_g": 1.05},
    ),
    "F2": FamilySpec(
        name="F2",
        columns=["core", "shell", "r_core_nm", "t_shell_nm", "sigma_g", "f_v", "L_mm", "n_e_cm3"],
        bounds={"r_core_nm": (5.0, 60.0), "t_shell_nm": (2.0, 40.0), "sigma_g": (1.0, 1.4),
                "f_v": (1e-8, 1e-4), "L_mm": (2.0, 20.0)},
        categories={"core": ["Au", "Ag", "Cu", "SiO2", "TiO2", "ITO", "ATO", "CsWO3", "Cu2-xS"],
                    "shell": ["SiO2", "TiO2", "Au", "Ag"]},
    ),
    "F3A": FamilySpec(
        name="F3A",
        columns=["material", "a_nm", "aspect_ratio", "f_v", "L_mm", "n_e_cm3"],
        bounds={"a_nm": (5.0, 25.0), "aspect_ratio": (1.5, 8.0), "f_v": (1e-8, 1e-4), "L_mm": (2.0, 20.0)},
        categories={"material": ["Au", "Ag", "Cu", "ITO", "Cu2-xS"]},
        fixed={"sigma_g": 1.0, "shape": "spheroid"},
    ),
}

FAMILIES["F3B"] = FamilySpec(
    name="F3B",
    columns=["material", "plate_radius_nm", "aspect_ratio", "f_v", "L_mm", "n_e_cm3"],
    bounds={"plate_radius_nm": (5.0, 30.0), "aspect_ratio": (0.1, 0.6), "f_v": (1e-8, 1e-4), "L_mm": (2.0, 20.0)},
    categories={"material": ["Au", "Ag", "Cu2-xS", "CsWO3"]},
    fixed={"sigma_g": 1.0, "shape": "spheroid"},
)


# ============================================================== F4: blends

BLEND_MATERIALS = ["Au", "Ag", "Cu", "SiO2", "TiO2", "ITO", "ATO", "CsWO3", "Cu2-xS"]
BLEND_SHELLS = ["none", "SiO2", "TiO2", "Au", "Ag"]
BLEND_KINDS = ["sphere", "coreshell", "rod", "plate"]
KIND_RULES = {   # allowed materials, size range (nm), aspect range, shell allowed, size-distribution allowed
    "sphere":    dict(materials=["Au", "Ag", "Cu", "ITO", "ATO", "CsWO3", "Cu2-xS"], size=(3.0, 60.0),
                      aspect=(1.0, 1.0), shell=False, sigma=True),
    "coreshell": dict(materials=BLEND_MATERIALS, size=(5.0, 60.0), aspect=(1.0, 1.0), shell=True, sigma=True),
    "rod":       dict(materials=["Au", "Ag", "Cu", "ITO", "Cu2-xS"], size=(5.0, 25.0),
                      aspect=(1.5, 6.0), shell=False, sigma=False),
    "plate":     dict(materials=["Au", "Ag", "Cu2-xS", "CsWO3"], size=(5.0, 30.0),
                      aspect=(0.1, 0.6), shell=False, sigma=False),
}
SLOT_FIELDS = ["kind", "material", "shell", "size_nm", "t_shell_nm", "aspect", "sigma_g", "f_v", "n_e_cm3"]


class BlendSpec:
    """F4: a blend of 1 to n_slots species, each a sphere, core-shell, rod or plate.

    Columns: n_species, L_mm, then for each slot k: s{k}_kind, s{k}_material, s{k}_shell,
    s{k}_size_nm (sphere radius / core radius / rod half-length / plate radius),
    s{k}_t_shell_nm, s{k}_aspect (rod a/b > 1, plate thickness/diameter < 1, else 1),
    s{k}_sigma_g, s{k}_f_v, s{k}_n_e_cm3. Slots beyond n_species are inactive and hold
    neutral values (f_v = 0). Total volume fraction <= max_total_fv.
    """

    def __init__(self, name="F4", n_slots=3, max_total_fv=1e-4):
        self.name, self.n_slots, self.max_total_fv = name, n_slots, max_total_fv
        self.columns = ["n_species", "L_mm"] + [f"s{k}_{f}" for k in range(1, n_slots + 1) for f in SLOT_FIELDS]
        self.categories = {}
        self.bounds = {"n_species": (1, n_slots), "L_mm": (2.0, 20.0)}
        for k in range(1, n_slots + 1):
            self.categories.update({f"s{k}_kind": BLEND_KINDS, f"s{k}_material": BLEND_MATERIALS,
                                    f"s{k}_shell": BLEND_SHELLS})
            self.bounds.update({f"s{k}_size_nm": (3.0, 60.0), f"s{k}_t_shell_nm": (0.0, 30.0),
                                f"s{k}_aspect": (0.1, 6.0), f"s{k}_sigma_g": (1.0, 1.4),
                                f"s{k}_f_v": (0.0, 1e-4)})
        self.fixed = {}

    # ---------------------------------------------------------------- helpers
    def _slot(self, row, k):
        return {f: row[f"s{k}_{f}"] for f in SLOT_FIELDS}

    @staticmethod
    def _inactive():
        return dict(kind=0, material=0, shell=0, size_nm=3.0, t_shell_nm=0.0, aspect=1.0,
                    sigma_g=1.0, f_v=0.0, n_e_cm3=0.0)

    def _sample_slot(self, rng):
        kind = BLEND_KINDS[int(rng.integers(len(BLEND_KINDS)))]
        r = KIND_RULES[kind]
        mat = r["materials"][int(rng.integers(len(r["materials"])))]
        shell = "none"
        if r["shell"]:
            choices = [x for x in BLEND_SHELLS[1:] if x != mat and not (mat in DIELECTRICS and x in DIELECTRICS)]
            shell = choices[int(rng.integers(len(choices)))]
        lo, hi = r["size"]
        size = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        alo, ahi = r["aspect"]
        aspect = float(np.exp(rng.uniform(np.log(alo), np.log(ahi)))) if ahi > alo else 1.0
        slot = dict(kind=BLEND_KINDS.index(kind), material=BLEND_MATERIALS.index(mat),
                    shell=BLEND_SHELLS.index(shell), size_nm=size,
                    t_shell_nm=float(np.exp(rng.uniform(np.log(2.0), np.log(30.0)))) if r["shell"] else 0.0,
                    aspect=aspect, sigma_g=float(rng.uniform(1.0, 1.4)) if r["sigma"] else 1.0,
                    f_v=float(10 ** rng.uniform(-8, -4)), n_e_cm3=0.0)
        if mat in DRUDE_PARAMS:
            nlo, nhi = DRUDE_PARAMS[mat]["n_e_range"]
            slot["n_e_cm3"] = float(10 ** rng.uniform(np.log10(nlo), np.log10(nhi)))
        return slot

    # ---------------------------------------------------------------- API
    def sample(self, rng: np.random.Generator) -> np.ndarray:
        while True:
            n = int(rng.integers(1, self.n_slots + 1))
            row = {"n_species": n, "L_mm": float(rng.uniform(2.0, 20.0))}
            for k in range(1, self.n_slots + 1):
                slot = self._sample_slot(rng) if k <= n else self._inactive()
                row.update({f"s{k}_{f}": v for f, v in slot.items()})
            arr = self.canonicalise(np.array([row[c] for c in self.columns], dtype=float))
            if not self.violations(arr):
                return arr

    def canonicalise(self, raw) -> np.ndarray:
        """Put the active species in a canonical order (kind, material, shell, size), v0.7.

        A blend is a set of species, so permuting the slots gives the same physical design. Sorting removes
        these equivalent encodings from the data and from decoded proposals."""
        raw = np.asarray(raw, dtype=float).copy()
        row = dict(zip(self.columns, raw))
        n = int(round(row["n_species"]))
        slots = [self._slot(row, k) for k in range(1, n + 1)]
        key = lambda sl: (int(round(sl["kind"])), int(round(sl["material"])), int(round(sl["shell"])),
                          sl["size_nm"], sl["aspect"], sl["f_v"])
        for k, sl in enumerate(sorted(slots, key=key), start=1):
            for f in SLOT_FIELDS:
                raw[self.columns.index(f"s{k}_{f}")] = sl[f]
        return raw

    def violations(self, raw) -> list:
        row = dict(zip(self.columns, np.asarray(raw, dtype=float)))
        out = []
        n = int(round(row["n_species"]))
        if not 1 <= n <= self.n_slots:
            return [f"n_species={row['n_species']} outside [1, {self.n_slots}]"]
        if not 2.0 * (1 - 1e-9) <= row["L_mm"] <= 20.0 * (1 + 1e-9):
            out.append(f"L_mm={row['L_mm']:.4g} outside [2, 20]")
        total = 0.0
        for k in range(1, n + 1):
            s = self._slot(row, k)
            ids = [int(round(s["kind"])), int(round(s["material"])), int(round(s["shell"]))]
            if not (0 <= ids[0] < len(BLEND_KINDS) and 0 <= ids[1] < len(BLEND_MATERIALS)
                    and 0 <= ids[2] < len(BLEND_SHELLS)):
                out.append(f"slot {k}: categorical id out of range")
                continue
            kind, mat, shell = BLEND_KINDS[ids[0]], BLEND_MATERIALS[ids[1]], BLEND_SHELLS[ids[2]]
            r = KIND_RULES[kind]
            if mat not in r["materials"]:
                out.append(f"slot {k}: {mat} not allowed for {kind}")
            if r["shell"]:
                if shell == "none" or shell == mat or (mat in DIELECTRICS and shell in DIELECTRICS):
                    out.append(f"slot {k}: invalid core-shell pair {mat}@{shell}")
                if not 2.0 * (1 - 1e-9) <= s["t_shell_nm"] <= 30.0 * (1 + 1e-9):
                    out.append(f"slot {k}: shell thickness outside [2, 30] nm")
            elif shell != "none":
                out.append(f"slot {k}: {kind} cannot have a shell")
            lo, hi = r["size"]
            if not lo * (1 - 1e-9) <= s["size_nm"] <= hi * (1 + 1e-9):
                out.append(f"slot {k}: size {s['size_nm']:.3g} nm outside [{lo}, {hi}] for {kind}")
            alo, ahi = r["aspect"]
            if not alo * (1 - 1e-6) <= s["aspect"] <= ahi * (1 + 1e-6):
                out.append(f"slot {k}: aspect {s['aspect']:.3g} outside [{alo}, {ahi}] for {kind}")
            if kind == "plate" and s["size_nm"] * s["aspect"] < MIN_PLATE_HALF_THICKNESS_NM * (1 - 1e-9):
                out.append(f"slot {k}: plate thinner than {2 * MIN_PLATE_HALF_THICKNESS_NM:g} nm")
            if kind == "rod" and s["size_nm"] / s["aspect"] < MIN_ROD_SEMI_MINOR_NM * (1 - 1e-9):
                out.append(f"slot {k}: rod narrower than {2 * MIN_ROD_SEMI_MINOR_NM:g} nm")
            if not 1.0 * (1 - 1e-9) <= s["sigma_g"] <= 1.4 * (1 + 1e-9):
                out.append(f"slot {k}: sigma_g outside [1, 1.4]")
            if not 1e-8 * (1 - 1e-9) <= s["f_v"] <= 1e-4 * (1 + 1e-9):
                out.append(f"slot {k}: f_v outside [1e-8, 1e-4]")
            total += s["f_v"]
        if total > self.max_total_fv * (1 + 1e-9):
            out.append("total volume fraction above independent-scattering limit")
        return out

    def to_design(self, raw) -> dict:
        row = dict(zip(self.columns, np.asarray(raw, dtype=float)))
        species = []
        for k in range(1, int(round(row["n_species"])) + 1):
            s = self._slot(row, k)
            kind = BLEND_KINDS[int(round(s["kind"]))]
            sp = {"material": BLEND_MATERIALS[int(round(s["material"]))], "f_v": float(s["f_v"]),
                  "sigma_g": float(s["sigma_g"])}
            if kind == "sphere":
                sp["r0_nm"] = float(s["size_nm"])
            elif kind == "coreshell":
                sp.update(r0_nm=float(s["size_nm"]), shell_material=BLEND_SHELLS[int(round(s["shell"]))],
                          t_shell_nm=float(s["t_shell_nm"]))
            elif kind == "rod":
                sp.update(shape="spheroid", r0_nm=float(s["size_nm"]), aspect_ratio=float(s["aspect"]))
            else:  # plate: symmetry semi-axis = half-thickness
                sp.update(shape="spheroid", r0_nm=float(s["size_nm"] * s["aspect"]), aspect_ratio=float(s["aspect"]))
            if s["n_e_cm3"] > 0:
                sp["n_e_cm3"] = float(s["n_e_cm3"])
            species.append(sp)
        return {"species": species, "L_mm": float(row["L_mm"]), "base_fluid": "water"}

    def normalise(self, D) -> np.ndarray:
        D = np.atleast_2d(np.asarray(D, dtype=float))
        N = np.zeros_like(D)
        for j, c in enumerate(self.columns):
            x = D[:, j]
            if c in self.categories:
                N[:, j] = x / (len(self.categories[c]) - 1)
            elif c == "n_species":
                N[:, j] = (x - 1) / max(self.n_slots - 1, 1)
            elif c == "L_mm":
                N[:, j] = (x - 2.0) / 18.0
            elif c.endswith("_f_v"):
                N[:, j] = np.where(x > 0, (np.log10(np.maximum(x, 1e-30)) + 8) / 4, 0.0)
            elif c.endswith("_n_e_cm3"):
                N[:, j] = np.where(x > 0, (np.log10(np.maximum(x, 1)) - 20) / 2.5, 0.0)
            elif c.endswith(("_size_nm", "_aspect")):
                lo, hi = self.bounds[c]
                N[:, j] = np.log(np.maximum(x, lo) / lo) / np.log(hi / lo)
            else:
                lo, hi = self.bounds[c]
                N[:, j] = (x - lo) / (hi - lo)
        return N

    def denormalise(self, N) -> np.ndarray:
        N = np.atleast_2d(np.asarray(N, dtype=float))
        D = np.zeros_like(N)
        for j, c in enumerate(self.columns):
            x = N[:, j]
            if c in self.categories:
                k = len(self.categories[c]) - 1
                D[:, j] = np.clip(np.round(x * k), 0, k)
            elif c == "n_species":
                D[:, j] = np.clip(np.round(1 + x * (self.n_slots - 1)), 1, self.n_slots)
            elif c == "L_mm":
                D[:, j] = 2.0 + x * 18.0
            elif c.endswith("_f_v"):
                D[:, j] = np.where(x > 0, 10 ** (x * 4 - 8), 0.0)
            elif c.endswith("_n_e_cm3"):
                D[:, j] = np.where(x > 0, 10 ** (x * 2.5 + 20), 0.0)
            elif c.endswith(("_size_nm", "_aspect")):
                lo, hi = self.bounds[c]
                D[:, j] = lo * (hi / lo) ** x
            else:
                lo, hi = self.bounds[c]
                D[:, j] = lo + x * (hi - lo)
        return D


FAMILIES["F4"] = BlendSpec()


def get(name: str):
    if name not in FAMILIES:
        raise KeyError(f"family {name!r} not implemented; available: {list(FAMILIES)} "
                       "(F5 and F6 are planned)")
    return FAMILIES[name]


def total_f_v(design: dict) -> float:
    return float(sum(sp.get("f_v", 0.0) for sp in design["species"]))


# v0.7: smallest physical dimension of a design, and the idealised-design flag
IDEALISED_FEATURE_NM = 5.0


def min_feature_nm(design: dict) -> float:
    """Smallest semi-axis, radius or shell thickness (nm) over the species of a design dict."""
    from .particle.gans import semi_axes
    out = np.inf
    for s in design["species"]:
        r = float(s["r0_nm"])
        if s.get("shape") == "spheroid":
            out = min(out, float(np.min(semi_axes(r, float(s["aspect_ratio"])))))
        else:
            out = min(out, r)
        if s.get("t_shell_nm") is not None:
            out = min(out, float(s["t_shell_nm"]))
    return float(out)
