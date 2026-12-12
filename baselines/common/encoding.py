"""Encode raw designs as model inputs, and decode model outputs back to valid raw designs.

Encoding: one-hot block per categorical column (F4's n_species too), and the family's
[0, 1] normalisation for every continuous column. Decoding takes the argmax of each
block, clips continuous values to [0, 1], denormalises, then REPAIRS the design so it
satisfies the family's hard constraints (allowed materials, shell pairs, size ranges,
carrier-density ranges, total-loading limit or a task budget).
"""
from __future__ import annotations

import numpy as np

from openplasmofluid import design_space as ds
from openplasmofluid.materials import DIELECTRICS, DRUDE_PARAMS

LN10 = np.log(10.0)


class Encoder:
    def __init__(self, spec):
        self.spec = spec
        self.blend = isinstance(spec, ds.BlendSpec)
        self.blocks = []          # (column index, start, size) for categorical columns
        self.cont = []            # (column index, position) for continuous columns
        pos = 0
        for j, c in enumerate(spec.columns):
            k = self._n_categories(c)
            if k:
                self.blocks.append((j, pos, k))
                pos += k
            else:
                self.cont.append((j, pos))
                pos += 1
        self.dim = pos
        self.fv_pos = [p for j, p in self.cont if spec.columns[j] in ("f_v",) or spec.columns[j].endswith("_f_v")]
        self.nspec_block = next(((s, k) for j, s, k in self.blocks if spec.columns[j] == "n_species"), None)

    def _n_categories(self, c):
        if c in self.spec.categories:
            return len(self.spec.categories[c])
        if self.blend and c == "n_species":
            return self.spec.n_slots
        return 0

    # ---------------------------------------------------------------- encode
    def encode(self, D) -> np.ndarray:
        D = np.atleast_2d(np.asarray(D, float))
        N = self.spec.normalise(D)
        X = np.zeros((len(D), self.dim))
        for j, s, k in self.blocks:
            ids = np.round(D[:, j]).astype(int) - (1 if self.spec.columns[j] == "n_species" else 0)
            X[np.arange(len(D)), s + np.clip(ids, 0, k - 1)] = 1.0
        for j, p in self.cont:
            X[:, p] = N[:, j]
        return X

    def block_slices(self):
        return [(s, k) for _, s, k in self.blocks]

    def cont_positions(self):
        return [p for _, p in self.cont]

    # ---------------------------------------------------------------- decode
    def decode(self, X, budget=None) -> tuple[np.ndarray, np.ndarray]:
        """Encoded (soft) rows -> (raw designs, valid mask). budget caps total volume fraction."""
        X = np.atleast_2d(np.asarray(X, float))
        N = np.zeros((len(X), len(self.spec.columns)))
        probs = {}
        for j, s, k in self.blocks:
            blk = X[:, s:s + k]
            probs[j] = blk
            ids = np.argmax(blk, axis=1)
            if self.spec.columns[j] == "n_species":
                N[:, j] = ids / max(k - 1, 1)
            else:
                N[:, j] = ids / max(k - 1, 1)
        for j, p in self.cont:
            N[:, j] = np.clip(X[:, p], 0.0, 1.0)
        D = self.spec.denormalise(N)
        cap = min(budget, self.spec.max_total_fv) if budget is not None else self.spec.max_total_fv
        out, ok = [], []
        for i in range(len(D)):
            r = self._repair_blend(D[i], {j: probs[j][i] for j in probs}, cap) if self.blend \
                else self._repair_single(D[i], {j: probs[j][i] for j in probs}, cap)
            out.append(r)
            ok.append(not self.spec.violations(r))
        return np.array(out), np.array(ok)

    def _repair_single(self, raw, probs, cap):
        spec, cols = self.spec, self.spec.columns
        row = dict(zip(cols, raw))
        for c, (lo, hi) in spec.bounds.items():
            row[c] = float(np.clip(row[c], lo, hi))
        if "core" in row:                                       # F2: fix invalid core@shell pairs
            core = spec.categories["core"][int(row["core"])]
            jsh = cols.index("shell")
            order = np.argsort(-probs[jsh]) if jsh in probs else range(len(spec.categories["shell"]))
            for sid in order:
                sh = spec.categories["shell"][int(sid)]
                if sh != core and not (core in DIELECTRICS and sh in DIELECTRICS):
                    row["shell"] = int(sid)
                    break
        if "plate_radius_nm" in row and row["plate_radius_nm"] * row["aspect_ratio"] < ds.MIN_PLATE_HALF_THICKNESS_NM:
            row["aspect_ratio"] = min(spec.bounds["aspect_ratio"][1],
                                      ds.MIN_PLATE_HALF_THICKNESS_NM / row["plate_radius_nm"] * 1.0001)
        if "a_nm" in row and row["a_nm"] / row["aspect_ratio"] < ds.MIN_ROD_SEMI_MINOR_NM:
            row["aspect_ratio"] = max(spec.bounds["aspect_ratio"][0],
                                      row["a_nm"] / ds.MIN_ROD_SEMI_MINOR_NM / 1.0001)
        mat = None
        for c in ("material", "core"):
            if c in row:
                mat = spec.categories[c][int(row[c])]
        if "n_e_cm3" in row:
            row["n_e_cm3"] = self._fix_ne(mat, row["n_e_cm3"])
        if "f_v" in row:
            row["f_v"] = float(min(row["f_v"], cap))
        return np.array([row[c] for c in cols], float)

    @staticmethod
    def _fix_ne(mat, ne):
        if mat not in DRUDE_PARAMS:
            return 0.0
        lo, hi = DRUDE_PARAMS[mat]["n_e_range"]
        if not ne or ne <= 0:
            return float(np.sqrt(lo * hi))
        return float(np.clip(ne, lo, hi))

    def _repair_blend(self, raw, probs, cap):
        spec, cols = self.spec, self.spec.columns
        row = dict(zip(cols, raw))
        n = int(np.clip(round(row["n_species"]), 1, spec.n_slots))
        row["n_species"] = n
        row["L_mm"] = float(np.clip(row["L_mm"], 2.0, 20.0))
        total = 0.0
        for k in range(1, spec.n_slots + 1):
            g = lambda f: f"s{k}_{f}"
            if k > n:
                for f, v in spec._inactive().items():
                    row[g(f)] = v
                continue
            kind = ds.BLEND_KINDS[int(row[g("kind")])]
            rules = ds.KIND_RULES[kind]
            jm = cols.index(g("material"))
            order = np.argsort(-probs[jm]) if jm in probs else range(len(ds.BLEND_MATERIALS))
            mat = next(ds.BLEND_MATERIALS[int(i)] for i in order if ds.BLEND_MATERIALS[int(i)] in rules["materials"])
            row[g("material")] = ds.BLEND_MATERIALS.index(mat)
            if rules["shell"]:
                jsh = cols.index(g("shell"))
                order = np.argsort(-probs[jsh]) if jsh in probs else range(len(ds.BLEND_SHELLS))
                sh = next(ds.BLEND_SHELLS[int(i)] for i in order
                          if ds.BLEND_SHELLS[int(i)] != "none" and ds.BLEND_SHELLS[int(i)] != mat
                          and not (mat in DIELECTRICS and ds.BLEND_SHELLS[int(i)] in DIELECTRICS))
                row[g("shell")] = ds.BLEND_SHELLS.index(sh)
                row[g("t_shell_nm")] = float(np.clip(row[g("t_shell_nm")], 2.0, 30.0))
            else:
                row[g("shell")] = 0
                row[g("t_shell_nm")] = 0.0
            lo, hi = rules["size"]
            row[g("size_nm")] = float(np.clip(row[g("size_nm")], lo, hi))
            alo, ahi = rules["aspect"]
            row[g("aspect")] = float(np.clip(row[g("aspect")], alo, ahi))
            if kind == "plate" and row[g("size_nm")] * row[g("aspect")] < ds.MIN_PLATE_HALF_THICKNESS_NM:
                row[g("aspect")] = min(ahi, ds.MIN_PLATE_HALF_THICKNESS_NM / row[g("size_nm")] * 1.0001)
            if kind == "rod" and row[g("size_nm")] / row[g("aspect")] < ds.MIN_ROD_SEMI_MINOR_NM:
                row[g("aspect")] = max(alo, row[g("size_nm")] / ds.MIN_ROD_SEMI_MINOR_NM / 1.0001)
            row[g("sigma_g")] = float(np.clip(row[g("sigma_g")], 1.0, 1.4)) if rules["sigma"] else 1.0
            row[g("f_v")] = float(np.clip(row[g("f_v")], 1e-8, 1e-4))
            row[g("n_e_cm3")] = self._fix_ne(mat, row[g("n_e_cm3")])
            total += row[g("f_v")]
        if total > cap:                                         # scale loadings down to the cap
            names = [f"s{k}_f_v" for k in range(1, n + 1)]
            f = np.array([row[x] for x in names])
            target = cap * (1 - 1e-6)
            floor = np.zeros(n, bool)
            for _ in range(n):                                  # slots that would drop below 1e-8 stay at 1e-8
                free = target - 1e-8 * floor.sum()
                scaled = np.where(floor, 1e-8, f * free / f[~floor].sum())
                new_floor = floor | (scaled < 1e-8)
                if (new_floor == floor).all():
                    break
                floor = new_floor
            for x, v in zip(names, np.maximum(scaled, 1e-8)):
                row[x] = float(v)
        return self.spec.canonicalise(np.array([row[c] for c in cols], float))

    # ------------------------------------------------- loading (for budgets)
    def total_fv_and_grad(self, X):
        """Differentiable total volume fraction of soft encoded rows, and its gradient wrt X."""
        X = np.atleast_2d(X)
        G = np.zeros_like(X)
        if not self.blend:
            p = self.fv_pos[0]
            f = 10 ** (4 * np.clip(X[:, p], 0, 1) - 8)
            G[:, p] = f * 4 * LN10
            return f, G
        s0, k = self.nspec_block
        q = X[:, s0:s0 + k]                                    # rows of a softmax block sum to 1
        pact = np.cumsum(q[:, ::-1], axis=1)[:, ::-1]           # P(n_species >= slot)
        tot = np.zeros(len(X))
        fs = []
        for slot, p in enumerate(self.fv_pos):
            f = 10 ** (4 * np.clip(X[:, p], 0, 1) - 8)
            fs.append(f)
            tot += pact[:, slot] * f
            G[:, p] = pact[:, slot] * f * 4 * LN10
        for nidx in range(k):                                   # d total / d q_n = sum_{slot<=n} f_slot
            G[:, s0 + nidx] = sum(fs[s] for s in range(nidx + 1))
        return tot, G
