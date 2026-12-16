"""Differentiable forward model F(design) in PyTorch.

    T_hem, metrics = DiffForward(spec, metric_keys, n_nodes)(raw_design, u)

raw_design fixes the categorical choices (materials, shell, shape, number of species); u
holds the design's continuous parameters in the family's [0, 1] normalisation (the same
columns, in the same order, as baselines.common.encoding.Encoder.cont_positions()).
Everything from u to the metrics is differentiable:

  stage 1  Mie / BHCOAT series (mie_torch), Kuwata spheroids, size-dependent damping of
           noble metals, Drude carriers (n_e and radius enter wp and gamma)
  stage 2  log-normal Gauss-Hermite quadrature, bulk coefficients, water absorption
  stage 3  ballistic exp(-tau) exact + TransportNet for the rest of (T_hem, R), a
           pointwise network trained on adding-doubling labels (or transport="exact":
           iadpython, not differentiable, for validation; transport="ad": the exact
           batched torch port of adding-doubling, differentiable and slower)
  stage 4  AM1.5G band integrals as fixed linear functionals of the 221-point spectra

Stages 1, 2 and 4 agree with the NumPy reference to ~1e-7; with the TransportNet the
spectra agree to ~1e-3 (see tests/test_diff.py).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .. import design_space as ds
from ..grid import E_CHARGE, EPS0, HBAR, M_E, N_A, WAVELENGTH_NM, C, H, ev_to_rad_s, omega_from_nm
from ..materials import DIELECTRICS, DRUDE_PARAMS, absorption_coefficient_per_m, water_index
from ..materials.size_correction import METAL_FREE_ELECTRON
from ..materials.tabulated import tabulated_index
from ..particle.gans import damping_radius
from ..solar import solar_spectrum
from . import mie_torch

F64, C128 = torch.float64, torch.complex128
WL = torch.tensor(WAVELENGTH_NM, dtype=F64)
OMEGA = torch.tensor(omega_from_nm(WAVELENGTH_NM), dtype=F64)
N_WATER = water_index(WAVELENGTH_NM)
N_HOST = torch.tensor(N_WATER.real, dtype=F64)
KA_WATER = torch.tensor(absorption_coefficient_per_m(N_WATER, WAVELENGTH_NM), dtype=F64)
N_SLAB = float(np.mean(N_WATER.real))


# ===================================================================== stage 1
def _tab(name):
    return torch.tensor(tabulated_index(name, WAVELENGTH_NM).astype(complex), dtype=C128)


_TAB = {}


def material_index(name, radius_nm, n_e_cm3=None):
    """Complex index m = n + ik on the grid; radius_nm and n_e_cm3 may be tensors."""
    if name not in _TAB and name not in DRUDE_PARAMS:
        _TAB[name] = _tab(name)
    if name in METAL_FREE_ELECTRON:
        wp_ev, gb_ev, vf = METAL_FREE_ELECTRON[name]
        wp, gb = float(ev_to_rad_s(wp_ev)), float(ev_to_rad_s(gb_ev))
        gr = gb + vf / (radius_nm * 1e-9)
        om = OMEGA.to(C128)
        eps = _TAB[name] ** 2 + wp ** 2 / (om ** 2 + 1j * gb * om) - wp ** 2 / (om ** 2 + 1j * gr * om)
        return torch.sqrt(eps)
    if name in DRUDE_PARAMS:
        p = DRUDE_PARAMS[name]
        n_e = (n_e_cm3 if n_e_cm3 is not None else p["n_e"]) * 1e6
        m_star = p["m_eff"] * M_E
        wp2 = n_e * E_CHARGE ** 2 / (EPS0 * m_star)
        vf = HBAR * (3 * np.pi ** 2 * n_e) ** (1.0 / 3.0) / m_star
        gamma = float(ev_to_rad_s(p["gamma_ev"])) + vf / (radius_nm * 1e-9)
        om = OMEGA.to(C128)
        return torch.sqrt(p["eps_inf"] - wp2 / (om ** 2 + 1j * gamma * om))
    return _TAB[name]


# ===================================================================== stage 2
def _nodes(r0, sigma_g, n_nodes):
    if float(torch.as_tensor(sigma_g).detach()) <= 1.0 + 1e-9:
        return r0.reshape(1), torch.ones(1, dtype=F64)
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = torch.tensor(w / w.sum(), dtype=F64)
    return r0 * torch.exp(torch.log(sigma_g) * torch.tensor(x, dtype=F64)), w


def species_cross_sections(sp, n_nodes):
    """sp: dict with str categoricals and tensor/float continuous values (see _species)."""
    r, w = _nodes(sp["r0_nm"], sp["sigma_g"], n_nodes)
    nw = len(WL)
    if sp["shape"] == "spheroid":
        ca = cs = 0.0
        vol = 0.0
        for ri, wi in zip(r, w):
            b = ri / sp["aspect_ratio"]
            m = material_index(sp["material"], damping_radius(torch.as_tensor(ri, dtype=F64), torch.as_tensor(b, dtype=F64), torch), sp.get("n_e_cm3"))
            a, s, _ = mie_torch.spheroid(m, N_HOST, ri, sp["aspect_ratio"], WL)
            ca, cs = ca + wi * a, cs + wi * s
            vol = vol + wi * 4.0 / 3.0 * np.pi * (ri * 1e-9) * (b * 1e-9) ** 2
        return ca, cs, torch.zeros(nw, dtype=F64), vol
    k = 2 * np.pi * N_HOST / WL                                   # (nw,)
    nn = len(r)
    mats = [material_index(sp["material"], ri, sp.get("n_e_cm3")) for ri in r]
    if sp.get("shell_material") is None:
        m = torch.cat([mi / N_HOST for mi in mats])
        x = (k[None, :] * r[:, None]).reshape(-1)
        qe, qs, g = mie_torch.sphere(m, x)
        r_out = r
    else:
        t = sp["t_shell_nm"]
        m_s = material_index(sp["shell_material"], torch.clamp(torch.as_tensor(t, dtype=F64), min=0.5), sp.get("n_e_cm3"))
        m1 = torch.cat([mi / N_HOST for mi in mats])
        m2 = (m_s / N_HOST).repeat(nn)
        r_out = r + t
        x = (k[None, :] * r[:, None]).reshape(-1)
        y = (k[None, :] * r_out[:, None]).reshape(-1)
        qe, qs, g = mie_torch.core_shell(m1, m2, x, y)
    area = (np.pi * (r_out * 1e-9) ** 2)[:, None]
    qe, qs, g = qe.reshape(nn, nw), qs.reshape(nn, nw), g.reshape(nn, nw)
    ca = (w[:, None] * (qe - qs).clamp_min(0.0) * area).sum(0)
    cs = (w[:, None] * qs * area).sum(0)
    csg = (w[:, None] * qs * area * g).sum(0)
    vol = (w * 4.0 / 3.0 * np.pi * (r_out * 1e-9) ** 3).sum()
    return ca, cs, csg, vol


def bulk_optics(species, n_nodes):
    total_fv = sum(sp["f_v"] for sp in species)
    ka_bf = KA_WATER * (1.0 - total_fv)
    ka_p = torch.zeros(len(WL), dtype=F64)
    ks = torch.zeros_like(ka_p)
    ksg = torch.zeros_like(ka_p)
    for sp in species:
        ca, cs, csg, vol = species_cross_sections(sp, n_nodes)
        N = sp["f_v"] / vol
        ka_p, ks, ksg = ka_p + N * ca, ks + N * cs, ksg + N * csg
    g = torch.where(ks > 0, ksg / ks.clamp_min(1e-300), torch.zeros_like(ks))
    return ka_bf + ka_p, ks, g, ka_p, total_fv


# ===================================================================== stage 3
class TransportNet(torch.nn.Module):
    """(tau, omega, g) -> (T_hem - exp(-tau), R) for the glass-walled water slab."""

    LT = (-4.0, 4.5)                     # log10(tau) range covered by training

    def __init__(self, hidden=(128, 128, 128)):
        super().__init__()
        sizes = [3, *hidden, 2]
        layers = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            layers.append(torch.nn.Linear(a, b))
            if i < len(sizes) - 2:
                layers.append(torch.nn.SiLU())
        self.net = torch.nn.Sequential(*layers).to(F64)

    @classmethod
    def features(cls, tau, om, g):
        lt = torch.log10(tau.clamp(10 ** cls.LT[0], 10 ** cls.LT[1]))
        return torch.stack([(lt - cls.LT[0]) / (cls.LT[1] - cls.LT[0]) * 2 - 1, om * 2 - 1, g], -1)

    def forward(self, tau, om, g):
        y = self.net(self.features(tau, om, g))
        ball = torch.exp(-tau.clamp(max=50.0))
        T = (ball + y[..., 0]).clamp(0.0, 1.0)
        R = y[..., 1].clamp(0.0, 1.0)
        return T, torch.minimum(R, 1.0 - T)


def _label(tau, om, g, n_slab=N_SLAB, n_wall=1.5):
    """Adding-doubling labels via the exact batched port (identical to iadpython to ~1e-13, much faster)."""
    from ..transport.ad_torch import transmit
    return transmit(tau, om, g, n_slab=n_slab, n_wall=n_wall)


def train_transport_net(n_points=120_000, epochs=400, seed=0, cache_dir="~/.cache/openplasmofluid",
                        extra=None, verbose=False):
    """Fit (or load from cache) the TransportNet on adding-doubling labels.
    extra: optional (tau, omega, g) arrays to add (e.g. optics of training designs)."""
    from ..transport import QUAD_PTS
    # v0.7: the key includes the adding-doubling quadrature, so labels from another solver setting are never reused
    key = hashlib.sha1(f"v2-q{QUAD_PTS}-{n_points}-{epochs}-{seed}-{N_SLAB:.6f}-{extra is not None}".encode()).hexdigest()[:12]
    path = Path(cache_dir).expanduser() / f"transport_net_{key}.pt"
    net = TransportNet()
    timing = path.with_suffix(".json")              # v0.7.1: one-off training cost, kept next to the weights
    if path.exists():
        net.load_state_dict(torch.load(path))
        net.eval()
        TRANSPORT_NET_INFO.update(path=str(path), sha256=_sha256(path), quad_pts=QUAD_PTS)
        if timing.exists():
            TRANSPORT_NET_INFO.update(json.loads(timing.read_text()))
        return net
    import time as _time
    t_start = _time.time()
    rng = np.random.default_rng(seed)
    lt = rng.uniform(*TransportNet.LT, n_points)
    tau = 10 ** lt
    om = np.concatenate([rng.random(n_points // 2), 1 - rng.random(n_points - n_points // 2) ** 3])  # dense near 1
    g = rng.uniform(-0.3, 0.95, n_points)
    if extra is not None:
        tau, om, g = (np.concatenate([a, b]) for a, b in zip((tau, om, g), extra))
    T, R = _label(tau, om, g)
    label_seconds = _time.time() - t_start
    X = [torch.tensor(v, dtype=F64) for v in (tau, om, g)]
    Y = torch.stack([torch.tensor(T - np.exp(-np.minimum(tau, 50)), dtype=F64), torch.tensor(R, dtype=F64)], 1)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(tau)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, 2048):
            j = perm[s:s + 2048]
            pred = net.net(TransportNet.features(X[0][j], X[1][j], X[2][j]))
            loss = ((pred - Y[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if verbose and ep % 50 == 0:
            print(ep, float(loss))
    net.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    rec = {"label_seconds": round(label_seconds, 1), "fit_seconds": round(_time.time() - t_start - label_seconds, 1)}
    timing.write_text(json.dumps(rec))
    TRANSPORT_NET_INFO.update(path=str(path), sha256=_sha256(path), quad_pts=QUAD_PTS, **rec)
    return net


# v0.7: checksum of the TransportNet weights in use (recorded with results;)
TRANSPORT_NET_INFO: dict = {}


def _sha256(path):
    from ..provenance import sha256
    return sha256(path)


# ===================================================================== stage 4
class Metrics:
    """compute_metrics() as fixed linear functionals of the 221-point spectra."""

    def __init__(self, solar="AM1.5G"):
        wl, E = solar_spectrum(solar)
        W = np.stack([np.interp(wl, WAVELENGTH_NM, e) for e in np.eye(len(WAVELENGTH_NM))], 1)  # (n_sol, 221)
        photons = E * wl * 1e-9 / (H * C)
        self._wl, self._W, self._E, self._P = wl, W, E, photons

    def _trapz_w(self, lo, hi):
        wl = self._wl
        sel = np.where((wl >= lo) & (wl <= hi))[0]
        w = np.zeros(len(wl))
        dx = np.diff(wl[sel])
        w[sel[:-1]] += dx / 2
        w[sel[1:]] += dx / 2
        return w

    def vec(self, weight, lo, hi):
        """v such that v @ y221 == _band(wl, weight * interp(y), lo, hi)."""
        base = {"P": self._P, "E": self._E}[weight]
        return torch.tensor((self._trapz_w(lo, hi) * base) @ self._W, dtype=F64)

    def const(self, weight, lo, hi):
        base = {"P": self._P, "E": self._E}[weight]
        return float(self._trapz_w(lo, hi) @ base)

    def __call__(self, T, A, Ap):
        v, c = self.vec, self.const
        par_out = v("P", 400, 700) @ T
        out = {
            "T_PAR": par_out / c("P", 400, 700),
            "PPFD_umol": par_out / N_A * 1e6,
            "T_ePAR": (v("P", 400, 750) @ T) / c("P", 400, 750),
            "T_FR": (v("P", 700, 750) @ T) / c("P", 700, 750),
            "blue_frac": (v("P", 400, 500) @ T) / par_out,
            "green_frac": (v("P", 500, 600) @ T) / par_out,
            "red_frac": (v("P", 600, 700) @ T) / par_out,
            "R_FR": (v("P", 655, 665) @ T) / (v("P", 725, 735) @ T),
            "T_UVA": (v("E", 300, 400) @ T) / c("E", 300, 400),
            "T_NIR": (v("E", 700, 2500) @ T) / c("E", 700, 2500),
            "T_solar": (v("E", 300, 2500) @ T) / c("E", 300, 2500),
            "absorbed_W": v("E", 300, 2500) @ A,
            "absorbed_particles_W": v("E", 300, 2500) @ Ap,
            "transmitted_W": v("E", 300, 2500) @ T,
            "absorbed_particles_PAR_W": v("E", 400, 700) @ Ap,
            "absorbed_particles_FR_W": v("E", 700, 750) @ Ap,
            "absorbed_particles_NIR_W": v("E", 750, 1350) @ Ap,
            "absorbed_particles_IR_W": v("E", 1350, 2500) @ Ap,
        }
        out["absorbed_fluid_W"] = out["absorbed_W"] - out["absorbed_particles_W"]
        out["selectivity"] = out["T_PAR"] / out["T_solar"].clamp_min(1e-12)
        return out


# ============================================================ design mapping
def _denorm(spec, col, x):
    """Torch version of spec.denormalise for one continuous column."""
    if isinstance(spec, ds.BlendSpec):
        if col == "L_mm":
            return 2.0 + x * 18.0
        if col.endswith("_f_v"):
            return 10 ** (x * 4 - 8)
        if col.endswith("_n_e_cm3"):
            return 10 ** (x * 2.5 + 20)
        lo, hi = spec.bounds[col]
        if col.endswith(("_size_nm", "_aspect")):
            return lo * (hi / lo) ** x
        return lo + x * (hi - lo)
    if col == "n_e_cm3":
        return 10 ** (x * 2.5 + 20)
    lo, hi = spec.bounds[col]
    return lo * (hi / lo) ** x if col in ds.LOG_COLS else lo + x * (hi - lo)


def _species(spec, raw, vals):
    """spec.to_design() with continuous values taken from the tensors in vals."""
    d = spec.to_design(raw)                       # categorical structure from the raw row
    out = []
    if isinstance(spec, ds.BlendSpec):
        for k, sp in enumerate(d["species"], start=1):
            kind = ds.BLEND_KINDS[int(round(raw[spec.columns.index(f"s{k}_kind")]))]
            s = {"material": sp["material"], "shape": "sphere", "shell_material": None,
                 "f_v": vals[f"s{k}_f_v"], "sigma_g": vals[f"s{k}_sigma_g"], "aspect_ratio": 1.0}
            size, asp = vals[f"s{k}_size_nm"], vals[f"s{k}_aspect"]
            if kind in ("sphere", "coreshell"):
                s["r0_nm"] = size
            if kind == "coreshell":
                s.update(shell_material=sp["shell_material"], t_shell_nm=vals[f"s{k}_t_shell_nm"])
            if kind == "rod":
                s.update(shape="spheroid", r0_nm=size, aspect_ratio=asp)
            if kind == "plate":
                s.update(shape="spheroid", r0_nm=size * asp, aspect_ratio=asp)
            if sp.get("n_e_cm3"):
                s["n_e_cm3"] = vals[f"s{k}_n_e_cm3"]
            out.append(s)
        return out, vals["L_mm"]
    sp = d["species"][0]
    s = {"material": sp["material"], "shape": sp.get("shape", "sphere"),
         "shell_material": sp.get("shell_material"), "sigma_g": torch.tensor(sp.get("sigma_g", 1.0), dtype=F64),
         "aspect_ratio": vals.get("aspect_ratio", 1.0), "f_v": vals["f_v"]}
    for c in ("r0_nm", "r_core_nm", "a_nm"):
        if c in vals:
            s["r0_nm"] = vals[c]
    if "sigma_g" in vals:
        s["sigma_g"] = vals["sigma_g"]
    if "t_shell_nm" in vals:
        s["t_shell_nm"] = vals["t_shell_nm"]
    if "plate_radius_nm" in vals:
        s["r0_nm"] = vals["plate_radius_nm"] * vals["aspect_ratio"]
    if sp.get("n_e_cm3"):
        s["n_e_cm3"] = vals["n_e_cm3"]
    return [s], vals["L_mm"]


class DiffForward:
    def __init__(self, spec, metric_keys, n_nodes=9, solar="AM1.5G", transport="net", transport_net=None):
        from baselines.common.encoding import Encoder   # same continuous ordering as the baselines
        self.spec, self.keys, self.n_nodes = spec, list(metric_keys), n_nodes
        self.enc = Encoder(spec)
        self.cont_cols = [spec.columns[j] for j, _ in self.enc.cont]
        self.metrics = Metrics(solar)
        self.transport = transport
        self.tnet = transport_net if transport in ("exact", "ad") or transport_net is not None else train_transport_net()

    def u_of(self, raw):
        """Continuous parameters of a raw design, normalised (float64 NumPy)."""
        return self.enc.encode(raw)[0, self.enc.cont_positions()]

    def __call__(self, raw, u):
        """raw: NumPy raw design (categoricals); u: tensor of normalised continuous params.
        Returns (T_hem (221,), metrics (len(keys),), total f_v) as tensors."""
        vals = {c: _denorm(self.spec, c, u[i]) for i, c in enumerate(self.cont_cols)}
        species, L = _species(self.spec, np.asarray(raw, float), vals)
        ka, ks, g, ka_p, total_fv = bulk_optics(species, self.n_nodes)
        kext = ka + ks
        tau = kext * L * 1e-3
        om = torch.where(kext > 0, ks / kext.clamp_min(1e-300), torch.zeros_like(kext))
        if self.transport == "ad":                       # exact adding-doubling, differentiable (torch port)
            from ..transport.ad_torch import _transmit_t
            T, R = _transmit_t.__wrapped__(om, tau.clamp(max=1e5), g, N_SLAB, 1.5)
        elif self.transport == "exact":
            from ..transport.adding_doubling import transmit
            Tn, Rn = transmit(tau.detach().numpy(), om.detach().numpy(), g.detach().numpy(), n_slab=N_SLAB,
                              L_mm=float(L))
            T, R = torch.tensor(Tn, dtype=F64), torch.tensor(Rn, dtype=F64)
        else:
            T, R = self.tnet(tau, om, g)
        A = (1.0 - T - R).clamp(0.0, 1.0)
        share = torch.where(ka > 0, ka_p / ka.clamp_min(1e-300), torch.zeros_like(ka))
        m = self.metrics(T, A, A * share)
        return T, torch.stack([torch.as_tensor(m[k], dtype=F64) for k in self.keys]), total_fv
