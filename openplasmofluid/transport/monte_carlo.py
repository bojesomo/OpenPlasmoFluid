"""Monte Carlo photon-transport tier (reference; v0.1 scope).

Plane-parallel slab, index-matched boundaries (no walls, no Fresnel), collimated
normal incidence, Henyey-Greenstein phase function, absorption by weight.
Used to cross-check the adding-doubling tier. Walls and refractive-index
mismatch are planned for v0.2.
"""
import numpy as np


def _hg_cos(g, xi):
    if abs(g) < 1e-6:
        return 2 * xi - 1
    s = (1 - g * g) / (1 - g + 2 * g * xi)
    return (1 + g * g - s * s) / (2 * g)


def transmit_one(tau, albedo, g, n_photons=20000, seed=0):
    """Total transmittance and reflectance for one wavelength."""
    rng = np.random.default_rng(seed)
    z = np.zeros(n_photons)           # optical depth position
    mu = np.ones(n_photons)           # direction cosine
    w = np.ones(n_photons)            # photon weight
    alive = np.ones(n_photons, bool)
    T = R = 0.0
    for _ in range(10000):
        if not alive.any():
            break
        idx = np.where(alive)[0]
        step = -np.log(rng.random(idx.size))
        z[idx] += mu[idx] * step
        out_t = idx[z[idx] >= tau]
        out_r = idx[z[idx] <= 0]
        T += w[out_t].sum()
        R += w[out_r].sum()
        alive[out_t] = False
        alive[out_r] = False
        idx = np.where(alive)[0]
        w[idx] *= albedo
        # scatter
        ct = _hg_cos(g, rng.random(idx.size))
        phi = 2 * np.pi * rng.random(idx.size)
        st = np.sqrt(np.maximum(0, 1 - ct**2))
        m = mu[idx]
        sm = np.sqrt(np.maximum(0, 1 - m**2))
        mu[idx] = m * ct + sm * st * np.cos(phi)
        # Russian roulette for low weights
        low = idx[w[idx] < 1e-4]
        kill = low[rng.random(low.size) > 0.1]
        alive[kill] = False
        keep = np.setdiff1d(low, kill)
        w[keep] *= 10
    return T / n_photons, R / n_photons


def transmit(tau, albedo, g, n_photons=20000, seed=0):
    tau, albedo, g = (np.atleast_1d(np.asarray(x, float)) for x in (tau, albedo, g))
    out = [transmit_one(t, a, gg, n_photons, seed + i) for i, (t, a, gg) in enumerate(zip(tau, albedo, g))]
    T, R = (np.array(x) for x in zip(*out))
    return T, R


# ---------------------------------------------------------------------------------------------------------
# v0.7: Monte Carlo with glass walls (independent check of the adding-doubling tier)
# ---------------------------------------------------------------------------------------------------------
def _fresnel(n1, n2, mu1):
    """Unpolarised Fresnel reflectance from medium n1 to n2 for direction cosine mu1 (> 0) in n1."""
    mu1 = np.clip(mu1, 0.0, 1.0)
    s2 = (n1 / n2) ** 2 * (1 - mu1**2)
    tir = s2 >= 1.0
    mu2 = np.sqrt(np.clip(1 - s2, 0.0, 1.0))
    rs = ((n1 * mu1 - n2 * mu2) / (n1 * mu1 + n2 * mu2 + 1e-300)) ** 2
    rp = ((n1 * mu2 - n2 * mu1) / (n1 * mu2 + n2 * mu1 + 1e-300)) ** 2
    return np.where(tir, 1.0, 0.5 * (rs + rp))


def _slide_reflectance(n_fluid, n_wall, mu_fluid):
    """Incoherent reflectance of a thin non-absorbing glass slide (fluid|glass|air) seen from the fluid."""
    r1 = _fresnel(n_fluid, n_wall, mu_fluid)
    s_glass = (n_fluid / n_wall) ** 2 * (1 - np.clip(mu_fluid, 0, 1) ** 2)
    mu_g = np.sqrt(np.clip(1 - s_glass, 0.0, 1.0))
    r2 = _fresnel(n_wall, 1.0, mu_g)
    return np.where(r1 >= 1.0, 1.0, r1 + (1 - r1) ** 2 * r2 / (1 - r1 * r2 + 1e-300))


def transmit_one_walls(tau, albedo, g, n_slab=1.33, n_wall=1.5, n_photons=40000, seed=0):
    """Total transmittance and reflectance of a scattering slab between glass slides in air, collimated
    normal incidence; same geometry as the adding-doubling tier. Specular reflection of the entrance slide
    and multiple reflections at both boundaries are included."""
    rng = np.random.default_rng(seed)
    Rspec = float(_slide_reflectance(n_slab, n_wall, np.array([1.0]))[0])   # normal incidence: symmetric
    z = np.zeros(n_photons)
    mu = np.ones(n_photons)
    w = np.full(n_photons, 1.0 - Rspec)
    alive = np.ones(n_photons, bool)
    T, R = 0.0, Rspec * n_photons
    for _ in range(100000):
        if not alive.any():
            break
        idx = np.where(alive)[0]
        step = -np.log(rng.random(idx.size))
        znew = z[idx] + mu[idx] * step
        hit_bot = znew >= tau
        hit_top = znew <= 0
        free = ~(hit_bot | hit_top)
        z[idx[free]] = znew[free]
        for hit, plane, sign in ((hit_bot, tau, 1.0), (hit_top, 0.0, -1.0)):
            ii = idx[hit]
            if ii.size == 0:
                continue
            rb = _slide_reflectance(n_slab, n_wall, np.abs(mu[ii]))
            esc = rng.random(ii.size) >= rb
            if sign > 0:
                T += w[ii[esc]].sum()
            else:
                R += w[ii[esc]].sum()
            alive[ii[esc]] = False
            refl = ii[~esc]                       # specular reflection back into the slab
            z[refl] = plane
            mu[refl] = -mu[refl]
        idx = idx[free]
        if idx.size == 0:
            continue
        w[idx] *= albedo
        ct = _hg_cos(g, rng.random(idx.size))
        phi = 2 * np.pi * rng.random(idx.size)
        st = np.sqrt(np.maximum(0, 1 - ct**2))
        m = mu[idx]
        sm = np.sqrt(np.maximum(0, 1 - m**2))
        mu[idx] = np.clip(m * ct + sm * st * np.cos(phi), -1.0, 1.0)
        low = idx[w[idx] < 1e-4]
        kill = low[rng.random(low.size) > 0.1]
        alive[kill] = False
        keep = np.setdiff1d(low, kill)
        w[keep] *= 10
    return T / n_photons, R / n_photons


def transmit_walls(tau, albedo, g, n_slab=1.33, n_wall=1.5, n_photons=40000, seed=0):
    tau, albedo, g = (np.atleast_1d(np.asarray(x, float)) for x in (tau, albedo, g))
    out = [transmit_one_walls(t, a, gg, n_slab, n_wall, n_photons, seed + i)
           for i, (t, a, gg) in enumerate(zip(tau, albedo, g))]
    T, R = (np.array(x) for x in zip(*out))
    return T, R
