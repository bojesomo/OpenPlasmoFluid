"""Adding-doubling tier (Prahl et al., Appl. Opt. 32, 559, 1993) via iadpython.

Fluid slab of optical thickness tau, albedo a and HG anisotropy g between two
non-absorbing glass walls (index n_wall) in air; collimated normal incidence.
Returns total (direct + diffuse) transmittance and reflectance.
"""
import numpy as np


def transmit(tau, albedo, g, n_slab=1.33, n_wall=1.5, L_mm=1.0):
    import iadpython as iad
    from . import QUAD_PTS
    s = iad.Sample(a=np.asarray(albedo, float), b=np.asarray(tau, float), g=np.asarray(g, float),
                   d=L_mm, n=n_slab, n_above=n_wall, n_below=n_wall, quad_pts=int(QUAD_PTS))
    UR1, UT1, _, _ = s.rt()
    return np.asarray(UT1, dtype=float), np.asarray(UR1, dtype=float)
