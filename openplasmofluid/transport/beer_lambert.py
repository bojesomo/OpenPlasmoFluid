"""Beer-Lambert tier: ballistic transmittance only, no walls, no scattering gain."""
import numpy as np


def transmit(tau):
    T = np.exp(-np.asarray(tau, dtype=float))
    return T, np.zeros_like(T)
