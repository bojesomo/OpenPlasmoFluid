"""Differentiable forward model in PyTorch (optional; needs `pip install torch`).

Stages 1, 2 and 4 are exact ports of the NumPy model (Mie and BHCOAT series, Kuwata
spheroids, size-dependent damping, Drude carriers, log-normal quadrature, AM1.5G band
integrals), so gradients with respect to every continuous design parameter come from
autodiff. Stage 3 (adding-doubling, not differentiable in iadpython) is replaced by a
pointwise network (log tau, omega, g) -> (diffuse T, R) trained on adding-doubling labels;
the ballistic part exp(-tau) stays exact. See openplasmofluid.diff.forward_torch.
"""
from .forward_torch import DiffForward, TransportNet, train_transport_net  # noqa: F401
