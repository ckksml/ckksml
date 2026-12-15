"""CKKS core: parameters, context, polynomial approximations and execution backends."""

from .approx import DEPTH_OPTIMAL_DEGREES, ChebyshevApprox, SignApprox, depth_table
from .backend import DepthTracker, NumpyBackend, OpenFHEBackend
from .context import CKKSContext, select_scale
from .params import CKKSParams

__all__ = [
    "CKKSParams", "CKKSContext", "select_scale", "ChebyshevApprox", "SignApprox", "DEPTH_OPTIMAL_DEGREES",
    "depth_table", "NumpyBackend", "OpenFHEBackend", "DepthTracker",
]
