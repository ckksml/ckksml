"""CKKS core: parameters, context, polynomial approximations, execution backends and CKKS libraries."""

from .approx import DEPTH_OPTIMAL_DEGREES, ChebyshevApprox, SignApprox, depth_table
from .backend import DepthTracker, NumpyBackend
from .context import CKKSContext, select_scale
from .libraries import available_backends, default_backend, get_library
from .params import CKKSParams

__all__ = [
    "CKKSParams", "CKKSContext", "select_scale", "ChebyshevApprox", "SignApprox", "DEPTH_OPTIMAL_DEGREES",
    "depth_table", "NumpyBackend", "DepthTracker", "available_backends", "default_backend", "get_library",
]


def __getattr__(name):
    if name == "OpenFHEBackend":       # importing it loads OpenFHE
        from .libraries.openfhe import OpenFHEBackend

        return OpenFHEBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
