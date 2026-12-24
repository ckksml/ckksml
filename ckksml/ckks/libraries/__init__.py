"""The CKKS libraries ckksml runs on, and how one is chosen.

=========  ===================  ==================================================================================
name       pip package          notes
=========  ===================  ==================================================================================
openfhe    ckksml-openfhe       the default; every model, every parameter, rings up to 2^17
           (or openfhe)
seal       seal-python          Microsoft SEAL; Linux, macOS and Windows wheels; rings up to 2^15 (about 20
                                levels), 128/192/256-bit classical security, no sparse packing in the library
=========  ===================  ==================================================================================

A model uses ``CKKSParams(backend=...)`` when it is set. Otherwise the ``CKKSML_BACKEND`` environment variable, and
otherwise the first library of ``PREFERENCE`` that is installed.
"""

from __future__ import annotations

import importlib
import importlib.util
import os

from .base import CKKSLibrary, LibraryContext

#: name -> (module, class, module that must be importable)
_REGISTRY = {
    "openfhe": ("ckksml.ckks.libraries.openfhe", "OpenFHELibrary", ("ckksml_openfhe", "openfhe")),
    "seal": ("ckksml.ckks.libraries.seal", "SEALLibrary", ("seal",)),
}

#: order in which an installed library is picked when none is named
PREFERENCE = ("openfhe", "seal")

BACKENDS = tuple(_REGISTRY)

_INSTANCES: dict[str, CKKSLibrary] = {}


def _installed(name: str) -> bool:
    return any(importlib.util.find_spec(m) is not None for m in _REGISTRY[name][2])


def available_backends() -> list[str]:
    """Names of the libraries whose Python package is installed (it may still fail to load)."""
    return [name for name in BACKENDS if _installed(name)]


def default_backend() -> str:
    """The library used when ``CKKSParams.backend`` is not set."""
    env = os.environ.get("CKKSML_BACKEND")
    if env:
        if env not in _REGISTRY:
            raise ValueError(f"CKKSML_BACKEND={env!r} is not a ckksml backend; choose one of {list(BACKENDS)}")
        return env
    for name in PREFERENCE:
        if _installed(name):
            return name
    raise ImportError("ckksml found no CKKS library. Install one: pip install ckksml-openfhe (Linux, macOS, "
                      "Windows) or pip install seal-python (Linux, macOS, Windows). "
                      "See https://github.com/ckksml/ckksml#platforms.")


def get_library(name: str | None = None) -> CKKSLibrary:
    """The library called ``name`` (the default one when None), loaded."""
    name = name or default_backend()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown CKKS backend {name!r}; choose one of {list(BACKENDS)}")
    lib = _INSTANCES.get(name)
    if lib is None:
        module, cls, _ = _REGISTRY[name]
        lib = getattr(importlib.import_module(module), cls)()
        lib.load()
        _INSTANCES[name] = lib
    return lib


__all__ = ["BACKENDS", "PREFERENCE", "CKKSLibrary", "LibraryContext", "available_backends", "default_backend",
           "get_library"]
