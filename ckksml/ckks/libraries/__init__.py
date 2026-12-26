"""The CKKS libraries ckksml runs on, and how one is chosen.

=========  ===================  ==================================================================================
name       pip package          notes
=========  ===================  ==================================================================================
openfhe    openfhe              the default; every model, every parameter, rings up to 2^17
           (or openfhe)
seal       seal-python          Microsoft SEAL; Linux, macOS and Windows wheels; rings up to 2^15 (about 20
                                levels), 128/192/256-bit classical security, no sparse packing in the library
lattigo    ckksml-lattigo       Tune Insight's Lattigo (Go) through a C bridge; rings up to 2^17 with several
                                special primes, 128/192/256-bit classical security
=========  ===================  ==================================================================================

A model uses ``CKKSParams(backend=...)`` when it is set, otherwise the ``CKKSML_BACKEND`` environment variable.
Otherwise ``compile`` tries the installed libraries in the order of ``PREFERENCE`` and keeps the first that can run
the model; ``default_backend()`` is the first installed one.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import platform

from .base import CKKSLibrary, LibraryContext

#: name -> (module, class, modules of which one must be importable, environment variable that also counts)
_REGISTRY = {
    "openfhe": ("ckksml.ckks.libraries.openfhe", "OpenFHELibrary", ("ckksml_openfhe", "openfhe"), None),
    "seal": ("ckksml.ckks.libraries.seal", "SEALLibrary", ("ckksml_seal", "seal"), None),
    "lattigo": ("ckksml.ckks.libraries.lattigo", "LattigoLibrary", ("ckksml_lattigo",), "CKKSML_LATTIGO_LIBRARY"),
}

#: compilation and fhe="simulate" without a CKKS library; used when none is installed (see simulation.py)
SIMULATION = "simulation"
_SIMULATION_LIBRARY = ("ckksml.ckks.libraries.simulation", "SimulationLibrary")

#: order in which an installed library is picked when none is named
PREFERENCE = ("openfhe", "lattigo", "seal")

BACKENDS = tuple(_REGISTRY)

_INSTANCES: dict[str, CKKSLibrary] = {}


def _installed(name: str) -> bool:
    _, _, modules, env = _REGISTRY[name]
    return bool(env and os.environ.get(env)) or any(importlib.util.find_spec(m) is not None for m in modules)


def available_backends() -> list[str]:
    """Names of the libraries whose Python package is installed (it may still fail to load)."""
    return [name for name in BACKENDS if _installed(name)]


def default_backend() -> str:
    """``CKKSML_BACKEND``, else the first installed library: the one a model uses when ``CKKSParams.backend`` is
    not set, unless it cannot run that model (``compile`` then tries the next)."""
    env = os.environ.get("CKKSML_BACKEND")
    if env:
        if env not in _REGISTRY and env != SIMULATION:
            raise ValueError(f"CKKSML_BACKEND={env!r} is not a ckksml backend; choose one of {list(BACKENDS)}")
        return env
    for name in PREFERENCE:
        if _installed(name):
            return name
    raise ImportError(no_library_message())


def no_library_message() -> str:
    """What to install when no CKKS library is."""
    return (f"ckksml found no CKKS library on this system ({platform.system()} {platform.machine()}, Python "
            f"{platform.python_version()}). Install one of them: pip install seal-python (Linux x86-64, macOS on "
            "Apple silicon, Windows); the Lattigo backend, built from source with Go and a C compiler: "
            'pip install "ckksml-lattigo @ git+https://github.com/ckksml/ckksml#subdirectory=native/lattigo"; '
            "or use the Docker image ghcr.io/ckksml/ckksml, which has OpenFHE. "
            "See https://github.com/ckksml/ckksml#platforms.")


def get_library(name: str | None = None) -> CKKSLibrary:
    """The library called ``name`` (the default one when None), loaded."""
    name = name or default_backend()
    if name not in _REGISTRY and name != SIMULATION:
        raise ValueError(f"Unknown CKKS backend {name!r}; choose one of {list(BACKENDS)}")
    lib = _INSTANCES.get(name)
    if lib is None:
        module, cls = _SIMULATION_LIBRARY if name == SIMULATION else _REGISTRY[name][:2]
        lib = getattr(importlib.import_module(module), cls)()
        lib.load()
        _INSTANCES[name] = lib
    return lib


__all__ = ["BACKENDS", "PREFERENCE", "SIMULATION", "CKKSLibrary", "LibraryContext", "available_backends",
           "default_backend", "get_library", "no_library_message"]
