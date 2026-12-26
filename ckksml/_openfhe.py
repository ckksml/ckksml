"""Loads OpenFHE once for the whole package, and explains what to do when it cannot be loaded.

Two builds of the OpenFHE Python bindings are accepted. The official ``openfhe`` package, which ckksml depends on,
holds binaries built for Linux x86-64 and CPython 3.12 or 3.13 only; its 3.12 wheel is tagged for any platform, so
pip installs it elsewhere too, and the failure only shows when the binary is loaded. ``ckksml-openfhe`` (module
``ckksml_openfhe``) is the same library in wheels for more systems, and is used when it is installed.
"""

import ctypes
import importlib.util
import os
import platform
import sys

from ._threads import openfhe_threads

_PYPI_BUILD = "Linux x86-64 with CPython 3.12 or 3.13"


def _preload_openmp() -> None:
    """The openfhe wheel ships its OpenMP runtime as ``lib/libgomp.so``, while its libraries ask for
    ``libgomp.so.1``, which is missing on systems without GCC. That file's soname is ``libgomp.so.1``, so loading
    it by path first satisfies the request. A system runtime, when there is one, is left to the loader."""
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL("libgomp.so.1")
        return
    except OSError:
        pass
    spec = importlib.util.find_spec("openfhe")
    for folder in (spec.submodule_search_locations or []) if spec else []:
        for name in ("libgomp.so.1", "libgomp.so"):
            path = os.path.join(folder, "lib", name)
            if os.path.exists(path):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                    return
                except OSError:
                    pass


def _message(exc: BaseException) -> str:
    here = f"{platform.system()} {platform.machine()} with Python {platform.python_version()}"
    advice = f"The openfhe package on PyPI is built for {_PYPI_BUILD}. "
    if sys.platform == "win32":
        advice += ("On Windows, use the SEAL backend (pip install seal-python), or run ckksml in WSL 2 "
                   "(wsl --install -d Ubuntu-24.04 in PowerShell).")
    else:
        advice += ("On other systems, use another CKKS backend or the Docker image: docker run --rm -it "
                   "-v \"$PWD:/work\" ghcr.io/ckksml/ckksml python my_script.py.")
    return (f"ckksml could not load OpenFHE ({type(exc).__name__}: {exc}). This system is {here}. {advice} "
            "See https://github.com/ckksml/ckksml#platforms.")


def _load():
    try:
        import ckksml_openfhe
        return ckksml_openfhe
    except ImportError as portable_exc:
        if importlib.util.find_spec("ckksml_openfhe") is not None:
            raise ImportError(_message(portable_exc)) from portable_exc  # installed but broken
    _preload_openmp()
    try:
        import openfhe
        return openfhe
    except (ImportError, OSError) as exc:  # missing package, or a binary built for another platform
        raise ImportError(_message(exc)) from exc


with openfhe_threads():
    openfhe = _load()

#: distribution that provided the module, part of the key of the measurements cached on disk
DISTRIBUTION = "ckksml-openfhe" if openfhe.__name__ == "ckksml_openfhe" else "openfhe"

__all__ = ["DISTRIBUTION", "openfhe"]
