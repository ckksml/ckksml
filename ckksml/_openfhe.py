"""Loads OpenFHE once for the whole package, and explains what to do when it cannot be loaded.

Two builds of the OpenFHE Python bindings are accepted. ``ckksml-openfhe`` (module ``ckksml_openfhe``) has standard
wheels for Linux x86-64 and ARM64 and for macOS, and is the one ckksml depends on. The official ``openfhe`` package
holds binaries built for Linux x86-64 and CPython 3.12 or 3.13 only; its 3.12 wheel is tagged for any platform, so
pip installs it elsewhere too, and the failure only shows when the binary is loaded.
"""

import ctypes
import importlib.util
import os
import platform
import sys

from ._threads import openfhe_threads

_PYPI_BUILD = "Linux x86-64 with CPython 3.12 or 3.13"
_PORTABLE_BUILD = ("Linux x86-64 and ARM64 (glibc 2.28 or later), macOS 14 or later on Apple silicon and macOS 15 "
                   "or later on Intel, with CPython 3.12 to 3.14")


def _supported() -> bool:
    return (sys.platform == "linux" and platform.machine() in ("x86_64", "AMD64")
            and sys.version_info[:2] in ((3, 12), (3, 13)))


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
    if sys.platform == "win32":
        advice = ("OpenFHE does not run on Windows natively: use WSL 2 (wsl --install -d Ubuntu-24.04 in "
                  "PowerShell), then pip install ckksml inside it.")
    else:
        advice = (f"Install it with pip install ckksml-openfhe, which has wheels for {_PORTABLE_BUILD}. Elsewhere, "
                  "use the Docker image: docker run --rm -it -v \"$PWD:/work\" ghcr.io/ckksml/ckksml "
                  "python my_script.py.")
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
        if importlib.util.find_spec("openfhe") is not None and _supported():
            raise ImportError(_message(exc) + " The official openfhe package on PyPI is built for "
                              f"{_PYPI_BUILD}.") from exc
        raise ImportError(_message(exc)) from exc


with openfhe_threads():
    openfhe = _load()

#: distribution that provided the module, part of the key of the measurements cached on disk
DISTRIBUTION = "ckksml-openfhe" if openfhe.__name__ == "ckksml_openfhe" else "openfhe"

__all__ = ["DISTRIBUTION", "openfhe"]
