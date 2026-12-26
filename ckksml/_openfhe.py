"""Loads OpenFHE once for the whole package, and explains what to do when it cannot be loaded.

The ``openfhe`` package on PyPI holds binaries built for Linux x86-64 and CPython 3.12 or 3.13. The 3.12 wheel is
tagged for any platform, so pip installs it on macOS, on Windows or with another Python, and the failure only
shows when the binary is loaded.
"""

import ctypes
import importlib.util
import os
import platform
import sys

from ._threads import openfhe_threads

_PYPI_BUILD = "Linux x86-64 with CPython 3.12 or 3.13"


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
    if _supported():
        advice = ('Install it with pip install openfhe. On Ubuntu 22.04, use Python 3.12 and '
                  'pip install "openfhe==1.6.1.0.22.4".')
    else:
        advice = ("Use the Docker image, which runs natively on x86-64 and ARM64 (Apple silicon included): "
                  "docker run --rm -it -v \"$PWD:/work\" ghcr.io/kanokobo/ckksml python my_script.py. "
                  "On Windows, ckksml also runs inside WSL 2 with Ubuntu 24.04.")
    return (f"ckksml could not load OpenFHE ({type(exc).__name__}: {exc}). The openfhe package on PyPI is built "
            f"for {_PYPI_BUILD}, and this system is {here}. {advice} "
            "See https://github.com/kanokobo/ckksml#platforms.")


with openfhe_threads():
    _preload_openmp()
    try:
        import openfhe
    except (ImportError, OSError) as exc:  # missing package, or a binary built for another platform
        raise ImportError(_message(exc)) from exc

__all__ = ["openfhe"]
