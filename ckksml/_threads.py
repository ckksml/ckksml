"""OpenMP thread policy for OpenFHE.

Measured on the development machine (i5-1145G7, 4 cores / 8 threads, WSL2), N = 4096, depth 8:

    OpenFHE default (8 threads)                    encrypt 127 ms   mult 263 ms
    omp_set_num_threads(1) at runtime              encrypt  50 ms   mult 223 ms
    OMP_NUM_THREADS=1 set *before* loading OpenFHE encrypt 4.2 ms   mult 14 ms   (30x / 19x faster)

OpenFHE reads its parallelism settings when the library is loaded (explicit ``num_threads``
clauses), so only the environment variable set before ``import openfhe`` is fully effective. At
N = 2^16 four threads are ~1.3x faster than one; below that a single thread wins by far. ckksml
therefore sets ``OMP_NUM_THREADS=1`` (overridable with ``CKKSML_NUM_THREADS`` or an explicit
``OMP_NUM_THREADS``) while OpenFHE loads. Afterwards it removes the variable and gives the OpenMP
runtime, which PyTorch and XGBoost share with OpenFHE in the same process, its usual default of one
thread per available CPU again; OpenFHE keeps the setting it read at load time.
"""

import contextlib
import ctypes
import os
import sys
import warnings

_LIB = None
_OPENFHE_THREADS: int | None = None


@contextlib.contextmanager
def openfhe_threads():
    """Wraps the loading of OpenFHE. An explicit OMP_NUM_THREADS is left as it is."""
    global _OPENFHE_THREADS
    if "OMP_NUM_THREADS" in os.environ:
        yield
        return
    if "openfhe" in sys.modules:
        warnings.warn("openfhe was imported before ckksml: OpenFHE will use all hardware threads, which is much "
                      "slower on small rings. Import ckksml first or set OMP_NUM_THREADS=1.", RuntimeWarning,
                      stacklevel=4)
        yield
        return
    n = os.environ.get("CKKSML_NUM_THREADS", "1")
    os.environ["OMP_NUM_THREADS"] = n
    try:
        yield
        _OPENFHE_THREADS = int(n)
        _restore_openmp_default()
    finally:
        if os.environ.get("OMP_NUM_THREADS") == n:
            del os.environ["OMP_NUM_THREADS"]


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _restore_openmp_default() -> None:
    """OpenMP's default for the code that runs after OpenFHE has loaded (PyTorch, XGBoost, ...)."""
    lib = _gomp()
    if lib is not None:
        lib.omp_set_num_threads(ctypes.c_int(_available_cpus()))


def current_threads() -> int:
    """Threads of OpenFHE's runtime when ckksml chose them, else what OMP_NUM_THREADS or the hardware says."""
    if _OPENFHE_THREADS is not None:
        return _OPENFHE_THREADS
    return int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))


def _gomp():
    """The OpenMP runtime OpenFHE was loaded with (found by its soname, so that it is the copy already
    in the process), or None outside Linux."""
    global _LIB
    if _LIB is None and sys.platform == "linux":
        try:
            _LIB = ctypes.CDLL("libgomp.so.1")
        except OSError:
            _LIB = None
    return _LIB


def set_num_threads(n: int | None) -> None:
    """Best-effort runtime change (only partially effective, see module docstring)."""
    if n is None:
        return
    lib = _gomp()
    if lib is not None:
        lib.omp_set_num_threads(ctypes.c_int(max(1, int(n))))
