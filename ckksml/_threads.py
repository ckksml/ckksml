"""OpenMP thread policy for OpenFHE.

Measured on the development machine (i5-1145G7, 4 cores / 8 threads, WSL2), N = 4096, depth 8:

    OpenFHE default (8 threads)                    encrypt 127 ms   mult 263 ms
    omp_set_num_threads(1) at runtime              encrypt  50 ms   mult 223 ms
    OMP_NUM_THREADS=1 set *before* loading OpenFHE encrypt 4.2 ms   mult 14 ms   (30x / 19x faster)

OpenFHE reads its parallelism settings when the library is loaded (explicit ``num_threads``
clauses), so only the environment variable set before ``import openfhe`` is fully effective. At
N = 2^16 four threads are ~1.3x faster than one; below that a single thread wins by far. ckksml
therefore sets ``OMP_NUM_THREADS=1`` (overridable with ``CKKSML_NUM_THREADS`` or an explicit
``OMP_NUM_THREADS``) in ``ckksml/__init__.py``, before OpenFHE is imported.
"""

import ctypes
import os
import sys
import warnings

_LIB = None


def ensure_default_threads() -> None:
    """Must run before ``import openfhe``. Respects an explicit OMP_NUM_THREADS."""
    if "OMP_NUM_THREADS" in os.environ:
        return
    if "openfhe" in sys.modules:
        warnings.warn("openfhe was imported before ckksml: OpenFHE will use all hardware threads, which is much "
                      "slower on small rings. Import ckksml first or set OMP_NUM_THREADS=1.", RuntimeWarning,
                      stacklevel=3)
        return
    os.environ["OMP_NUM_THREADS"] = os.environ.get("CKKSML_NUM_THREADS", "1")


def current_threads() -> int:
    return int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))


def _gomp():
    global _LIB
    if _LIB is None:
        from ._openfhe import openfhe

        for name in ("libgomp.so.1", "libgomp.so"):
            try:
                _LIB = ctypes.CDLL(os.path.join(os.path.dirname(openfhe.__file__), "lib", name))
                break
            except OSError:
                continue
    return _LIB


def set_num_threads(n: int | None) -> None:
    """Best-effort runtime change (only partially effective, see module docstring)."""
    if n is None:
        return
    lib = _gomp()
    if lib is not None:
        lib.omp_set_num_threads(ctypes.c_int(max(1, int(n))))
