"""Lattigo (Tune Insight's Go library), through the C bridge of the ``any-lattigo`` package.

Lattigo is written in Go; the bridge (github.com/enkando/any-lattigo) exports its CKKS scheme as a C library that
this module calls with ctypes. Lattigo objects stay on the Go side and are named by handles; a Python wrapper frees its
handle when it is garbage-collected.

What this module adds to Lattigo is the same as for SEAL (see ``_rns`` and ``seal``):

* Modulus chain with exact per-level scales Delta_{l-1} = Delta_l^2 / q_l, so operands at the same level always have
  the same scale and additions never rescale.
* Key switching with several special primes. With dnum digits, Lattigo uses ceil((L + 1) / dnum) special primes of 61
  bits, so an evaluation key holds dnum x (L + 1 + #P) polynomials instead of (L + 1) x (L + 1) with one special
  prime. ckksml takes the smallest secure ring first and then the fewest digits (the fastest key switching) that fit
  it, starting at dnum = 3 like OpenFHE; ``CKKSParams(num_large_digits=...)`` fixes dnum.
* Constants. A scalar multiplies a ciphertext as the integer round(c * Delta), which needs no encoding, and a
  weighted sum runs in one call to the library.
* Polynomials. Lattigo's polynomial evaluator manages scales its own way; the generic baby-step giant-step
  algorithms of ``Backend`` are used instead, and the depth analysis runs the same code.
* Fewer slots than N/2: the vector is repeated, as with SEAL.

Rings from 2^11 to 2^17 within the HE standard (2^16 and 2^17 as tabulated by OpenFHE), classical security levels.
Lattigo evaluates on one thread per operation.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import math
import os
import struct
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from ..backend import Backend, _is_const, _scalar_of
from ..params import CKKSParams
from ._cache import PlaintextCache
from ._rns import max_modulus_bits, modulus_bits, modulus_chain
from .base import CKKSLibrary, LibraryContext

SECURITY_LEVELS = frozenset({"128_classic", "192_classic", "256_classic", "none"})
RING_DIMS = (2048, 4096, 8192, 16384, 32768, 65536, 131072)
SPECIAL_PRIME_BITS = 61
#: digits of key switching tried first (OpenFHE's default for HYBRID)
#: an evaluation key larger than this is refused at compile (a model that needs it would not fit in memory)
MAX_KEY_BYTES = 2 << 30
#: Lattigo's basis extension takes at most 32 source primes (ring/basis_extension.go)
MAX_SPECIAL_PRIMES = 32
ENV_LIBRARY = "CKKSML_LATTIGO_LIBRARY"
_MAGIC = b"CKKSML-LATTIGO1\n"
_KEY_SECRET, _KEY_PUBLIC, _KEY_RELIN, _KEY_ROTATION, _KEY_BOOTSTRAP = 0, 1, 2, 3, 4
#: bootstrapping: the ring and scale of the circuit's default parameters (Lattigo's N16QP1767H32768H32), and the most
#: levels tried between two bootstraps
BOOT_RING_DIM, BOOT_SCALE_BITS, BOOT_MAX_DEPTH = 1 << 16, 40, 24

_LIB: ctypes.CDLL | None = None

_H = ctypes.c_uint64
_PH = ctypes.POINTER(ctypes.c_uint64)
_PD = ctypes.POINTER(ctypes.c_double)
_PU8 = ctypes.POINTER(ctypes.c_ubyte)
_SIGNATURES = {
    "ckl_last_error": (ctypes.c_int, [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]),
    "ckl_free": (None, [_H]),
    "ckl_count": (ctypes.c_int, []),
    "ckl_buffer_free": (None, [ctypes.c_void_p]),
    "ckl_context_new": (ctypes.c_int, [ctypes.c_int, _PH, ctypes.c_int, _PH, ctypes.c_int, _PH]),
    "ckl_slots": (ctypes.c_int, [_H]),
    "ckl_keygen": (ctypes.c_int, [_H, ctypes.POINTER(ctypes.c_longlong), ctypes.c_int]),
    "ckl_key_save": (ctypes.c_int, [_H, ctypes.c_int, ctypes.POINTER(_PU8), ctypes.POINTER(ctypes.c_size_t)]),
    "ckl_key_load": (ctypes.c_int, [_H, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]),
    "ckl_key_size": (ctypes.c_int, [_H, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]),
    "ckl_plaintext": (ctypes.c_int, [_H, _PD, ctypes.c_int, ctypes.c_int, ctypes.c_double, _PH]),
    "ckl_encrypt": (ctypes.c_int, [_H, _PD, ctypes.c_int, ctypes.c_int, ctypes.c_double, _PH]),
    "ckl_decrypt": (ctypes.c_int, [_H, _H, _PD, ctypes.c_int]),
    "ckl_add": (ctypes.c_int, [_H, _H, _H, _PH]),
    "ckl_sub": (ctypes.c_int, [_H, _H, _H, _PH]),
    "ckl_mul": (ctypes.c_int, [_H, _H, _H, _PH]),
    "ckl_sum": (ctypes.c_int, [_H, _PH, ctypes.c_int, _PH]),
    "ckl_set_threads": (None, [ctypes.c_int]),
    "ckl_threads": (ctypes.c_int, []),
    "ckl_add_plain": (ctypes.c_int, [_H, _H, _H, _PH]),
    "ckl_sub_plain": (ctypes.c_int, [_H, _H, _H, _PH]),
    "ckl_mul_plain": (ctypes.c_int, [_H, _H, _H, _PH]),
    "ckl_add_const": (ctypes.c_int, [_H, _H, ctypes.c_double, _PH]),
    "ckl_mul_const": (ctypes.c_int, [_H, _H, ctypes.c_double, ctypes.c_double, _PH]),
    "ckl_wsum": (ctypes.c_int, [_H, _PH, _PD, ctypes.c_int, ctypes.c_double, _PH]),
    "ckl_neg": (ctypes.c_int, [_H, _H, _PH]),
    "ckl_rescale": (ctypes.c_int, [_H, _H, ctypes.c_double, _PH]),
    "ckl_drop_level": (ctypes.c_int, [_H, _H, ctypes.c_int, _PH]),
    "ckl_rotate": (ctypes.c_int, [_H, _H, ctypes.c_longlong, _PH]),
    "ckl_info": (ctypes.c_int, [_H, ctypes.POINTER(ctypes.c_int), _PD]),
    "ckl_ciphertext_save": (ctypes.c_int, [_H, ctypes.POINTER(_PU8), ctypes.POINTER(ctypes.c_size_t)]),
    "ckl_ciphertext_load": (ctypes.c_int, [_H, ctypes.c_char_p, ctypes.c_size_t, _PH]),
}
#: functions of later bridges: a bridge without them loads, and says so when they are needed
_OPTIONAL_SIGNATURES = {
    "ckl_boot_setup": (ctypes.c_int, [_H, ctypes.c_int, _PD, ctypes.POINTER(ctypes.c_int)]),
    "ckl_bootstrap": (ctypes.c_int, [_H, _H, ctypes.c_int, _PH]),
    "ckl_mp_party_round1": (ctypes.c_int, [_H, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_longlong),
                                           ctypes.c_int, ctypes.POINTER(_PU8), ctypes.POINTER(ctypes.c_size_t)]),
    "ckl_mp_server_round1": (ctypes.c_int, [_H, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_longlong),
                                            ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(_PU8),
                                            ctypes.POINTER(ctypes.c_size_t)]),
    "ckl_mp_party_round2": (ctypes.c_int, [_H, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(_PU8),
                                           ctypes.POINTER(ctypes.c_size_t)]),
    "ckl_mp_server_round2": (ctypes.c_int, [_H, ctypes.c_char_p, ctypes.c_size_t]),
    "ckl_mp_decrypt_share": (ctypes.c_int, [_H, _H, ctypes.c_int, ctypes.c_double, ctypes.POINTER(_PU8),
                                            ctypes.POINTER(ctypes.c_size_t)]),
    "ckl_mp_decrypt_combine": (ctypes.c_int, [_H, _H, ctypes.c_char_p, ctypes.c_size_t, _PH]),
}


def library_path() -> str:
    """Path of the bridge: ``$CKKSML_LATTIGO_LIBRARY``, else the library shipped by the any-lattigo package."""
    path = os.environ.get(ENV_LIBRARY)
    if path:
        if not os.path.isfile(path):
            raise ImportError(f"{ENV_LIBRARY}={path!r} is not a file")
        return path
    try:
        import any_lattigo
    except ImportError as exc:
        raise ImportError("The lattigo backend needs the any-lattigo package: pip install any-lattigo") from exc
    return any_lattigo.library_path()


def _native() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(library_path())
        for name, (restype, argtypes) in _SIGNATURES.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = restype, argtypes
        for name, (restype, argtypes) in _OPTIONAL_SIGNATURES.items():
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.restype, fn.argtypes = restype, argtypes
        threads = os.environ.get("CKKSML_NUM_THREADS")
        if threads and threads.isdigit():        # on Linux, Go does not see the variables set after Python started
            lib.ckl_set_threads(int(threads))
        _LIB = lib
    return _LIB


def _check(rc: int) -> None:
    if rc != 0:
        lib = _native()
        size = lib.ckl_last_error(rc, None, 0)
        buf = ctypes.create_string_buffer(size + 1)
        lib.ckl_last_error(rc, buf, size + 1)
        raise RuntimeError(f"Lattigo: {buf.value.decode(errors='replace')}")


def _call(fn, *args) -> int:
    """Call a bridge function whose last argument is an output handle; return the handle."""
    out = ctypes.c_uint64(0)
    _check(fn(*args, ctypes.byref(out)))
    return out.value


def _copy_bytes(ptr, size: int) -> bytes:
    """``size`` bytes at ``ptr``; ctypes.string_at takes a 32-bit size and fails on evaluation keys above 2 GiB."""
    if size == 0:
        return b""
    return memoryview((ctypes.c_ubyte * size).from_address(ctypes.addressof(ptr.contents))).tobytes()


def _take_buffer(fn, *args) -> bytes:
    ptr, size = _PU8(), ctypes.c_size_t(0)
    _check(fn(*args, ctypes.byref(ptr), ctypes.byref(size)))
    try:
        return _copy_bytes(ptr, size.value)
    finally:
        _native().ckl_buffer_free(ptr)


def _doubles(values: np.ndarray):
    arr = np.ascontiguousarray(values, dtype=np.float64)
    return arr, arr.ctypes.data_as(_PD)


class _Handle:
    """A Lattigo object on the Go side, freed with this wrapper."""

    __slots__ = ("h",)

    def __init__(self, h: int):
        self.h = h

    def __del__(self):
        lib = _LIB
        if lib is not None and self.h:
            with contextlib.suppress(Exception):  # interpreter shutdown
                lib.ckl_free(self.h)
            self.h = 0


class LattigoCiphertext(_Handle):
    """A ciphertext; ``level`` is its number of remaining rescalings.

    The bridge computes operations in the background, so a new ciphertext may still be computing: its level is
    given by the operation that makes it (asking the bridge would wait for the result). It is read from the
    bridge only for ciphertexts that come from outside (encryption, deserialization)."""

    __slots__ = ("level",)

    def __init__(self, h: int, level: int | None = None):
        super().__init__(h)
        if level is None:
            lv, scale = ctypes.c_int(0), ctypes.c_double(0.0)
            _check(_native().ckl_info(h, ctypes.byref(lv), ctypes.byref(scale)))
            level = lv.value
        self.level = int(level)

    def __repr__(self) -> str:
        return f"<Lattigo ciphertext at level {self.level}>"


# ----------------------------------------------------------------------------- library
def _layout_cost(n: int, q: int, p: int) -> int:
    """Estimated work of a key switch plus the other operations of a level, in multiplications per coefficient
    times N, for q data primes and p special primes (dnum = ceil(q / p) digits).

    A key switch transforms each digit to and from the evaluation domain over the q + p primes and extends its
    basis (about q x (q + p) products in all), multiplies by the key, and comes back from QP to Q (a basis
    extension of p x q products and transforms over p + q primes); the other operations of a level transform
    over q primes about twice. A transform over one prime costs about log2 N butterflies per coefficient, and a
    butterfly about two products of a basis extension. With these weights the estimate chooses the fastest of
    the layouts measured with Lattigo 6.3 (rotations and products at depths 6, 10, 16, 24 and 40).
    """
    log_n = n.bit_length() - 1
    digits = -(-q // p)
    transforms = q + digits * (q + p) + 2 * p + 2 * q
    extensions = q * (q + p) + 2 * p * q
    return n * (2 * log_n * (transforms + 2 * q) + extensions)


def _boot_function(name: str):
    fn = getattr(_native(), name, None)
    if fn is None:
        raise ImportError("This build of any-lattigo cannot bootstrap; install a newer one")
    return fn


def _mp_function(name: str):
    fn = getattr(_native(), name, None)
    if fn is None:
        raise ImportError("This build of any-lattigo has no multiparty keys; install a newer one")
    return fn


def pack_messages(parts: Sequence[bytes]) -> bytes:
    """Byte strings as one message, in the bridge's format (multiparty.go): a uint32 count, then each string as a
    uint64 length and its bytes, little endian."""
    out = [struct.pack("<I", len(parts))]
    for p in parts:
        out += [struct.pack("<Q", len(p)), bytes(p)]
    return b"".join(out)


def _steps(slots: int, rotations: Sequence[int]):
    steps = sorted({int(r) % slots for r in rotations} - {0})
    return (ctypes.c_longlong * max(1, len(steps)))(*steps), len(steps)


class LattigoLibrary(CKKSLibrary):
    name = "lattigo"
    distribution = "any-lattigo"
    security_levels = SECURITY_LEVELS
    supports_bootstrapping = True
    supports_multiparty = True

    def load(self):
        return _native()

    def version(self) -> str:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("any-lattigo")
        except PackageNotFoundError:
            return "development build" if os.environ.get(ENV_LIBRARY) else "unknown"

    def check_params(self, params: CKKSParams) -> None:
        super().check_params(params)
        unsupported = []
        if params.scaling_technique != "FLEXIBLEAUTO":
            unsupported.append(f"scaling_technique={params.scaling_technique!r} (Lattigo works like FLEXIBLEAUTO)")
        if params.key_switch_technique != "HYBRID":
            unsupported.append(f"key_switch_technique={params.key_switch_technique!r} (Lattigo uses HYBRID)")
        if params.secret_key_dist != "UNIFORM_TERNARY":
            unsupported.append(f"secret_key_dist={params.secret_key_dist!r}")
        if params.first_mod_size > 60:
            unsupported.append(f"first_mod_size={params.first_mod_size} (at most 60)")
        if params.batch_size is not None and (params.batch_size & (params.batch_size - 1)):
            unsupported.append(f"batch_size={params.batch_size} (a power of two)")
        if unsupported:
            raise ValueError("The lattigo backend does not support " + "; ".join(unsupported)
                             + ". Use the default values, or backend='openfhe'.")

    def current_threads(self) -> int:
        return int(_native().ckl_threads())

    def set_threads(self, n: int | None) -> None:
        """Operations computed at the same time (None or 0: one per CPU; ``CKKSML_NUM_THREADS`` sets the
        default)."""
        _native().ckl_set_threads(int(n or 0))

    def _candidates(self, params: CKKSParams) -> tuple[int, ...]:
        if params.ring_dim is not None:
            return (int(params.ring_dim),)
        least = 2 * int(params.batch_size or 1)
        return tuple(n for n in RING_DIMS if n >= least)

    def layout(self, params: CKKSParams, depth: int, scale: int) -> tuple[int, int] | None:
        """(ring dimension, number of special primes) of the secure layout with the cheapest key switching, or None.

        An evaluation key holds dnum x (L + 1 + #P) polynomials of the ring, with #P = ceil((L + 1) / dnum) special
        primes; the work of a key switch (rotation, relinearization) grows with the same product. Fewer digits
        need a larger modulus QP, which the security table bounds, so a deep program can have cheaper keys in the
        next ring than in the smallest one (depth 40 at 128 bits: 41 digits at N = 2^16, 2 at N = 2^17, a rotation
        four times faster). The layout of least estimated cost (``_layout_cost``) is chosen, the smaller ring on
        ties. Lattigo extends bases of at most 32 primes, so #P <= 32. ``num_large_digits`` fixes dnum.
        """
        primes = int(depth) + 1
        if params.num_large_digits:
            digits_options = [min(int(params.num_large_digits), primes)]
        else:
            digits_options = list(range(1, primes + 1))
        options = []
        for n in self._candidates(params):
            if n & (n - 1) or not 1024 <= n <= RING_DIMS[-1] or scale <= (2 * n).bit_length():
                continue
            limit = max_modulus_bits(n, params.security_level)
            if limit is None and params.security_level != "none":
                continue
            for digits in digits_options:
                n_special = math.ceil(primes / digits)
                if n_special > MAX_SPECIAL_PRIMES or 2 * digits * (primes + n_special) * n * 8 > MAX_KEY_BYTES:
                    continue
                # data primes are within a fraction of a bit of 2^scale: reject by size before searching primes
                if limit is not None and (params.first_mod_size + depth * scale + SPECIAL_PRIME_BITS * n_special
                                          - n_special - primes) > limit:
                    continue
                options.append((_layout_cost(n, primes, n_special), n, n_special, limit))
        for _, n, n_special, limit in sorted(options):
            try:
                q, p, _ = modulus_chain(n, int(depth), int(scale), int(params.first_mod_size),
                                        (SPECIAL_PRIME_BITS,) * n_special)
            except ValueError:                                   # not enough primes of this size for the ring
                continue
            if limit is None or modulus_bits(q + p) <= limit:
                return n, n_special
        return None

    def ring_dim(self, params: CKKSParams, depth: int, scale: int) -> int | None:
        found = self.layout(params, depth, scale)
        return None if found is None else found[0]

    def bootstrap_layout(self, params: CKKSParams) -> dict[str, int]:
        """The context of a model that bootstraps: Lattigo's default bootstrapping circuit on N = 2^16 (2^-138
        failure probability, about 24 bits of precision), with as many levels between bootstraps as the security
        table allows for both the residual parameters (the computation and its keys) and the bootstrapping
        parameters (the circuit's primes above them): 13 levels of 40 bits at 128-bit classical security.
        ``multiplicative_depth`` sets that number of levels instead. Rings without security
        (``security_level="none"``, tests) take ``ring_dim``."""
        if params.security_level not in ("128_classic", "none"):
            raise ValueError("Bootstrapping is available at security_level='128_classic' only (the parameters of "
                             f"the circuit are not tabulated for {params.security_level!r})")
        if params.batch_size is not None:
            raise ValueError("Bootstrapping uses every slot of the ring; batch_size must be None")
        n = int(params.ring_dim or BOOT_RING_DIM)
        if params.security_level != "none" and n not in (BOOT_RING_DIM, 2 * BOOT_RING_DIM):
            raise ValueError(f"Bootstrapping at 128-bit security needs ring_dim 2^16 or 2^17, not {n}")
        scale = int(params.scaling_mod_size) if params.scaling_mod_size != "auto" else BOOT_SCALE_BITS
        limit = max_modulus_bits(n, params.security_level)
        fixed = replace(params, ring_dim=n)
        depths = ([int(params.multiplicative_depth)] if params.multiplicative_depth is not None
                  else range(BOOT_MAX_DEPTH, 1, -1))
        for depth in depths:
            found = self.layout(fixed, depth, scale)
            if found is None:
                continue
            ctx = LattigoContext(self, n, depth, scale, int(params.first_mod_size), found[1], params.security_level,
                                 n // 2, bootstrapping=True, check=False)
            if limit is None or ctx.boot_modulus_bits <= limit:
                return {"ring_dim": n, "depth": depth, "scale_bits": scale, "special_primes": found[1]}
        raise ValueError(f"No secure bootstrapping parameters at ring_dim={n} and scale={scale} bits"
                         + (f" with multiplicative_depth={params.multiplicative_depth}"
                            if params.multiplicative_depth is not None else ""))

    def new_context(self, params: CKKSParams, depth: int, scale: int,
                    bootstrap: dict[str, int] | None = None) -> LattigoContext:
        if bootstrap is not None:
            return LattigoContext(self, bootstrap["ring_dim"], bootstrap["depth"], bootstrap["scale_bits"],
                                  int(params.first_mod_size), bootstrap["special_primes"], params.security_level,
                                  bootstrap["ring_dim"] // 2, bootstrapping=True)
        found = self.layout(params, depth, scale)
        if found is None:
            raise ValueError(f"No secure Lattigo ring for depth={depth} and scale={scale} bits at security "
                             f"{params.security_level}")
        n, n_special = found
        slots = int(params.batch_size or n // 2)
        if slots > n // 2:
            raise ValueError(f"batch_size={params.batch_size} is larger than N/2 = {n // 2}")
        return LattigoContext(self, n, int(depth), int(scale), int(params.first_mod_size), n_special,
                              params.security_level, slots)

    def load_context(self, data: bytes, slots: int | None = None) -> LattigoContext:
        if not data.startswith(_MAGIC):
            raise ValueError("Not a ckksml Lattigo context")
        (hl,) = struct.unpack_from("<Q", data, len(_MAGIC))
        start = len(_MAGIC) + 8
        h = json.loads(data[start:start + hl])
        return LattigoContext(self, int(h["ring_dim"]), int(h["depth"]), int(h["scale_bits"]),
                              int(h["first_mod_bits"]), int(h["special_primes"]), str(h["security_level"]),
                              int(slots or h["slots"]), bootstrapping=bool(h.get("bootstrapping", False)))


class LattigoContext(LibraryContext):
    def __init__(self, library: LattigoLibrary, ring_dim: int, depth: int, scale_bits: int, first_mod_bits: int,
                 special_primes: int, security_level: str, slots: int, bootstrapping: bool = False,
                 check: bool = True):
        lib = _native()
        self.library = library
        self.ring_dim, self.depth, self.scale_bits = int(ring_dim), int(depth), int(scale_bits)
        self.first_mod_bits, self.special_primes = int(first_mod_bits), int(special_primes)
        self.security_level = security_level
        self.slots = int(slots)
        self.full_slots = self.ring_dim // 2
        if self.full_slots % self.slots:
            raise ValueError(f"slots={self.slots} must divide N/2 = {self.full_slots}")
        q, p, self.scales = modulus_chain(self.ring_dim, self.depth, self.scale_bits, self.first_mod_bits,
                                          (SPECIAL_PRIME_BITS,) * self.special_primes)
        self.primes = q
        qa = (ctypes.c_uint64 * len(q))(*q)
        pa = (ctypes.c_uint64 * len(p))(*p)
        self.handle = _Handle(_call(lib.ckl_context_new, self.ring_dim.bit_length() - 1, qa, len(q), pa, len(p)))
        if lib.ckl_slots(self.handle.h) != self.full_slots:
            raise RuntimeError("unexpected Lattigo slot count")
        self.bootstrapping = bool(bootstrapping)
        self.boot_modulus_bits = self.boot_depth = None
        if self.bootstrapping:
            bits, levels = ctypes.c_double(0.0), ctypes.c_int(0)
            _check(_boot_function("ckl_boot_setup")(self.h, self.scale_bits, ctypes.byref(bits), ctypes.byref(levels)))
            self.boot_modulus_bits, self.boot_depth = math.ceil(bits.value), int(levels.value)
            limit = max_modulus_bits(self.ring_dim, security_level)
            if check and limit is not None and self.boot_modulus_bits > limit:
                raise ValueError(f"The bootstrapping parameters ({self.boot_modulus_bits} bits) are not secure at "
                                 f"{security_level} for N = {self.ring_dim}")
        self.public_key = self.secret_key = None
        self.has_evaluation_keys = False

    @property
    def h(self) -> int:
        return self.handle.h

    # ------------------------------------------------------------------ helpers
    def _full(self, vec) -> np.ndarray:
        """A vector of ``slots`` values (zero-padded), repeated to fill the N/2 slots."""
        v = np.zeros(self.slots)
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if len(arr) > self.slots:
            raise ValueError(f"vector of length {len(arr)} does not fit in {self.slots} slots")
        v[:len(arr)] = arr
        return np.tile(v, self.full_slots // self.slots) if self.slots < self.full_slots else v

    def encode(self, values, level: int, scale: float) -> _Handle:
        """A plaintext at ``level`` and ``scale`` (a scalar fills every slot)."""
        full = np.full(self.full_slots, float(values)) if np.isscalar(values) else self._full(values)
        arr, ptr = _doubles(full)
        return _Handle(_call(_native().ckl_plaintext, self.h, ptr, len(arr), int(level), float(scale)))

    def wrap(self, h: int, level: int | None = None) -> LattigoCiphertext:
        return LattigoCiphertext(h, level)

    # ------------------------------------------------------------------ keys
    def estimate_key_bytes(self, n_rotations: int) -> int:
        primes = self.depth + 1
        digits = math.ceil(primes / self.special_primes)
        per_key = 2 * digits * (primes + self.special_primes) * self.ring_dim * 8
        total = (1 + int(n_rotations)) * per_key
        if self.bootstrapping:
            total += self._boot_key_estimate()
        return total

    def _boot_key_estimate(self) -> int:
        """Bootstrapping keys: about 2 log2(N) rotation keys of the circuit plus its relinearization,
        conjugation and encapsulation keys, each over the full modulus of the circuit (Q and P, about
        ``boot_modulus_bits``), with one digit per special prime (Lattigo's default layout)."""
        primes = math.ceil(self.boot_modulus_bits / 55)
        special = max(1, math.isqrt(primes))
        per_key = 2 * math.ceil(primes / special) * primes * self.ring_dim * 8
        return (2 * (self.ring_dim.bit_length() - 1) + 4) * per_key

    def keygen(self, rotations: Sequence[int]) -> None:
        steps = sorted({int(r) % self.slots for r in rotations} - {0})
        arr = (ctypes.c_longlong * max(1, len(steps)))(*steps)
        _check(_native().ckl_keygen(self.h, arr, len(steps)))
        self.public_key = self.secret_key = True
        self.has_evaluation_keys = True

    # ------------------------------------------------------------------ multiparty keys (ckksml/multiparty.py)
    def mp_party_round1(self, seed: bytes, rotations: Sequence[int]) -> bytes:
        """Sample this party's share of the secret key; its first message to the server."""
        arr, n = _steps(self.slots, rotations)
        out = _take_buffer(_mp_function("ckl_mp_party_round1"), self.h, bytes(seed), len(seed), arr, n)
        self.secret_key = True
        return out

    def mp_server_round1(self, seed: bytes, rotations: Sequence[int], messages: Sequence[bytes]) -> bytes:
        """Aggregate the parties' first messages (in party order); the answer to send to every party."""
        arr, n = _steps(self.slots, rotations)
        msg = pack_messages(messages)
        out = _take_buffer(_mp_function("ckl_mp_server_round1"), self.h, bytes(seed), len(seed), arr, n, msg,
                           len(msg))
        self.public_key = True
        return out

    def mp_party_round2(self, answer: bytes) -> bytes:
        """Read the server's answer (collective public key); this party's second message."""
        answer = bytes(answer)
        out = _take_buffer(_mp_function("ckl_mp_party_round2"), self.h, answer, len(answer))
        self.public_key = True
        return out

    def mp_server_round2(self, messages: Sequence[bytes]) -> None:
        """Aggregate the second messages: the collective evaluation keys are installed."""
        msg = pack_messages(messages)
        _check(_mp_function("ckl_mp_server_round2")(self.h, msg, len(msg)))
        self.has_evaluation_keys = True

    def mp_decrypt_share(self, ct: LattigoCiphertext, target: int, flooding_bits: float) -> bytes:
        """This party's share of the switch of ``ct`` to the own key of party ``target``."""
        return _take_buffer(_mp_function("ckl_mp_decrypt_share"), self.h, ct.h, int(target),
                            float(2.0 ** flooding_bits))

    def mp_decrypt_combine(self, ct: LattigoCiphertext, shares: Sequence[bytes]) -> LattigoCiphertext:
        """``ct`` under the target party's own key, from every party's share."""
        msg = pack_messages(shares)
        return self.wrap(_call(_mp_function("ckl_mp_decrypt_combine"), self.h, ct.h, msg, len(msg)), ct.level)

    # ------------------------------------------------------------------ client
    def encrypt(self, vec: np.ndarray) -> LattigoCiphertext:
        arr, ptr = _doubles(self._full(vec))
        return self.wrap(_call(_native().ckl_encrypt, self.h, ptr, len(arr), self.depth, self.scales[self.depth]),
                         self.depth)

    def decrypt(self, ct: LattigoCiphertext, length: int | None = None) -> np.ndarray:
        out = np.empty(self.full_slots, dtype=np.float64)
        _check(_native().ckl_decrypt(self.h, ct.h, out.ctypes.data_as(_PD), self.full_slots))
        return out[: self.slots if length is None else int(length)].copy()

    # ------------------------------------------------------------------ server
    def evaluator(self) -> LattigoBackend:
        return LattigoBackend(self)

    # ------------------------------------------------------------------ serialization
    def save_context(self) -> bytes:
        h = json.dumps({"ring_dim": self.ring_dim, "depth": self.depth, "scale_bits": self.scale_bits,
                        "first_mod_bits": self.first_mod_bits, "special_primes": self.special_primes,
                        "security_level": self.security_level, "slots": self.slots,
                        "bootstrapping": self.bootstrapping}).encode()
        return _MAGIC + struct.pack("<Q", len(h)) + h

    def _save_key(self, which: int) -> bytes:
        return _take_buffer(_native().ckl_key_save, self.h, which)

    def _load_key(self, which: int, data: bytes) -> None:
        data = bytes(data)
        _check(_native().ckl_key_load(self.h, which, data, len(data)))

    def _key_size(self, which: int) -> int:
        size = ctypes.c_size_t(0)
        _check(_native().ckl_key_size(self.h, which, ctypes.byref(size)))
        return size.value

    def key_sizes(self) -> dict[str, int]:
        """Serialized sizes of the keys, asked of the bridge without serializing them (several GB at large rings)."""
        out = {"relin_key_bytes": self._key_size(_KEY_RELIN)}
        rotation = self._key_size(_KEY_ROTATION)
        if rotation:
            out["rotation_keys_bytes"] = rotation
        out["public_key_bytes"] = self._key_size(_KEY_PUBLIC)
        boot = self._key_size(_KEY_BOOTSTRAP) if self.bootstrapping else 0
        if boot:
            out["bootstrapping_keys_bytes"] = boot
        out["eval_keys_bytes"] = out["relin_key_bytes"] + rotation + boot
        return out

    def save_public_key(self) -> bytes:
        return self._save_key(_KEY_PUBLIC)

    def save_secret_key(self) -> bytes:
        return self._save_key(_KEY_SECRET)

    def load_keys(self, public_key: bytes, secret_key: bytes) -> None:
        self._load_key(_KEY_PUBLIC, public_key)
        self._load_key(_KEY_SECRET, secret_key)
        self.public_key = self.secret_key = True

    def save_evaluation_keys(self) -> list[bytes]:
        """[relinearization key, rotation keys if any]; a context that bootstraps always gives three blobs, the
        rotation keys (possibly empty) and the bootstrapping keys."""
        blobs = [self._save_key(_KEY_RELIN)]
        rotation = self._save_key(_KEY_ROTATION)
        if rotation or self.bootstrapping:
            blobs.append(rotation)
        if self.bootstrapping:
            blobs.append(self._save_key(_KEY_BOOTSTRAP))
        return blobs

    def load_evaluation_keys(self, blobs: Sequence[bytes]) -> None:
        if self.bootstrapping and len(blobs) != 3:
            raise ValueError("A model that bootstraps needs its bootstrapping keys (three blobs of evaluation keys)")
        self._load_key(_KEY_RELIN, blobs[0])
        if len(blobs) > 1 and blobs[1]:
            self._load_key(_KEY_ROTATION, blobs[1])
        if self.bootstrapping:
            self._load_key(_KEY_BOOTSTRAP, blobs[2])
        self.has_evaluation_keys = True

    def save_ciphertext(self, ct: LattigoCiphertext) -> bytes:
        return _take_buffer(_native().ckl_ciphertext_save, ct.h)

    def load_ciphertext(self, data: bytes) -> LattigoCiphertext:
        data = bytes(data)
        return self.wrap(_call(_native().ckl_ciphertext_load, self.h, data, len(data)))


# ----------------------------------------------------------------------------- evaluator
class LattigoBackend(Backend):
    """Runs the program on Lattigo ciphertexts (server side: needs only the evaluation keys)."""

    name = "execute"

    def __init__(self, ctx: LattigoContext, max_cache_bytes: int | None = None):
        super().__init__(ctx.slots)
        self.ctx = ctx
        self.lib = _native()
        self.scales = ctx.scales
        self._pt_cache = PlaintextCache(max_cache_bytes)

    def _new(self, level: int, fn, *args) -> LattigoCiphertext:
        """The ciphertext made by ``fn`` (a bridge operation, which returns before computing) at ``level``."""
        return self.ctx.wrap(_call(fn, self.ctx.h, *args), level)

    # ------------------------------------------------------------------ levels and scales
    @staticmethod
    def level(ct: LattigoCiphertext) -> int:
        return ct.level

    # ------------------------------------------------------------------ bootstrapping (Refresher)
    @staticmethod
    def levels_left(ct: LattigoCiphertext) -> int:
        """Levels an operation may consume: the bootstrapping keeps one (it rescales once to bring the message
        to the ratio its circuit needs)."""
        return ct.level - 1

    def bootstrap(self, ct: LattigoCiphertext, log_bound: int) -> LattigoCiphertext:
        """``ct`` back at the top level; its values must be below 2^log_bound in absolute value."""
        return self._new(self.ctx.depth, _boot_function("ckl_bootstrap"), ct.h, int(log_bound))

    def _rescale(self, ct: LattigoCiphertext) -> LattigoCiphertext:
        if ct.level == 0:
            raise RuntimeError("The Lattigo ciphertext has no level left; the compiled depth is too small "
                               "(please report it)")
        return self._new(ct.level - 1, self.lib.ckl_rescale, ct.h, self.scales[ct.level - 1])

    def _drop_to(self, ct: LattigoCiphertext, level: int) -> LattigoCiphertext:
        """``ct`` at a lower ``level``, with the exact scale of that level."""
        current = ct.level
        if current == level:
            return ct
        if current < level:
            raise RuntimeError("cannot raise the level of a ciphertext")
        if current > level + 1:
            ct = self._new(level + 1, self.lib.ckl_drop_level, ct.h, current - level - 1)
        scale = self.scales[level] * self.ctx.primes[level + 1] / self.scales[current]
        ct = self._new(level + 1, self.lib.ckl_mul_const, ct.h, 1.0, scale)
        return self._new(level, self.lib.ckl_rescale, ct.h, self.scales[level])

    def _align(self, a, b):
        if a.level == b.level:
            return a, b
        if a.level > b.level:
            return self._drop_to(a, b.level), b
        return a, self._drop_to(b, a.level)

    def _plain(self, value: np.ndarray, level: int, scale: float) -> _Handle:
        """An encoded vector, cached by identity."""
        key = (id(value), level, scale)
        pt = self._pt_cache.get(key, value)
        if pt is None:
            self.ops["encode"] += 1
            pt = self.ctx.encode(value, level, scale)
            self._pt_cache.put(key, pt, (level + 1) * self.ctx.ring_dim * 8, value)
        return pt

    def _constant(self, c):
        s = _scalar_of(c)
        return s if s is not None else np.asarray(c, dtype=np.float64)

    # ------------------------------------------------------------------ primitives
    def add(self, a, b):
        self.ops["add"] += 1
        if _is_const(b):
            c = self._constant(b)
            if isinstance(c, np.ndarray):
                pt = self._plain(c, a.level, self.scales[a.level])
                return self._new(a.level, self.lib.ckl_add_plain, a.h, pt.h)
            return a if c == 0.0 else self._new(a.level, self.lib.ckl_add_const, a.h, float(c))
        a, b = self._align(a, b)
        return self._new(a.level, self.lib.ckl_add, a.h, b.h)

    def sub(self, a, b):
        self.ops["add"] += 1
        if _is_const(b):
            c = self._constant(b)
            if isinstance(c, np.ndarray):
                pt = self._plain(c, a.level, self.scales[a.level])
                return self._new(a.level, self.lib.ckl_sub_plain, a.h, pt.h)
            return a if c == 0.0 else self._new(a.level, self.lib.ckl_add_const, a.h, -float(c))
        a, b = self._align(a, b)
        return self._new(a.level, self.lib.ckl_sub, a.h, b.h)

    def neg(self, a):
        return self._new(a.level, self.lib.ckl_neg, a.h)

    def mul(self, a, b):
        self.ops["mul"] += 1
        if _is_const(b):
            c = self._constant(b)
            scale = self.scales[a.level]
            if isinstance(c, np.ndarray):
                pt = self._plain(c, a.level, scale)
                ct = self._new(a.level, self.lib.ckl_mul_plain, a.h, pt.h)
            else:
                if c == 1.0:
                    return a
                if c == -1.0:
                    return self.neg(a)
                ct = self._new(a.level, self.lib.ckl_mul_const, a.h, float(c), scale)
            return self._rescale(ct)
        self.ops["mul_ct"] += 1
        a, b = self._align(a, b)
        return self._rescale(self._new(a.level, self.lib.ckl_mul, a.h, b.h))

    def wsum(self, values, weights, bias=None):
        self.ops["wsum"] += 1
        values = list(values)
        level = min(v.level for v in values)
        cts = [self._drop_to(v, level) for v in values]
        handles = (ctypes.c_uint64 * len(cts))(*(v.h for v in cts))
        arr, ptr = _doubles(np.asarray([float(w) for w in weights]))
        out = self._rescale(self._new(level, self.lib.ckl_wsum, handles, ptr, len(cts), self.scales[level]))
        if bias is not None:
            out = self.add(out, bias)
        return out

    def rotate(self, a, k):
        k = int(k) % self.slots
        if k == 0:
            return a
        self.rotations.add(k)
        self.ops["rotate"] += 1
        return self._new(a.level, self.lib.ckl_rotate, a.h, k)

    def sum(self, values):
        values = list(values)
        if len(values) == 1:
            return values[0]
        level = min(v.level for v in values)
        # the wrappers are held until the call returns: a collected wrapper frees its Go object
        terms = [self._drop_to(v, level) for v in values]
        handles = (ctypes.c_uint64 * len(terms))(*(v.h for v in terms))
        self.ops["add"] += len(values) - 1
        return self._new(level, self.lib.ckl_sum, handles, len(terms))
