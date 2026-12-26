"""ckksml-engine (https://github.com/enkando/ckksml-engine): the CKKS engine made for ckksml, experimental.

Linear models that return scores have their own instruction and do not come here (see ``ckksml.engine``). The other
models run on the engine's ciphertext operations, which differ from those of a general library in what they take: a
sum of products costs one relinearization and one rescaling, a weighted sum takes terms of any level, and encryption
uses the secret key, so a new ciphertext is half as large.

Every ciphertext of a level has exactly the scale of that level, as in the SEAL and Lattigo backends. The engine is
never chosen by default: it has had no external review.
"""

from __future__ import annotations

import importlib
import json
import os
import struct
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from ..backend import Backend, _is_const, _scalar_of
from ..params import CKKSParams
from ._cache import PlaintextCache
from .base import CKKSLibrary, LibraryContext

NAME = "ckksml-engine"
SECURITY = {"128_classic": 128, "192_classic": 192, "256_classic": 256, "none": None}
RING_DIMS = tuple(1 << k for k in range(12, 18))
#: the engine's primes have at most this many bits
MAX_SCALE_BITS = 50
_MAGIC = b"CKKSML-ENGINE1\n"
#: contexts of the instruction for linear models (``ckksml.engine.LinearContext``)
LINEAR_CLIENT, LINEAR_SERVER = b"CKKSML-ENGINE1-LINEAR-CLIENT\n", b"CKKSML-ENGINE1-LINEAR-SERVER\n"


def package():
    """The ckksml_engine package (ImportError with installation advice)."""
    try:
        return importlib.import_module("ckksml_engine")
    except ImportError as exc:
        raise ImportError(f"backend={NAME!r} needs the ckksml-engine package, which is experimental: "
                          "pip install git+https://github.com/enkando/ckksml-engine") from exc


@lru_cache(maxsize=256)
def _choose(rings: tuple[int, ...], depth: int, scale: int, first_mod: int, security: int | None):
    return package().ckks.choose(list(rings), depth, scale, first_mod, security)


class EngineLibrary(CKKSLibrary):
    name = NAME
    distribution = NAME
    security_levels = frozenset(SECURITY)

    def load(self):
        module = package()
        threads = os.environ.get("CKKSML_NUM_THREADS")
        if threads:
            module.ckks.set_threads(int(threads))
        return module

    def version(self) -> str:
        return package().__version__

    def check_params(self, params: CKKSParams) -> None:
        super().check_params(params)
        unsupported = []
        if params.scaling_technique != "FLEXIBLEAUTO":
            unsupported.append(f"scaling_technique={params.scaling_technique!r} (the engine works like FLEXIBLEAUTO)")
        if params.key_switch_technique != "HYBRID":
            unsupported.append(f"key_switch_technique={params.key_switch_technique!r} (the engine uses HYBRID)")
        if params.num_large_digits is not None:
            unsupported.append("num_large_digits (the engine chooses it)")
        if params.secret_key_dist != "UNIFORM_TERNARY":
            unsupported.append(f"secret_key_dist={params.secret_key_dist!r}")
        if params.scaling_mod_size != "auto" and int(params.scaling_mod_size) > MAX_SCALE_BITS:
            unsupported.append(f"scaling_mod_size={params.scaling_mod_size} (at most {MAX_SCALE_BITS})")
        if params.batch_size is not None and params.batch_size & (params.batch_size - 1):
            unsupported.append(f"batch_size={params.batch_size} (a power of two)")
        if unsupported:
            raise ValueError(f"The {NAME} backend does not support " + "; ".join(unsupported)
                             + ". Use the default values, or backend='openfhe'.")

    def current_threads(self) -> int:
        return int(package().ckks.threads())

    def set_threads(self, n: int | None) -> None:
        package().ckks.set_threads(int(n or 0))

    def layout(self, params: CKKSParams, depth: int, scale: int) -> tuple[int, int] | None:
        """(ring dimension, number of special primes) of the secure parameters with the cheapest products."""
        if params.ring_dim is not None:
            rings: tuple[int, ...] = (int(params.ring_dim),)
        else:
            rings = tuple(n for n in RING_DIMS if n >= 2 * int(params.batch_size or 1))
        return _choose(rings, int(depth), int(scale), int(params.first_mod_size), SECURITY[params.security_level])

    def ring_dim(self, params: CKKSParams, depth: int, scale: int) -> int | None:
        found = self.layout(params, depth, scale)
        return None if found is None else found[0]

    def new_context(self, params: CKKSParams, depth: int, scale: int,
                    bootstrap: dict[str, int] | None = None) -> EngineContext:
        found = self.layout(params, depth, scale)
        if found is None:
            raise ValueError(f"No secure {NAME} ring for depth={depth} and scale={scale} bits at security "
                             f"{params.security_level}")
        n, special = found
        slots = int(params.batch_size or n // 2)
        if slots > n // 2:
            raise ValueError(f"batch_size={params.batch_size} is larger than N/2 = {n // 2}")
        return EngineContext(self, n, int(depth), int(scale), int(params.first_mod_size), special, slots)

    def load_context(self, data: bytes, slots: int | None = None) -> LibraryContext:
        from ...engine import LinearContext

        if data.startswith(LINEAR_CLIENT):
            return LinearContext(self, spec=data[len(LINEAR_CLIENT):])
        if data.startswith(LINEAR_SERVER):
            return LinearContext(self, server=data[len(LINEAR_SERVER):])
        if not data.startswith(_MAGIC):
            raise ValueError("Not a ckksml-engine context")
        (size,) = struct.unpack_from("<Q", data, len(_MAGIC))
        start = len(_MAGIC) + 8
        h = json.loads(data[start:start + size])
        return EngineContext(self, int(h["ring_dim"]), int(h["depth"]), int(h["scale_bits"]), int(h["first_mod_bits"]),
                             int(h["special_primes"]), int(slots or h["slots"]))


class EngineContext(LibraryContext):
    separate_rotation_keys = False

    def __init__(self, library: EngineLibrary, ring_dim: int, depth: int, scale_bits: int, first_mod_bits: int,
                 special_primes: int, slots: int):
        self.library = library
        self.ring_dim, self.depth, self.scale_bits = ring_dim, depth, scale_bits
        self.first_mod_bits, self.special_primes = first_mod_bits, special_primes
        self.slots, self.full_slots = slots, ring_dim // 2
        if self.full_slots % slots:
            raise ValueError(f"slots={slots} must divide N/2 = {self.full_slots}")
        self.engine = package().ckks.Context(ring_dim, depth, scale_bits, first_mod_bits, special_primes)
        self.evaluation_keys = None

    def full(self, vec) -> np.ndarray:
        """A vector of ``slots`` values (zero-padded), repeated to fill the N/2 slots."""
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if len(arr) > self.slots:
            raise ValueError(f"vector of length {len(arr)} does not fit in {self.slots} slots")
        v = np.zeros(self.slots)
        v[:len(arr)] = arr
        return np.tile(v, self.full_slots // self.slots) if self.slots < self.full_slots else v

    # ------------------------------------------------------------------ keys
    def estimate_key_bytes(self, n_rotations: int) -> int:
        return (1 + int(n_rotations)) * self.engine.bytes_per_key * 2 * 64 // 50   # both halves, in 64-bit words

    def keygen(self, rotations: Sequence[int]) -> None:
        steps = sorted({int(r) % self.slots for r in rotations} - {0})
        self.secret_key = self.engine.secret_key()
        self.public_key = True                          # encryption uses the secret key; there is no public one
        self.evaluation_keys = self.engine.evaluation_keys(self.secret_key, steps)

    # ------------------------------------------------------------------ client
    def encrypt(self, vec: np.ndarray):
        return self.engine.encrypt(self.secret_key, self.full(vec))

    def decrypt(self, ct, length: int | None = None) -> np.ndarray:
        return self.engine.decrypt(self.secret_key, ct)[: self.slots if length is None else int(length)].copy()

    # ------------------------------------------------------------------ server
    def evaluator(self) -> EngineBackend:
        return EngineBackend(self)

    # ------------------------------------------------------------------ serialization
    def save_context(self) -> bytes:
        h = json.dumps({"ring_dim": self.ring_dim, "depth": self.depth, "scale_bits": self.scale_bits,
                        "first_mod_bits": self.first_mod_bits, "special_primes": self.special_primes,
                        "slots": self.slots}).encode()
        return _MAGIC + struct.pack("<Q", len(h)) + h

    def save_public_key(self) -> bytes:
        return b""

    def save_secret_key(self) -> bytes:
        return self.secret_key.to_bytes()

    def load_keys(self, public_key: bytes, secret_key: bytes) -> None:
        self.secret_key, self.public_key = self.engine.load_secret_key(bytes(secret_key)), True

    def save_evaluation_keys(self) -> list[bytes]:
        return [self.evaluation_keys.to_bytes()]

    def load_evaluation_keys(self, blobs: Sequence[bytes]) -> None:
        self.evaluation_keys = self.engine.load_evaluation_keys(bytes(blobs[0]))

    def save_ciphertext(self, ct) -> bytes:
        return ct.to_bytes()

    def load_ciphertext(self, data: bytes):
        return self.engine.load_ciphertext(bytes(data))

    def key_sizes(self) -> dict[str, int]:
        one, rotations = self.engine.bytes_per_key, len(self.evaluation_keys.steps())
        out = {"relin_key_bytes": one, "public_key_bytes": 0, "eval_keys_bytes": (1 + rotations) * one}
        if rotations:
            out["rotation_keys_bytes"] = rotations * one
        return out


class EngineBackend(Backend):
    """Runs a program on the engine's ciphertexts (server side: needs only the evaluation keys)."""

    name = "execute"

    def __init__(self, ctx: EngineContext, max_cache_bytes: int | None = None):
        super().__init__(ctx.slots)
        self.ctx, self.engine = ctx, ctx.engine
        self._cache = PlaintextCache(max_cache_bytes)

    @staticmethod
    def level(ct) -> int:
        return ct.level

    def _plain(self, value: np.ndarray, level: int):
        """An encoded vector, cached by identity."""
        key = (id(value), level)
        pt = self._cache.get(key, value)
        if pt is None:
            self.ops["encode"] += 1
            pt = self.engine.encode(self.ctx.full(value), level)
            self._cache.put(key, pt, pt.nbytes, value)
        return pt

    @staticmethod
    def _constant(c):
        s = _scalar_of(c)
        return s if s is not None else np.asarray(c, dtype=np.float64)

    def add(self, a, b):
        self.ops["add"] += 1
        if not _is_const(b):
            return self.engine.add(a, b)
        c = self._constant(b)
        if isinstance(c, np.ndarray):
            return self.engine.add_plain(a, self._plain(c, a.level))
        return a if c == 0.0 else self.engine.add_number(a, float(c))

    def sub(self, a, b):
        if _is_const(b):
            return self.add(a, -np.asarray(b, dtype=np.float64))
        self.ops["add"] += 1
        return self.engine.sub(a, b)

    def neg(self, a):
        return self.engine.neg(a)

    def mul(self, a, b):
        self.ops["mul"] += 1
        if not _is_const(b):
            self.ops["mul_ct"] += 1
            return self.engine.sum_of_products(self.ctx.evaluation_keys, [(a, b)])
        c = self._constant(b)
        if isinstance(c, np.ndarray):
            return self.engine.weighted_sum([a], [self._plain(c, a.level)], a.level)
        if c == 1.0:
            return a
        return self.neg(a) if c == -1.0 else self.engine.weighted_sum([a], [float(c)], a.level)

    def wsum(self, values, weights, bias=None):
        self.ops["wsum"] += 1
        values = list(values)
        out = self.engine.weighted_sum(values, [float(w) for w in weights], min(v.level for v in values))
        return out if bias is None else self.add(out, bias)

    def rotate(self, a, k):
        k = int(k) % self.slots
        if k == 0:
            return a
        self.rotations.add(k)
        self.ops["rotate"] += 1
        return self.engine.rotate(self.ctx.evaluation_keys, a, k)
