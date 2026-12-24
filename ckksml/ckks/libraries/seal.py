"""Microsoft SEAL, through the ``seal-python`` bindings (wheels for Linux x86-64, macOS on Apple silicon, Windows).

SEAL gives the CKKS primitives and leaves the rest to the application, which this module provides:

* Modulus chain. SEAL takes the primes from the application. The data primes are chosen from the top level down,
  each the free prime (= 1 mod 2N) nearest to the scale of its level, and the scale of the level below is
  Delta_{l-1} = Delta_l^2 / q_l. Every ciphertext at level l has exactly the scale Delta_l, as in OpenFHE's
  FLEXIBLEAUTO, and the scales stay within about 1e-6 of 2^scale. The first prime q0 and the special prime of key
  switching are the largest primes below 2^first_mod_size and 2^60.
* Levels and scales. Operands at different levels are brought to the lower one by dropping primes and one
  multiplication by 1 at a chosen scale, which costs no level the depth analysis does not count.
* Polynomials. SEAL has no polynomial evaluator: the generic baby-step giant-step algorithms of ``Backend`` are used,
  and the depth analysis runs the same code.
* Fewer slots than N/2. SEAL always packs N/2 slots; a smaller ``batch_size`` is emulated by repeating the vector, so
  that rotations act modulo ``batch_size``, as OpenFHE's sparse packing does.

Limits: rings up to 2^15 for the HE standard (about 20 levels of 40 bits), classical security levels only, one
thread, no bootstrapping. Models that need more depth fail at ``compile`` with a message that suggests OpenFHE.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from ..backend import Backend, _is_const, _scalar_of
from ..params import CKKSParams
from .base import CKKSLibrary, LibraryContext

SECURITY = {"128_classic": "tc128", "192_classic": "tc192", "256_classic": "tc256", "none": "none"}
RING_DIMS = (2048, 4096, 8192, 16384, 32768)
SPECIAL_PRIME_BITS = 60
# SEAL switches keys with one special prime, so an evaluation key holds L x (L + 1) polynomials for L data primes:
# at N = 2^15 a rotation key takes about 1.7 GB with 57 primes, against 0.2 GB with 21. The secure 2^15 ring allows
# about 20 levels of 40 bits; this cap applies the same limit to the insecure test parameters (security "none").
MAX_DEPTH = 24
_MAGIC = b"CKKSML-SEAL1\n"

_seal = None


def _module():
    global _seal
    if _seal is None:
        try:
            import seal
        except ImportError as exc:
            raise ImportError("The seal backend needs Microsoft SEAL's Python bindings: pip install seal-python "
                              "(wheels for Linux x86-64, macOS on Apple silicon and Windows, CPython 3.8 to 3.14)"
                              ) from exc
        _seal = seal
    return _seal


# ----------------------------------------------------------------------------- primes
_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24 (all 64-bit integers)."""
    if n < 2:
        return False
    for p in _MR_BASES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _largest_prime_below(bound: int, step: int, used: set[int]) -> int:
    """Largest prime q = 1 mod step with q < bound, not in ``used``."""
    q = (bound - 1) // step * step + 1
    while q >= bound:
        q -= step
    while q > step:
        if q not in used and _is_prime(q):
            return q
        q -= step
    raise ValueError(f"no prime = 1 mod {step} below {bound}")


def _nearest_prime(target: float, step: int, used: set[int]) -> int:
    """The prime q = 1 mod step nearest to ``target``, not in ``used``."""
    base = int(round((target - 1) / step)) * step + 1
    for k in range(0, 1 << 20):
        for q in ((base + k * step, base - k * step) if k else (base,)):
            if q > step and q not in used and _is_prime(q):
                return q
    raise ValueError(f"no prime = 1 mod {step} near {target:.4g}")


@lru_cache(maxsize=256)
def _chain(ring_dim: int, depth: int, scale_bits: int,
           first_mod_bits: int) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """(primes, scales): primes = (q0, q1, ..., q_depth, special); scales[l] = Delta_l of level l (0..depth)."""
    step = 2 * ring_dim
    used: set[int] = set()
    special = _largest_prime_below(1 << SPECIAL_PRIME_BITS, step, used)
    used.add(special)
    q0 = _largest_prime_below(1 << first_mod_bits, step, used)
    used.add(q0)
    scales = [0.0] * (depth + 1)
    data = [0] * (depth + 1)
    scales[depth] = float(2 ** scale_bits)
    for level in range(depth, 0, -1):
        q = _nearest_prime(scales[level], step, used)
        used.add(q)
        data[level] = q
        scales[level - 1] = scales[level] * scales[level] / q
    data[0] = q0
    return tuple(data) + (special,), tuple(scales)


def _bits(primes: Sequence[int]) -> int:
    product = 1
    for q in primes:
        product *= q
    return product.bit_length()


# ----------------------------------------------------------------------------- library
class SEALLibrary(CKKSLibrary):
    name = "seal"
    distribution = "seal-python"
    security_levels = frozenset(SECURITY)

    def load(self):
        return _module()

    def version(self) -> str:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("seal-python")
        except PackageNotFoundError:
            return "unknown"

    def check_params(self, params: CKKSParams) -> None:
        super().check_params(params)
        unsupported = []
        if params.scaling_technique != "FLEXIBLEAUTO":
            unsupported.append(f"scaling_technique={params.scaling_technique!r} (SEAL works like FLEXIBLEAUTO)")
        if params.key_switch_technique != "HYBRID" or params.num_large_digits is not None:
            unsupported.append("key_switch_technique / num_large_digits (SEAL uses one special prime)")
        if params.secret_key_dist != "UNIFORM_TERNARY":
            unsupported.append(f"secret_key_dist={params.secret_key_dist!r}")
        if params.first_mod_size > SPECIAL_PRIME_BITS:
            unsupported.append(f"first_mod_size={params.first_mod_size} (at most {SPECIAL_PRIME_BITS})")
        if params.batch_size is not None and (params.batch_size & (params.batch_size - 1)):
            unsupported.append(f"batch_size={params.batch_size} (a power of two)")
        if unsupported:
            raise ValueError("The seal backend does not support " + "; ".join(unsupported)
                             + ". Use the default values, or backend='openfhe'.")

    def _candidates(self, params: CKKSParams) -> tuple[int, ...]:
        if params.ring_dim is not None:
            return (int(params.ring_dim),)
        least = 2 * int(params.batch_size or 1)
        return tuple(n for n in RING_DIMS if n >= least)

    def ring_dim(self, params: CKKSParams, depth: int, scale: int) -> int | None:
        if depth > MAX_DEPTH:
            return None
        seal = _module()
        sec = getattr(seal.sec_level_type, SECURITY[params.security_level])
        for n in self._candidates(params):
            if n & (n - 1) or not 1024 <= n <= 32768 or scale <= (2 * n).bit_length():
                continue
            try:
                primes, _ = _chain(n, int(depth), int(scale), int(params.first_mod_size))
            except ValueError:
                continue
            if params.security_level != "none" and _bits(primes) > seal.CoeffModulus.MaxBitCount(n, sec):
                continue
            return n
        return None

    def new_context(self, params: CKKSParams, depth: int, scale: int) -> SEALContext:
        n = self.ring_dim(params, depth, scale)
        if n is None:
            raise ValueError(f"No secure SEAL ring for depth={depth} and scale={scale} bits at security "
                             f"{params.security_level}")
        slots = int(params.batch_size or n // 2)
        if slots > n // 2:
            raise ValueError(f"batch_size={params.batch_size} is larger than N/2 = {n // 2}")
        return SEALContext(self, n, int(depth), int(scale), int(params.first_mod_size), params.security_level, slots)

    def load_context(self, data: bytes, slots: int | None = None) -> SEALContext:
        if not data.startswith(_MAGIC):
            raise ValueError("Not a ckksml SEAL context")
        (hl,) = struct.unpack_from("<Q", data, len(_MAGIC))
        start = len(_MAGIC) + 8
        h = json.loads(data[start:start + hl])
        return SEALContext(self, int(h["ring_dim"]), int(h["depth"]), int(h["scale_bits"]), int(h["first_mod_bits"]),
                           str(h["security_level"]), int(slots or h["slots"]))


class SEALContext(LibraryContext):
    def __init__(self, library: SEALLibrary, ring_dim: int, depth: int, scale_bits: int, first_mod_bits: int,
                 security_level: str, slots: int):
        seal = _module()
        self.library = library
        self.ring_dim, self.depth, self.scale_bits = int(ring_dim), int(depth), int(scale_bits)
        self.first_mod_bits, self.security_level = int(first_mod_bits), security_level
        self.slots = int(slots)
        self.full_slots = self.ring_dim // 2
        if self.full_slots % self.slots:
            raise ValueError(f"slots={self.slots} must divide N/2 = {self.full_slots}")
        primes, self.scales = _chain(self.ring_dim, self.depth, self.scale_bits, self.first_mod_bits)
        self.primes = primes[:-1]  # data primes q0..q_depth
        parms = seal.EncryptionParameters(seal.scheme_type.ckks)
        parms.set_poly_modulus_degree(self.ring_dim)
        parms.set_coeff_modulus([seal.Modulus(q) for q in primes])
        self.context = seal.SEALContext(parms, True, getattr(seal.sec_level_type, SECURITY[security_level]))
        if not self.context.parameters_set():
            raise ValueError(f"SEAL refused the parameters: {self.context.parameter_error_message()}")
        self.encoder = seal.CKKSEncoder(self.context)
        self.engine = seal.Evaluator(self.context)
        self.parms_ids: dict[int, object] = {}
        data = self.context.first_context_data()
        while data is not None:
            self.parms_ids[int(data.chain_index())] = data.parms_id()
            data = data.next_context_data()
        if max(self.parms_ids) != self.depth:
            raise RuntimeError("unexpected SEAL modulus chain")
        self.public_key = self.secret_key = None
        self.relin_keys = self.galois_keys = None
        self._encryptor = self._decryptor = None
        self._rotations: list[int] = []

    # ------------------------------------------------------------------ helpers
    def _full(self, vec) -> np.ndarray:
        """A vector of ``slots`` values (zero-padded), repeated to fill the N/2 slots of SEAL."""
        v = np.zeros(self.slots)
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if len(arr) > self.slots:
            raise ValueError(f"vector of length {len(arr)} does not fit in {self.slots} slots")
        v[:len(arr)] = arr
        return np.tile(v, self.full_slots // self.slots) if self.slots < self.full_slots else v

    def encode(self, values, level: int, scale: float):
        """A plaintext at ``level`` and ``scale`` (a scalar fills every slot)."""
        if np.isscalar(values):
            pt = self.encoder.encode(float(values), float(scale))
        else:
            pt = self.encoder.encode(self._full(values), float(scale))
        if level != self.depth:
            self.engine.mod_switch_to_inplace(pt, self.parms_ids[level])
        return pt

    # ------------------------------------------------------------------ keys
    def keygen(self, rotations: Sequence[int]) -> None:
        seal = _module()
        kg = seal.KeyGenerator(self.context)
        self.secret_key = kg.secret_key()
        self.public_key = kg.create_public_key()
        self.relin_keys = kg.create_relin_keys()
        self._rotations = sorted({int(r) % self.slots for r in rotations} - {0})
        self.galois_keys = None
        if self._rotations:
            self.galois_keys = seal.GaloisKeys()
            kg.create_galois_keys(self._rotations, self.galois_keys)
        self._encryptor = self._decryptor = None

    def _enc(self):
        if self._encryptor is None:
            self._encryptor = _module().Encryptor(self.context, self.public_key)
        return self._encryptor

    def _dec(self):
        if self._decryptor is None:
            self._decryptor = _module().Decryptor(self.context, self.secret_key)
        return self._decryptor

    # ------------------------------------------------------------------ client
    def encrypt(self, vec: np.ndarray):
        return self._enc().encrypt(self.encode(np.asarray(vec, dtype=np.float64), self.depth, self.scales[self.depth]))

    def decrypt(self, ct, length: int | None = None) -> np.ndarray:
        values = np.asarray(self.encoder.decode(self._dec().decrypt(ct)), dtype=np.float64)
        return values[: self.slots if length is None else int(length)]

    # ------------------------------------------------------------------ server
    def evaluator(self) -> SEALBackend:
        return SEALBackend(self)

    # ------------------------------------------------------------------ serialization
    def save_context(self) -> bytes:
        h = json.dumps({"ring_dim": self.ring_dim, "depth": self.depth, "scale_bits": self.scale_bits,
                        "first_mod_bits": self.first_mod_bits, "security_level": self.security_level,
                        "slots": self.slots}).encode()
        return _MAGIC + struct.pack("<Q", len(h)) + h

    def save_public_key(self) -> bytes:
        return bytes(self.public_key.to_string())

    def save_secret_key(self) -> bytes:
        return bytes(self.secret_key.to_string())

    def load_keys(self, public_key: bytes, secret_key: bytes) -> None:
        self.public_key = self.context.from_public_str(public_key)
        self.secret_key = self.context.from_secret_str(secret_key)
        self._encryptor = self._decryptor = None

    def save_evaluation_keys(self) -> list[bytes]:
        blobs = [bytes(self.relin_keys.to_string())]
        if self.galois_keys is not None:
            blobs.append(bytes(self.galois_keys.to_string()))
        return blobs

    def load_evaluation_keys(self, blobs: Sequence[bytes]) -> None:
        self.relin_keys = self.context.from_relin_str(bytes(blobs[0]))
        self.galois_keys = self.context.from_galois_str(bytes(blobs[1])) if len(blobs) > 1 else None

    def save_ciphertext(self, ct) -> bytes:
        return bytes(ct.to_string())

    def load_ciphertext(self, data: bytes):
        return self.context.from_cipher_str(bytes(data))


# ----------------------------------------------------------------------------- evaluator
class SEALBackend(Backend):
    """Runs the program on SEAL ciphertexts (server side: needs only the evaluation keys)."""

    name = "execute"

    def __init__(self, ctx: SEALContext, max_cached_plaintexts: int = 256):
        super().__init__(ctx.slots)
        self.ctx = ctx
        self.engine = ctx.engine
        self.scales = ctx.scales
        self._pt_cache: dict = {}
        self._max_cached = max_cached_plaintexts

    # ------------------------------------------------------------------ levels and scales
    @staticmethod
    def level(ct) -> int:
        return int(ct.coeff_modulus_size()) - 1

    def _rescale(self, ct):
        level = self.level(ct)
        if level == 0:
            raise RuntimeError("The SEAL ciphertext has no level left; the compiled depth is too small "
                               "(please report it)")
        self.engine.rescale_to_next_inplace(ct)
        ct.scale(self.scales[level - 1])
        return ct

    def _drop_to(self, ct, level: int):
        """``ct`` at a lower ``level``, with the exact scale of that level."""
        current = self.level(ct)
        if current == level:
            return ct
        if current < level:
            raise RuntimeError("cannot raise the level of a ciphertext")
        if current > level + 1:
            ct = self.engine.mod_switch_to(ct, self.ctx.parms_ids[level + 1])
        one = self._plain(1.0, level + 1, self.scales[level] * self.ctx.primes[level + 1] / self.scales[current])
        ct = self.engine.multiply_plain(ct, one)
        self.engine.rescale_to_next_inplace(ct)
        ct.scale(self.scales[level])
        return ct

    def _align(self, a, b):
        la, lb = self.level(a), self.level(b)
        if la == lb:
            return a, b
        if la > lb:
            return self._drop_to(a, lb), b
        return a, self._drop_to(b, la)

    def _plain(self, value, level: int, scale: float):
        """An encoded constant (scalar or vector of ``slots``), cached: scalars by value, vectors by identity."""
        if isinstance(value, np.ndarray):
            key = ("v", id(value), level, scale)
            entry = self._pt_cache.get(key)
            if entry is not None and entry[0] is value:
                return entry[1]
        else:
            key = ("s", float(value), level, scale)
            entry = self._pt_cache.get(key)
            if entry is not None:
                return entry[1]
        self.ops["encode"] += 1
        pt = self.ctx.encode(value, level, scale)
        if len(self._pt_cache) >= self._max_cached:
            self._pt_cache.pop(next(iter(self._pt_cache)))
        self._pt_cache[key] = (value, pt)
        return pt

    def _constant(self, c):
        s = _scalar_of(c)
        return s if s is not None else np.asarray(c, dtype=np.float64)

    def _negligible(self, c, level: int) -> bool:
        """True if the constant encodes to zero at ``level`` (every |c| * Delta_l below 1/2): SEAL refuses the
        exactly-zero ("transparent") ciphertext a multiplication by it would give."""
        return float(np.max(np.abs(c))) * self.scales[level] < 0.5

    # ------------------------------------------------------------------ primitives
    def add(self, a, b):
        self.ops["add"] += 1
        if _is_const(b):
            c = self._constant(b)
            if not isinstance(c, np.ndarray) and c == 0.0:
                return a
            level = self.level(a)
            return self.engine.add_plain(a, self._plain(c, level, self.scales[level]))
        a, b = self._align(a, b)
        return self.engine.add(a, b)

    def sub(self, a, b):
        self.ops["add"] += 1
        if _is_const(b):
            c = self._constant(b)
            if not isinstance(c, np.ndarray) and c == 0.0:
                return a
            level = self.level(a)
            return self.engine.sub_plain(a, self._plain(c, level, self.scales[level]))
        a, b = self._align(a, b)
        return self.engine.sub(a, b)

    def neg(self, a):
        return self.engine.negate(a)

    def mul(self, a, b):
        self.ops["mul"] += 1
        if _is_const(b):
            c = self._constant(b)
            level = self.level(a)
            if not isinstance(c, np.ndarray):
                if c == 1.0:
                    return a
                if c == -1.0:
                    return self.engine.negate(a)
            if self._negligible(c, level):
                # SEAL refuses ciphertexts that are exactly zero ("transparent"); a factor of a few units
                # in the last place of the scale gives an encryption of ~1e-11 * a instead.
                c = 8.0 / self.scales[level]
            ct = self.engine.multiply_plain(a, self._plain(c, level, self.scales[level]))
            return self._rescale(ct)
        self.ops["mul_ct"] += 1
        if a is b:
            ct = self.engine.square(a)
        else:
            a, b = self._align(a, b)
            ct = self.engine.multiply(a, b)
        self.engine.relinearize_inplace(ct, self.ctx.relin_keys)
        return self._rescale(ct)

    def wsum(self, values, weights, bias=None):
        self.ops["wsum"] += 1
        level = min(self.level(v) for v in values)
        pairs = [(v, float(w)) for v, w in zip(values, weights) if not self._negligible(w, level)]
        if not pairs:
            out = self.mul(values[0], 0.0)
        elif len(pairs) == 1:
            out = self.mul(pairs[0][0], pairs[0][1])
        else:
            level = min(self.level(v) for v, _ in pairs)
            scale = self.scales[level]
            acc = None
            for v, w in pairs:
                term = self.engine.multiply_plain(self._drop_to(v, level), self._plain(w, level, scale))
                if acc is None:
                    acc = term
                else:
                    self.engine.add_inplace(acc, term)
            out = self._rescale(acc)
        if bias is not None:
            out = self.add(out, bias)
        return out

    def rotate(self, a, k):
        k = int(k) % self.slots
        if k == 0:
            return a
        self.rotations.add(k)
        self.ops["rotate"] += 1
        if self.ctx.galois_keys is None:
            raise RuntimeError("no rotation keys were loaded")
        return self.engine.rotate_vector(a, k, self.ctx.galois_keys)

    def sum(self, values):
        values = list(values)
        if len(values) == 1:
            return values[0]
        level = min(self.level(v) for v in values)
        acc = self.engine.add(self._drop_to(values[0], level), self._drop_to(values[1], level))
        for v in values[2:]:
            self.engine.add_inplace(acc, self._drop_to(v, level))
        self.ops["add"] += len(values) - 1
        return acc
