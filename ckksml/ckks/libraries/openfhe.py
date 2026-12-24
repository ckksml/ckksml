"""OpenFHE (``ckksml-openfhe`` or the official ``openfhe`` package): the default library, and the reference.

OpenFHE chooses the modulus chain from the depth, the scale and the security level, rescales automatically
(FLEXIBLEAUTO), and evaluates Chebyshev series with the Paterson-Stockmeyer algorithm; the depth of its primitives is
measured once per (OpenFHE build, scaling technique) on a tiny insecure context and cached on disk.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from ..._openfhe import DISTRIBUTION
from ..._openfhe import openfhe as o
from ..._threads import current_threads, set_num_threads
from ..approx import DEPTH_OPTIMAL_DEGREES, chebyshev_coefficients, power_to_cheb
from ..backend import Backend, _is_const, _scalar_of
from ..params import CKKSParams
from .base import CKKSLibrary, LibraryContext

SECURITY_LEVELS = {
    "128_classic": o.SecurityLevel.HEStd_128_classic,
    "192_classic": o.SecurityLevel.HEStd_192_classic,
    "256_classic": o.SecurityLevel.HEStd_256_classic,
    "128_quantum": o.SecurityLevel.HEStd_128_quantum,
    "192_quantum": o.SecurityLevel.HEStd_192_quantum,
    "256_quantum": o.SecurityLevel.HEStd_256_quantum,
    "none": o.SecurityLevel.HEStd_NotSet,
}

SCALING_TECHNIQUES = {
    "FLEXIBLEAUTO": o.ScalingTechnique.FLEXIBLEAUTO,
    "FLEXIBLEAUTOEXT": o.ScalingTechnique.FLEXIBLEAUTOEXT,
    "FIXEDAUTO": o.ScalingTechnique.FIXEDAUTO,
}

KEY_SWITCH_TECHNIQUES = {"HYBRID": o.KeySwitchTechnique.HYBRID, "BV": o.KeySwitchTechnique.BV}

SECRET_KEY_DISTS = {
    "UNIFORM_TERNARY": o.SecretKeyDist.UNIFORM_TERNARY,
    "SPARSE_TERNARY": o.SecretKeyDist.SPARSE_TERNARY,
    "GAUSSIAN": o.SecretKeyDist.GAUSSIAN,
}


# ----------------------------------------------------------------------------- contexts
def _features(cc):
    for f in (o.PKESchemeFeature.PKE, o.PKESchemeFeature.KEYSWITCH, o.PKESchemeFeature.LEVELEDSHE,
              o.PKESchemeFeature.ADVANCEDSHE):
        cc.Enable(f)


def _make_params(params: CKKSParams, depth: int, scale: int) -> o.CCParamsCKKSRNS:
    p = o.CCParamsCKKSRNS()
    p.SetSecurityLevel(SECURITY_LEVELS[params.security_level])
    if params.ring_dim is not None:
        p.SetRingDim(int(params.ring_dim))
    p.SetMultiplicativeDepth(int(depth))
    p.SetScalingModSize(int(scale))
    p.SetFirstModSize(int(params.first_mod_size))
    p.SetScalingTechnique(SCALING_TECHNIQUES[params.scaling_technique])
    p.SetKeySwitchTechnique(KEY_SWITCH_TECHNIQUES[params.key_switch_technique])
    p.SetSecretKeyDist(SECRET_KEY_DISTS[params.secret_key_dist])
    if params.num_large_digits is not None:
        p.SetNumLargeDigits(int(params.num_large_digits))
    if params.batch_size is not None:
        p.SetBatchSize(int(params.batch_size))
    return p


def _param_key(params: CKKSParams) -> tuple:
    d = params.to_dict()
    d.pop("extra", None)
    d["scale_candidates"] = tuple(d["scale_candidates"])
    return tuple(sorted(d.items()))


# The last crypto context built to read a ring dimension, reused when the same parameters are chosen
# (building a context for N = 2^16 or 2^17 takes seconds).
_LAST_CONTEXT: dict[tuple, object] = {}


@lru_cache(maxsize=256)
def _ring_dim_for(param_key: tuple, depth: int, scale: int) -> int:
    params = CKKSParams(**dict(param_key))
    cc = o.GenCryptoContext(_make_params(params, depth, scale))
    _LAST_CONTEXT.clear()
    _LAST_CONTEXT[(param_key, depth, scale)] = cc
    return int(cc.GetRingDimension())


# ----------------------------------------------------------------------------- depth table
def _probe_context(scaling_technique):
    p = o.CCParamsCKKSRNS()
    p.SetSecurityLevel(o.SecurityLevel.HEStd_NotSet)
    p.SetRingDim(1 << 11)
    p.SetMultiplicativeDepth(12)  # each primitive is measured alone: it never needs more than ~9
    p.SetScalingModSize(40)
    p.SetFirstModSize(60)
    p.SetScalingTechnique(scaling_technique)
    cc = o.GenCryptoContext(p)
    _features(cc)
    kp = cc.KeyGen()
    cc.EvalMultKeyGen(kp.secretKey)
    return cc, kp


def _need(ct) -> int:
    """Levels consumed so far (includes a pending lazy rescale under FLEXIBLEAUTO)."""
    return ct.GetLevel() + ct.GetNoiseScaleDeg() - 1


def _cache_file(technique: str) -> str:
    v = getattr(o, "__version__", "unknown")
    base = os.environ.get("CKKSML_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "ckksml"))
    return os.path.join(base, f"depth_table_{DISTRIBUTION}-{v}_{technique}.json")


@cache
def measured_depth_table(scaling_technique_name: str = "FLEXIBLEAUTO") -> dict[str, object]:
    """Measure the depth of every polynomial primitive the compiler uses, for one scaling technique.

    Measured once per (OpenFHE build, technique) on a tiny insecure context and cached on disk
    (``~/.cache/ckksml``). Chebyshev depths are measured up to degree 119 (the table is +1 level per
    doubling of the degree, which ``cheb_depth`` extrapolates).
    """
    path = _cache_file(scaling_technique_name)
    if os.path.exists(path):
        with open(path) as fh:
            d = json.load(fh)
        if "cheb_unit" in d:          # a table without it is measured again
            return {"offset": d["offset"], "cheb": {int(k): v for k, v in d["cheb"].items()},
                    "poly": {int(k): v for k, v in d["poly"].items()},
                    "cheb_unit": {int(k): v for k, v in d["cheb_unit"].items()}}
    cc, kp = _probe_context(SCALING_TECHNIQUES[scaling_technique_name])
    x = np.linspace(-0.9, 0.9, cc.GetRingDimension() // 2)
    ct = cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext(x))
    offset = _need(cc.EvalMult(ct, 0.5)) - 1  # 1 for FLEXIBLEAUTOEXT, 0 otherwise
    cheb = {}
    for d in DEPTH_OPTIMAL_DEGREES[:5]:
        coeffs = chebyshev_coefficients(np.tanh, -1.0, 2.0, d)  # non-symmetric: includes affine map
        cheb[d] = _need(cc.EvalChebyshevSeries(ct, coeffs, -1.0, 2.0)) - offset
    poly = {}
    for d in range(1, 16):
        coeffs = [0.0] + [0.1] * d
        poly[d] = _need(cc.EvalPoly(ct, coeffs)) - offset
    cheb_unit = {}                    # Chebyshev series on [-1, 1] (no affine map): composite sign stages
    for d in range(1, 16):
        coeffs = [0.1] * (d + 1)
        cheb_unit[d] = _need(cc.EvalChebyshevSeries(ct, coeffs, -1.0, 1.0)) - offset
    table = {"offset": offset, "cheb": cheb, "poly": poly, "cheb_unit": cheb_unit}
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(table, fh)
    except OSError:
        pass
    return table


# ----------------------------------------------------------------------------- serialization
def _write_bytes(write) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "obj.bin")
        if write(path) is False:
            raise RuntimeError("OpenFHE serialization failed")
        return Path(path).read_bytes()


def _read_bytes(data: bytes, read):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "obj.bin")
        Path(path).write_bytes(data)
        out = read(path)
    if isinstance(out, tuple):  # (object, success) in openfhe-python
        obj, ok = out
        if not ok:
            raise RuntimeError("OpenFHE deserialization failed")
        return obj
    if out is False:
        raise RuntimeError("OpenFHE deserialization failed")
    return out


def _load_eval_key(blob: bytes, read):
    """OpenFHE stores evaluation keys in a process-wide map keyed by the secret key's tag and refuses
    to insert a second vector for a tag already present. That only happens when keys of the *same*
    secret key were already loaded in this process (e.g. client and server in one process), in
    which case they are identical and can be reused."""
    try:
        _read_bytes(blob, read)
    except RuntimeError as e:
        if "key vector for the given keyTag" not in str(e) and "already" not in str(e):
            raise


# ----------------------------------------------------------------------------- library
class OpenFHELibrary(CKKSLibrary):
    name = "openfhe"
    distribution = DISTRIBUTION
    security_levels = frozenset(SECURITY_LEVELS)

    def load(self):
        return o

    def version(self) -> str:
        return str(getattr(o, "__version__", "unknown"))

    def depth_offset(self, params: CKKSParams) -> int:
        return int(measured_depth_table(params.scaling_technique)["offset"])

    def depth_table(self, params: CKKSParams) -> dict:
        return measured_depth_table(params.scaling_technique)

    def measured_depth_table(self, technique: str = "FLEXIBLEAUTO") -> dict:
        return measured_depth_table(technique)

    def ring_dim(self, params: CKKSParams, depth: int, scale: int) -> int | None:
        try:
            return _ring_dim_for(_param_key(params), int(depth), int(scale))
        except Exception:  # noqa: BLE001 - modulus too large for any ring at this security level
            return None

    def new_context(self, params: CKKSParams, depth: int, scale: int) -> OpenFHEContext:
        cc = _LAST_CONTEXT.pop((_param_key(params), int(depth), int(scale)), None)
        if cc is None:
            cc = o.GenCryptoContext(_make_params(params, depth, scale))
        _features(cc)
        ring_dim = int(cc.GetRingDimension())
        return OpenFHEContext(self, cc, int(params.batch_size or ring_dim // 2))

    def load_context(self, data: bytes, slots: int | None = None) -> OpenFHEContext:
        cc = _read_bytes(data, lambda p: o.DeserializeCryptoContext(p, o.BINARY))
        ring_dim = int(cc.GetRingDimension())
        return OpenFHEContext(self, cc, int(slots or ring_dim // 2))

    def current_threads(self) -> int:
        return current_threads()

    def set_threads(self, n: int | None) -> None:
        set_num_threads(n)


class OpenFHEContext(LibraryContext):
    def __init__(self, library: OpenFHELibrary, cc, slots: int):
        self.library = library
        self.cc = cc
        self.ring_dim = int(cc.GetRingDimension())
        self.slots = int(slots)
        self.public_key = self.secret_key = None
        self._rotations: list[int] = []

    # ------------------------------------------------------------------ keys
    def keygen(self, rotations: Sequence[int]) -> None:
        kp = self.cc.KeyGen()
        self.cc.EvalMultKeyGen(kp.secretKey)
        self._rotations = [int(r) for r in rotations]
        if self._rotations:
            self.cc.EvalAtIndexKeyGen(kp.secretKey, self._rotations)
        self.public_key, self.secret_key = kp.publicKey, kp.secretKey

    @property
    def has_keys(self) -> bool:
        return self.secret_key is not None

    # ------------------------------------------------------------------ client
    def encrypt(self, vec: np.ndarray):
        if len(vec) > self.slots:
            raise ValueError(f"vector of length {len(vec)} does not fit in {self.slots} slots")
        pt = self.cc.MakeCKKSPackedPlaintext(np.ascontiguousarray(vec, dtype=np.float64))
        return self.cc.Encrypt(self.public_key, pt)

    def decrypt(self, ct, length: int | None = None) -> np.ndarray:
        pt = self.cc.Decrypt(ct, self.secret_key)
        pt.SetLength(self.slots if length is None else int(length))
        return np.asarray(pt.GetRealPackedValue(), dtype=np.float64)

    # ------------------------------------------------------------------ server
    def evaluator(self) -> OpenFHEBackend:
        return OpenFHEBackend(self)

    # ------------------------------------------------------------------ serialization
    def save_context(self) -> bytes:
        return _write_bytes(lambda p: o.SerializeToFile(p, self.cc, o.BINARY))

    def save_public_key(self) -> bytes:
        return _write_bytes(lambda p: o.SerializeToFile(p, self.public_key, o.BINARY))

    def save_secret_key(self) -> bytes:
        return _write_bytes(lambda p: o.SerializeToFile(p, self.secret_key, o.BINARY))

    def load_keys(self, public_key: bytes, secret_key: bytes) -> None:
        self.public_key = _read_bytes(public_key, lambda p: o.DeserializePublicKey(p, o.BINARY))
        self.secret_key = _read_bytes(secret_key, lambda p: o.DeserializePrivateKey(p, o.BINARY))

    def save_evaluation_keys(self) -> list[bytes]:
        blobs = [_write_bytes(lambda p: self.cc.SerializeEvalMultKey(p, o.BINARY))]
        if self._rotations:
            blobs.append(_write_bytes(lambda p: self.cc.SerializeEvalAutomorphismKey(p, o.BINARY)))
        return blobs

    def load_evaluation_keys(self, blobs: Sequence[bytes]) -> None:
        _load_eval_key(blobs[0], lambda p: self.cc.DeserializeEvalMultKey(p, o.BINARY))
        if len(blobs) > 1:
            _load_eval_key(blobs[1], lambda p: self.cc.DeserializeEvalAutomorphismKey(p, o.BINARY))

    def save_ciphertext(self, ct) -> bytes:
        return _write_bytes(lambda p: o.SerializeToFile(p, ct, o.BINARY))

    def load_ciphertext(self, data: bytes):
        return _read_bytes(data, lambda p: o.DeserializeCiphertext(p, o.BINARY))


# ----------------------------------------------------------------------------- evaluator
class OpenFHEBackend(Backend):
    """Runs the program on CKKS ciphertexts (server side: needs only public evaluation keys)."""

    name = "execute"

    def __init__(self, ctx, max_cached_plaintexts: int = 256):
        super().__init__(ctx.slots)
        self.ctx = ctx
        self.cc = ctx.cc
        self._pt_cache = {}
        self._max_cached = max_cached_plaintexts
        self._cheb_coeffs = {}

    # plaintext encoding, cached per (array identity, level): model constants used by several
    # sample groups are encoded once; the cache is bounded (FIFO) because an encoded plaintext is
    # as large as a ciphertext half (N * levels * 8 bytes).
    def _pt(self, arr: np.ndarray, level: int):
        key = (id(arr), level)
        entry = self._pt_cache.get(key)
        if entry is not None and entry[0] is arr:
            return entry[1]
        self.ops["encode"] += 1
        pt = self.cc.MakeCKKSPackedPlaintext(np.ascontiguousarray(arr, dtype=np.float64), 1, level)
        if len(self._pt_cache) >= self._max_cached:
            self._pt_cache.pop(next(iter(self._pt_cache)))
        self._pt_cache[key] = (arr, pt)
        return pt

    def add(self, a, b):
        self.ops["add"] += 1
        if _is_const(b):
            s = _scalar_of(b)
            if s is not None:
                return a if s == 0.0 else self.cc.EvalAdd(a, s)
            return self.cc.EvalAdd(a, self._pt(b, a.GetLevel()))
        return self.cc.EvalAdd(a, b)

    def sub(self, a, b):
        self.ops["add"] += 1
        if _is_const(b):
            s = _scalar_of(b)
            if s is not None:
                return a if s == 0.0 else self.cc.EvalSub(a, s)
            return self.cc.EvalSub(a, self._pt(b, a.GetLevel()))
        return self.cc.EvalSub(a, b)

    def neg(self, a):
        return self.cc.EvalNegate(a)

    def mul(self, a, b):
        self.ops["mul"] += 1
        if _is_const(b):
            s = _scalar_of(b)
            if s is not None:
                if s == 1.0:
                    return a
                if s == -1.0:
                    return self.cc.EvalNegate(a)
                return self.cc.EvalMult(a, s)
            return self.cc.EvalMult(a, self._pt(b, a.GetLevel()))
        self.ops["mul_ct"] += 1
        if a is b:
            return self.cc.EvalSquare(a)
        return self.cc.EvalMult(a, b)

    def wsum(self, values, weights, bias=None):
        self.ops["wsum"] += 1
        pairs = [(v, float(w)) for v, w in zip(values, weights) if w != 0.0]
        if not pairs:
            # all-zero weights: 0 * x keeps the ciphertext shape/level
            out = self.cc.EvalMult(values[0], 0.0)
        elif len(pairs) == 1:
            out = self.cc.EvalMult(pairs[0][0], pairs[0][1])
        else:
            out = self.cc.EvalLinearWSum([p[0] for p in pairs], [p[1] for p in pairs])
        if bias is not None:
            out = self.add(out, bias)
        return out

    def cheb(self, a, approx):
        self.ops[f"cheb{approx.degree}"] += 1
        return self.cc.EvalChebyshevSeries(a, approx.coeffs, approx.lo, approx.hi)

    def poly(self, a, coeffs):
        self.ops[f"poly{len(coeffs) - 1}"] += 1
        return self.cc.EvalPoly(a, [float(c) for c in coeffs])

    def cheb_unit(self, a, coeffs):
        self.ops[f"cheb_unit{len(coeffs) - 1}"] += 1
        key = tuple(float(c) for c in coeffs)
        cheb = self._cheb_coeffs.get(key)
        if cheb is None:
            cheb = self._cheb_coeffs[key] = power_to_cheb(key)
        return self.cc.EvalChebyshevSeries(a, cheb, -1.0, 1.0)

    def rotate(self, a, k):
        k = int(k) % self.slots
        if k == 0:
            return a
        self.rotations.add(k)
        self.ops["rotate"] += 1
        return self.cc.EvalRotate(a, k)

    def rot_sum(self, a, stride, count):
        """In-place accumulation variant (fresh accumulator, so shared inputs are never mutated)."""
        if count <= 1:
            return a
        if count & (count - 1):
            raise ValueError("rot_sum count must be a power of two")
        acc = self.cc.EvalAdd(a, self.rotate(a, stride))
        shift = 2 * stride
        while shift < stride * count:
            self.cc.EvalAddInPlace(acc, self.rotate(acc, shift))
            self.ops["add"] += 1
            shift *= 2
        return acc

    def sum(self, values):
        values = list(values)
        if len(values) == 1:
            return values[0]
        acc = self.cc.EvalAdd(values[0], values[1])
        for v in values[2:]:
            self.cc.EvalAddInPlace(acc, v)
        self.ops["add"] += len(values) - 1
        return acc
