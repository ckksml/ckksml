"""CKKS crypto context: parameter selection, key generation, encryption and decryption.

Parameter selection (``scaling_mod_size="auto"``): the ring dimension N dominates the cost of every
homomorphic operation (each op is O(N * levels)), and N is forced up by the total modulus size
log2(Q) = first_mod + depth * scale (+ key-switching modulus) for a given security level. For the
exact depth of the program we therefore try each candidate scale (largest first) and keep the
largest scale that still gives the *smallest* secure N: maximum precision at minimum cost.
"""

import os
import tempfile
import time
from collections.abc import Iterable
from functools import lru_cache

import numpy as np

from .._openfhe import openfhe as o
from .._threads import current_threads, set_num_threads
from .approx import depth_table
from .params import KEY_SWITCH_TECHNIQUES, SCALING_TECHNIQUES, SECRET_KEY_DISTS, SECURITY_LEVELS, CKKSParams


def _features(cc):
    for f in (o.PKESchemeFeature.PKE, o.PKESchemeFeature.KEYSWITCH, o.PKESchemeFeature.LEVELEDSHE,
              o.PKESchemeFeature.ADVANCEDSHE):
        cc.Enable(f)


def _make_params(params: CKKSParams, depth: int, scale: int) -> "o.CCParamsCKKSRNS":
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


# The last crypto context built to read a ring dimension, reused by CKKSContext when the same
# parameters are chosen (building a context for N = 2^16 or 2^17 takes seconds).
_LAST_CONTEXT: dict[tuple, object] = {}


@lru_cache(maxsize=256)
def _ring_dim_for(param_key: tuple, depth: int, scale: int) -> int:
    params = CKKSParams(**dict(param_key))
    cc = o.GenCryptoContext(_make_params(params, depth, scale))
    _LAST_CONTEXT.clear()
    _LAST_CONTEXT[(param_key, depth, scale)] = cc
    return int(cc.GetRingDimension())


def _try_ring_dim(key: tuple, depth: int, scale: int):
    try:
        return _ring_dim_for(key, depth, scale)
    except Exception:  # noqa: BLE001 - modulus too large for any ring at this security level
        return None


def _param_key(params: CKKSParams) -> tuple:
    d = params.to_dict()
    d.pop("extra", None)
    d["scale_candidates"] = tuple(d["scale_candidates"])
    return tuple(sorted(d.items()))


def headroom_bits(max_abs_value: float) -> int:
    """Bits of q0 that must stay above the scale so that values up to ``max_abs_value`` decrypt.

    After the last rescaling a ciphertext encrypts m * Delta modulo q0, so |m| must stay below
    q0 / (2 Delta) = 2^(first_mod - scale - 1). A factor 4 is kept as a margin for approximation
    overshoot and noise.
    """
    return int(np.ceil(np.log2(max(float(max_abs_value), 1.0) * 4.0))) + 1


def select_scale(params: CKKSParams, depth: int, max_abs_value: float = 1.0) -> dict[str, int]:
    """Pick (scale, ring_dim) for a given depth and value magnitude (see module docstring)."""
    max_scale = params.first_mod_size - headroom_bits(max_abs_value)
    if params.scaling_mod_size != "auto":
        scale = int(params.scaling_mod_size)
        if scale > max_scale:
            raise ValueError(f"scaling_mod_size={scale} leaves too little headroom for values up to "
                             f"{max_abs_value:.3g}; use at most {max_scale} bits or rescale the data")
        return {"scale": scale, "ring_dim": _ring_dim_for(_param_key(params), depth, scale)}
    key = _param_key(params)
    scales = sorted({int(s) for s in params.scale_candidates if s < params.first_mod_size and s <= max_scale})
    # The ring dimension never decreases when the scale grows (the modulus grows with it). The smallest
    # ring is the one of the smallest scale; the answer is the largest scale that still fits that ring,
    # found from the top down. Usually two contexts are built instead of one per candidate.
    n_min = next((n for n in (_try_ring_dim(key, depth, s) for s in scales) if n is not None), None)
    if n_min is None:
        raise ValueError(f"No CKKS parameters satisfy depth={depth} and values up to {max_abs_value:.3g} "
                         f"(scale <= {max_scale} bits) at security {params.security_level}; consider "
                         "standardizing the inputs/targets or adding smaller scale_candidates")
    for s in reversed(scales):
        if _try_ring_dim(key, depth, s) == n_min:
            return {"scale": s, "ring_dim": n_min}
    raise AssertionError("unreachable: the smallest scale fits n_min")


class CKKSContext:
    """An OpenFHE CKKS context sized for one compiled model.

    Client side owns the secret key; the server only needs ``cc`` + public evaluation keys
    (relinearization key and the rotation keys listed in ``rotations``).
    """

    def __init__(self, params: CKKSParams, depth: int, rotations: Iterable[int] = (), max_abs_value: float = 1.0):
        self.params = params
        self.max_abs_value = float(max_abs_value)
        self.offset = depth_table(params.scaling_technique)["offset"]
        self.depth = max(1, int(depth) + self.offset + int(params.depth_margin))
        if params.multiplicative_depth is not None:
            if params.multiplicative_depth < self.depth:
                raise ValueError(f"multiplicative_depth={params.multiplicative_depth} is below the program's "
                                 f"required depth {self.depth}")
            self.depth = int(params.multiplicative_depth)
        choice = select_scale(params, self.depth, self.max_abs_value)
        self.scale_bits = choice["scale"]
        t0 = time.perf_counter()
        cached = _LAST_CONTEXT.pop((_param_key(params), self.depth, self.scale_bits), None)
        if cached is None:
            cached = o.GenCryptoContext(_make_params(params, self.depth, self.scale_bits))
        self.cc = cached
        _features(self.cc)
        self.context_time = time.perf_counter() - t0
        self.ring_dim = int(self.cc.GetRingDimension())
        self.slots = int(params.batch_size or self.ring_dim // 2)
        self.n_threads = int(params.n_threads or current_threads())
        self.rotations: list[int] = sorted({int(r) % self.slots for r in rotations} - {0})
        self.keys = None
        self.keygen_time = None

    def activate(self):
        """Apply an explicit ``CKKSParams.n_threads`` (best effort; the process-wide default is set by
        OMP_NUM_THREADS before OpenFHE loads, see ckksml/_threads.py)."""
        if self.params.n_threads is not None:
            set_num_threads(self.params.n_threads)

    # ------------------------------------------------------------------ keys
    def keygen(self, force: bool = False):
        if self.keys is not None and not force:
            return self.keys
        t0 = time.perf_counter()
        kp = self.cc.KeyGen()
        self.cc.EvalMultKeyGen(kp.secretKey)
        if self.rotations:
            self.cc.EvalAtIndexKeyGen(kp.secretKey, self.rotations)
        self.keys = kp
        self.keygen_time = time.perf_counter() - t0
        return kp

    # ------------------------------------------------------------------ client operations
    def encrypt(self, vec: np.ndarray):
        kp = self.keygen()
        if len(vec) > self.slots:
            raise ValueError(f"vector of length {len(vec)} does not fit in {self.slots} slots")
        pt = self.cc.MakeCKKSPackedPlaintext(np.ascontiguousarray(vec, dtype=np.float64))
        return self.cc.Encrypt(kp.publicKey, pt)

    def decrypt(self, ct, length: int | None = None) -> np.ndarray:
        kp = self.keygen()
        pt = self.cc.Decrypt(ct, kp.secretKey)
        pt.SetLength(self.slots if length is None else int(length))
        return np.asarray(pt.GetRealPackedValue(), dtype=np.float64)

    # ------------------------------------------------------------------ reporting
    def describe(self) -> dict[str, object]:
        return {
            "security_level": self.params.security_level,
            "ring_dim": self.ring_dim,
            "slots": self.slots,
            "multiplicative_depth": self.depth,
            "scaling_mod_size": self.scale_bits,
            "first_mod_size": self.params.first_mod_size,
            "log2_Q_approx": self.params.first_mod_size + self.depth * self.scale_bits,
            "scaling_technique": self.params.scaling_technique,
            "key_switch_technique": self.params.key_switch_technique,
            "n_rotation_keys": len(self.rotations),
            "n_threads": self.n_threads,
            "max_abs_value_bound": self.max_abs_value,
        }

    def key_sizes(self) -> dict[str, int]:
        """Serialized sizes (bytes) of the evaluation keys the server needs, and of the public key."""
        self.keygen()
        out = {}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "k.bin")
            if self.cc.SerializeEvalMultKey(path, o.BINARY):
                out["relin_key_bytes"] = os.path.getsize(path)
            if self.rotations and self.cc.SerializeEvalAutomorphismKey(path, o.BINARY):
                out["rotation_keys_bytes"] = os.path.getsize(path)
            if o.SerializeToFile(path, self.keys.publicKey, o.BINARY):
                out["public_key_bytes"] = os.path.getsize(path)
        out["eval_keys_bytes"] = out.get("relin_key_bytes", 0) + out.get("rotation_keys_bytes", 0)
        return out

    @staticmethod
    def ciphertext_size(ct) -> int:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.bin")
            o.SerializeToFile(path, ct, o.BINARY)
            return os.path.getsize(path)
