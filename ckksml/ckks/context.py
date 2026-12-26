"""CKKS crypto context: parameter selection, key generation, encryption and decryption.

Parameter selection (``scaling_mod_size="auto"``): the ring dimension N dominates the cost of every
homomorphic operation (each op is O(N * levels)), and N is forced up by the total modulus size
log2(Q) = first_mod + depth * scale (+ key-switching modulus) for a given security level. For the
exact depth of the program we therefore try each candidate scale (largest first) and keep the
largest scale that still gives the *smallest* secure N: maximum precision at minimum cost. The results of
several data owners carry the noise that hides their key shares, far above the usual one, so for them the
largest scale is kept whatever the ring.

The context does not depend on the CKKS library: it asks the library chosen by ``CKKSParams.backend``
(``ckksml.ckks.libraries``) for the ring dimensions and delegates keys, encryption and serialization to
the library's context.
"""

import time
import warnings
from collections.abc import Iterable
from types import SimpleNamespace

import numpy as np

from ..common.memory import check_key_memory
from .libraries import CKKSLibrary, get_library
from .params import CKKSParams


def headroom_bits(max_abs_value: float) -> int:
    """Bits of q0 that must stay above the scale so that values up to ``max_abs_value`` decrypt.

    After the last rescaling a ciphertext encrypts m * Delta modulo q0, so |m| must stay below
    q0 / (2 Delta) = 2^(first_mod - scale - 1). A factor 4 is kept as a margin for approximation
    overshoot and noise.
    """
    return int(np.ceil(np.log2(max(float(max_abs_value), 1.0) * 4.0))) + 1


#: log2 of the standard deviation of the noise in each share of a decryption by several data owners
FLOODING_BITS = 30.0


def shared_decryption_error(scale_bits: float, ring_dim: int, n_parties: int = 2,
                            flooding_bits: float = FLOODING_BITS) -> float:
    """Standard deviation of the error that the shares of ``n_parties`` data owners leave in a decrypted value."""
    return float(2.0 ** (flooding_bits - scale_bits) * np.sqrt(n_parties * ring_dim / 2))


def select_scale(params: CKKSParams, depth: int, max_abs_value: float = 1.0,
                 library: CKKSLibrary | None = None) -> dict[str, int]:
    """Pick (scale, ring_dim) for a given depth and value magnitude (see module docstring)."""
    chosen = _select_scale(params, depth, max_abs_value, library)
    if params.multiparty:
        error = shared_decryption_error(chosen["scale"], chosen["ring_dim"])
        # max_abs_value bounds the worst case, several times the usual results
        if error > 0.001 * max(float(max_abs_value), 1.0):
            warnings.warn(f"The noise that hides the key shares of the data owners leaves errors of about {error:.2g} "
                          f"in the results at a scale of {chosen['scale']} bits. Use a larger scaling_mod_size, or a "
                          "model of smaller depth if no ring allows it.", UserWarning, stacklevel=2)
    return chosen


def _select_scale(params: CKKSParams, depth: int, max_abs_value: float, library: CKKSLibrary | None) -> dict[str, int]:
    lib = library or get_library(params.backend)
    max_scale = params.first_mod_size - headroom_bits(max_abs_value)
    if params.scaling_mod_size != "auto":
        scale = int(params.scaling_mod_size)
        if scale > max_scale:
            raise ValueError(f"scaling_mod_size={scale} leaves too little headroom for values up to "
                             f"{max_abs_value:.3g}; use at most {max_scale} bits or rescale the data")
        ring = lib.ring_dim(params, depth, scale)
        if ring is None:
            raise ValueError(f"No secure {lib.name} ring for depth={depth} with scaling_mod_size={scale} at "
                             f"security {params.security_level}; reduce the depth or the scale"
                             + ("; the openfhe and lattigo backends have larger rings" if lib.name == "seal" else ""))
        return {"scale": scale, "ring_dim": ring}
    scales = sorted({int(s) for s in params.scale_candidates if s < params.first_mod_size and s <= max_scale})
    # The ring dimension never decreases when the scale grows (the modulus grows with it). The smallest
    # ring is the one of the smallest scale; the answer is the largest scale that still fits that ring,
    # found from the top down. Usually two contexts are built instead of one per candidate.
    n_min = next((n for n in (lib.ring_dim(params, depth, s) for s in scales) if n is not None), None)
    if n_min is None:
        raise ValueError(f"No CKKS parameters satisfy depth={depth} and values up to {max_abs_value:.3g} "
                         f"(scale <= {max_scale} bits) at security {params.security_level} with the {lib.name} "
                         "backend; consider standardizing the inputs/targets, adding smaller scale_candidates"
                         + (" or the openfhe or lattigo backend, which have larger rings" if lib.name == "seal"
                            else ""))
    for s in reversed(scales):
        ring = lib.ring_dim(params, depth, s)
        if ring == n_min or (params.multiparty and ring is not None):
            return {"scale": s, "ring_dim": ring}
    raise AssertionError("unreachable: the smallest scale fits n_min")


def bootstrap_log_bound(max_abs_value: float) -> int:
    """log2 of the power of two the values are divided by before a bootstrap (the circuit works on [-1, 1]),
    with a factor 2 of margin for approximation overshoot."""
    return int(np.ceil(np.log2(max(float(max_abs_value), 1.0)))) + 1


def refreshing(evaluator, library: CKKSLibrary, params: CKKSParams, bootstrap: dict | None):
    """``evaluator``, wrapped so that it bootstraps when ``bootstrap`` (``CKKSContext.bootstrap``) is set."""
    if not bootstrap:
        return evaluator
    from .backend import DepthTracker, Refresher

    table = library.depth_table(params)
    needs = DepthTracker(slots=evaluator.slots, technique=params.scaling_technique, table=table,
                         generic=table is None)
    return Refresher(evaluator, bootstrap["levels_between_bootstraps"], needs, bootstrap["log2_value_bound"],
                     bootstrap.get("log2_site_bounds"))


class CKKSContext:
    """The CKKS context of one compiled model.

    Client side owns the secret key; the server only needs the library context and public evaluation keys
    (relinearization key and the rotation keys listed in ``rotations``).
    """

    def __init__(self, params: CKKSParams, depth: int, rotations: Iterable[int] = (), max_abs_value: float = 1.0,
                 bootstrap: dict | None = None):
        self.params = params
        self.library = get_library(params.backend)
        self.library.check_params(params)
        self.max_abs_value = float(max_abs_value)
        self.offset = self.library.depth_offset(params)
        self.bootstrap = None
        if bootstrap is not None:
            # a context that bootstraps: the layout of the library's circuit (see Refresher in ckks/backend.py)
            self.depth, self.scale_bits = int(bootstrap["depth"]), int(bootstrap["scale_bits"])
            if self.scale_bits > params.first_mod_size - headroom_bits(self.max_abs_value):
                raise ValueError(f"Values up to {self.max_abs_value:.3g} do not fit the {self.scale_bits}-bit scale "
                                 "of the bootstrapping parameters; standardize the inputs or targets")
            log_bound = bootstrap_log_bound(self.max_abs_value)
            self.bootstrap = {"layout": dict(bootstrap), "levels_between_bootstraps": self.depth - 1,
                              "log2_value_bound": log_bound,
                              "bootstraps_per_group": int(bootstrap.get("bootstraps_per_group", 0))}
            sites = bootstrap.get("site_bounds")
            if sites:                    # the bound of each bootstrap, never above the bound of the whole model
                self.bootstrap["log2_site_bounds"] = [min(bootstrap_log_bound(b), log_bound) for b in sites]
        else:
            # a multiparty model keeps one level for the masks that give each data owner its own results
            self.depth = max(1, int(depth) + self.offset + int(params.depth_margin) + int(params.multiparty))
            if params.multiplicative_depth is not None:
                if params.multiplicative_depth < self.depth:
                    raise ValueError(f"multiplicative_depth={params.multiplicative_depth} is below the program's "
                                     f"required depth {self.depth}")
                self.depth = int(params.multiplicative_depth)
            self.scale_bits = select_scale(params, self.depth, self.max_abs_value, self.library)["scale"]
        t0 = time.perf_counter()
        self.lib = (self.library.new_context(params, self.depth, self.scale_bits, bootstrap=bootstrap)
                    if bootstrap is not None else self.library.new_context(params, self.depth, self.scale_bits))
        self.context_time = time.perf_counter() - t0
        self.ring_dim = int(self.lib.ring_dim)
        self.slots = int(self.lib.slots)
        self.n_threads = int(params.n_threads or self.library.current_threads())
        self.rotations: list[int] = sorted({int(r) % self.slots for r in rotations} - {0})
        self.keygen_time = None

    @property
    def cc(self):
        """The OpenFHE crypto context (OpenFHE backend only)."""
        if not hasattr(self.lib, "cc"):
            raise AttributeError(f"the {self.library.name} backend has no OpenFHE crypto context")
        return self.lib.cc

    @property
    def keys(self):
        """The key pair once generated (an object with ``publicKey`` and ``secretKey``), else None."""
        if not self.lib.has_keys:
            return None
        return SimpleNamespace(publicKey=self.lib.public_key, secretKey=self.lib.secret_key)

    def activate(self):
        """Apply an explicit ``CKKSParams.n_threads`` (best effort; the process-wide default is set by
        OMP_NUM_THREADS before OpenFHE loads, see ckksml/_threads.py)."""
        if self.params.n_threads is not None:
            self.library.set_threads(self.params.n_threads)

    def evaluator(self):
        """The evaluator that runs a program on this context's ciphertexts (bootstrapping when the context
        does)."""
        return refreshing(self.lib.evaluator(), self.library, self.params, self.bootstrap)

    # ------------------------------------------------------------------ keys
    def keygen(self, force: bool = False):
        if self.lib.has_keys and not force:
            return self.keys
        check_key_memory(self.lib.estimate_key_bytes(len(self.rotations)),
                         f"The evaluation keys of this model ({len(self.rotations)} rotations, ring {self.ring_dim}, "
                         f"depth {self.depth}, {self.library.name} backend)")
        t0 = time.perf_counter()
        self.lib.keygen(self.rotations)
        self.keygen_time = time.perf_counter() - t0
        return self.keys

    # ------------------------------------------------------------------ client operations
    def encrypt(self, vec: np.ndarray):
        self.keygen()
        if len(vec) > self.slots:
            raise ValueError(f"vector of length {len(vec)} does not fit in {self.slots} slots")
        return self.lib.encrypt(vec)

    def decrypt(self, ct, length: int | None = None) -> np.ndarray:
        self.keygen()
        return self.lib.decrypt(ct, length)

    # ------------------------------------------------------------------ reporting
    def describe(self) -> dict[str, object]:
        return {
            "backend": self.library.name,
            "backend_version": self.library.version(),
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
            **({"bootstrapping": {k: v for k, v in self.bootstrap.items() if k != "layout"}} if self.bootstrap
               else {}),
            **({"multiparty": True} if self.params.multiparty else {}),
        }

    def key_sizes(self) -> dict[str, int]:
        """Serialized sizes (bytes) of the evaluation keys the server needs, and of the public key."""
        self.keygen()
        return self.lib.key_sizes()

    def ciphertext_size(self, ct) -> int:
        return self.lib.ciphertext_size(ct)
