"""The interface between ckksml and a CKKS library.

ckksml compiles every model into one program over an abstract evaluator (``ckksml.ckks.backend.Backend``). What
depends on the library is gathered in two classes:

* ``CKKSLibrary``: one per library (OpenFHE, Microsoft SEAL). It checks the parameters the library supports, finds
  the smallest secure ring for a modulus chain, says how deep each polynomial primitive is, and builds contexts.
* ``LibraryContext``: one per compiled model. It owns the keys, encrypts and decrypts, gives the evaluator that runs
  the program on ciphertexts, and serializes everything the client and the server exchange.

The rest of ckksml (calibration, the programs, packing, parameter selection, the depth analysis and deployment) does
not depend on the library. Ciphertexts and keys of different libraries are not compatible: the client and the server
of a deployment use the library the model was compiled with.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ..backend import Backend
    from ..params import CKKSParams


class CKKSLibrary:
    """A CKKS library ckksml can run on. Subclasses are stateless singletons (see ``get_library``)."""

    #: name used in ``CKKSParams(backend=...)`` and in deployment artifacts
    name: str = "abstract"
    #: the pip distribution that provides it
    distribution: str = ""
    #: security levels of ``CKKSParams.security_level`` the library supports
    security_levels: frozenset[str] = frozenset()

    # ------------------------------------------------------------------ installation
    def load(self):
        """Import the library's Python module (raises ImportError with installation advice)."""
        raise NotImplementedError

    def version(self) -> str:
        raise NotImplementedError

    #: whether the library can bootstrap (``CKKSParams.bootstrapping``)
    supports_bootstrapping: bool = False
    #: whether several data owners can share the secret key (``CKKSParams.multiparty``)
    supports_multiparty: bool = False

    # ------------------------------------------------------------------ parameters
    def check_params(self, params: CKKSParams) -> None:
        """Raise ValueError for a parameter the library does not support."""
        if params.security_level not in self.security_levels:
            raise ValueError(f"The {self.name} backend does not support security_level={params.security_level!r}; "
                             f"supported: {sorted(self.security_levels)}")
        if params.multiparty and not self.supports_multiparty:
            raise ValueError(f"The {self.name} backend has no multiparty keys; multiparty=True needs the lattigo "
                             "backend")
        if params.bootstrapping and not self.supports_bootstrapping:
            raise ValueError(f"The {self.name} backend cannot bootstrap; bootstrapping=True needs the lattigo "
                             "backend")

    def bootstrap_layout(self, params: CKKSParams) -> dict[str, int]:
        """The parameters of a context that bootstraps: ``ring_dim``, ``depth`` (levels of a fresh or bootstrapped
        ciphertext, one of which the bootstrapping keeps), ``scale_bits`` and ``special_primes``. ValueError when
        the library cannot bootstrap at these parameters."""
        raise ValueError(f"The {self.name} backend cannot bootstrap")

    def depth_offset(self, params: CKKSParams) -> int:
        """Levels the library consumes on top of the program's depth (0 for most scaling techniques)."""
        return 0

    def depth_table(self, params: CKKSParams) -> dict[str, Any] | None:
        """Depth of the native polynomial primitives, or None when the library evaluates polynomials with the
        generic algorithms of ``Backend`` (the depth analysis then runs those algorithms itself)."""
        return None

    def ring_dim(self, params: CKKSParams, depth: int, scale: int) -> int | None:
        """The smallest ring dimension that is secure for ``depth`` levels of ``scale`` bits, or None."""
        raise NotImplementedError

    def new_context(self, params: CKKSParams, depth: int, scale: int,
                    bootstrap: dict[str, int] | None = None) -> LibraryContext:
        """A context with ``depth`` levels of ``scale`` bits (no keys yet); with ``bootstrap`` (from
        ``bootstrap_layout``), a context that bootstraps."""
        raise NotImplementedError

    def load_context(self, data: bytes, slots: int | None = None) -> LibraryContext:
        """A context saved by ``LibraryContext.save_context`` (no keys); ``slots`` as when it was saved."""
        raise NotImplementedError

    # ------------------------------------------------------------------ threads
    def current_threads(self) -> int:
        return 1

    def set_threads(self, n: int | None) -> None:
        """Best-effort change of the library's thread count (no effect when it has no threads)."""

    def __repr__(self) -> str:
        return f"<CKKS library {self.name}>"


class LibraryContext:
    """The crypto context of one compiled model in one library."""

    library: CKKSLibrary
    ring_dim: int
    #: slots used by ckksml (at most ring_dim / 2)
    slots: int
    #: whether ``save_evaluation_keys`` gives the rotation keys apart from the relinearization key
    separate_rotation_keys: bool = True
    #: the library's key objects once generated or loaded
    public_key = None
    secret_key = None

    # ------------------------------------------------------------------ keys
    def estimate_key_bytes(self, n_rotations: int) -> int | None:
        """Memory of the relinearization key and ``n_rotations`` rotation keys, or None when unknown."""
        return None

    def keygen(self, rotations: Sequence[int]) -> None:
        """Create the secret, public, relinearization and rotation keys (replacing existing ones)."""
        raise NotImplementedError

    @property
    def has_keys(self) -> bool:
        return self.secret_key is not None

    # ------------------------------------------------------------------ client
    def encrypt(self, vec: np.ndarray):
        raise NotImplementedError

    def decrypt(self, ct, length: int | None = None) -> np.ndarray:
        raise NotImplementedError

    # ------------------------------------------------------------------ server
    def evaluator(self) -> Backend:
        """The evaluator that runs a program on this context's ciphertexts (needs the evaluation keys only)."""
        raise NotImplementedError

    # ------------------------------------------------------------------ serialization
    def save_context(self) -> bytes:
        raise NotImplementedError

    def save_public_key(self) -> bytes:
        raise NotImplementedError

    def save_secret_key(self) -> bytes:
        raise NotImplementedError

    def load_keys(self, public_key: bytes, secret_key: bytes) -> None:
        raise NotImplementedError

    def save_evaluation_keys(self) -> list[bytes]:
        """The keys the server needs: relinearization, then rotations when there are any."""
        raise NotImplementedError

    def load_evaluation_keys(self, blobs: Sequence[bytes]) -> None:
        raise NotImplementedError

    def save_ciphertext(self, ct) -> bytes:
        raise NotImplementedError

    def load_ciphertext(self, data: bytes):
        raise NotImplementedError

    # ------------------------------------------------------------------ reporting
    def key_sizes(self) -> dict[str, int]:
        """Serialized sizes (bytes) of the evaluation keys and of the public key."""
        blobs = self.save_evaluation_keys()
        out = {"relin_key_bytes": len(blobs[0])}
        if len(blobs) > 1:
            out["rotation_keys_bytes"] = len(blobs[1])
        out["public_key_bytes"] = len(self.save_public_key())
        out["eval_keys_bytes"] = out["relin_key_bytes"] + out.get("rotation_keys_bytes", 0)
        return out

    def ciphertext_size(self, ct) -> int:
        return len(self.save_ciphertext(ct))
