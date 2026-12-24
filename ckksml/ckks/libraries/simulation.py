"""Compilation without a CKKS library: ``fhe="simulate"`` works, encryption does not.

On a system where no CKKS library is installed (for example ``pip install ckksml`` on an Intel Mac or on Linux
ARM64, where PyPI has no package of one), a model still compiles: its parameters are chosen as the Lattigo backend
would choose them (the largest rings, so every model fits), and ``fhe="simulate"`` runs the compiled program on
unencrypted vectors, with the same polynomial approximations and clipping as an encrypted run. Key generation,
encryption and deployment raise an ImportError that says how to install a library. ``CKKSParams(backend=
"simulation")`` chooses this mode on any system.
"""

from __future__ import annotations

from ..params import CKKSParams
from .base import CKKSLibrary, LibraryContext
from .lattigo import BOOT_RING_DIM, BOOT_SCALE_BITS, LattigoLibrary


def _unavailable(*_args, **_kwargs):
    from . import no_library_message

    raise ImportError("This model was compiled without a CKKS library, so it can only be simulated "
                      "(fhe='simulate'). " + no_library_message())


class SimulationContext(LibraryContext):
    """Ring dimension and slots of a compiled model, with no keys and no ciphertexts."""

    def __init__(self, library: SimulationLibrary, ring_dim: int, slots: int):
        self.library = library
        self.ring_dim = ring_dim
        self.slots = slots

    def has_keys(self) -> bool:
        return False

    keygen = encrypt = decrypt = evaluator = save_context = save_public_key = save_secret_key = _unavailable
    load_keys = save_evaluation_keys = load_evaluation_keys = save_ciphertext = load_ciphertext = _unavailable
    key_sizes = ciphertext_size = _unavailable


class SimulationLibrary(LattigoLibrary):
    """Lattigo's choice of parameters, without Lattigo."""

    name = "simulation"
    distribution = None

    def load(self):
        return None

    def version(self) -> str:
        return "none (simulation only)"

    def check_params(self, params: CKKSParams) -> None:
        CKKSLibrary.check_params(self, params)

    def current_threads(self) -> int:
        return 1

    def set_threads(self, n: int | None) -> None:
        pass

    def bootstrap_layout(self, params: CKKSParams) -> dict[str, int]:
        """The layout the lattigo backend takes at 128-bit security (13 levels of 40 bits on N = 2^16, which its
        bootstrapping circuit leaves); simulation does not bootstrap, but it computes the same program."""
        if params.security_level not in ("128_classic", "none"):
            raise ValueError("Bootstrapping is available at security_level='128_classic' only")
        n = int(params.ring_dim or BOOT_RING_DIM)
        return {"ring_dim": n, "depth": 13, "scale_bits": BOOT_SCALE_BITS, "special_primes": 6}

    def new_context(self, params: CKKSParams, depth: int, scale: int,
                    bootstrap: dict[str, int] | None = None) -> SimulationContext:
        if bootstrap is not None:
            return SimulationContext(self, bootstrap["ring_dim"], bootstrap["ring_dim"] // 2)
        found = self.layout(params, depth, scale)
        if found is None:
            raise ValueError(f"No secure ring for depth={depth} and scale={scale} bits at security "
                             f"{params.security_level}")
        n = found[0]
        slots = int(params.batch_size or n // 2)
        if slots > n // 2:
            raise ValueError(f"batch_size={params.batch_size} is larger than N/2 = {n // 2}")
        return SimulationContext(self, n, slots)

    load_context = _unavailable
