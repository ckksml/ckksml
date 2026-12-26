"""User-facing CKKS configuration.

The parameters are those of OpenFHE's CKKS context, the most complete library; ``backend`` picks the library that
runs the model (see ``ckksml.ckks.libraries``), and each library refuses the values it does not support. Anything
left to ``None`` / ``"auto"`` is chosen by the compiler:
  * ``multiplicative_depth``: measured exactly by a dry run of the model's FHE program;
  * ``scaling_mod_size``: the largest candidate that still yields the smallest secure ring;
  * ``ring_dim``: the smallest ring dimension meeting ``security_level`` for that modulus chain.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Union

SECURITY_LEVELS = (
    "128_classic", "192_classic", "256_classic", "128_quantum", "192_quantum", "256_quantum",
    "none",  # INSECURE: only for unit tests / debugging; requires an explicit ring_dim
)

SCALING_TECHNIQUES = ("FLEXIBLEAUTO", "FLEXIBLEAUTOEXT", "FIXEDAUTO")

KEY_SWITCH_TECHNIQUES = ("HYBRID", "BV")

SECRET_KEY_DISTS = ("UNIFORM_TERNARY", "SPARSE_TERNARY", "GAUSSIAN")

#: names accepted by ``CKKSParams.backend`` (the registry lives in ``ckksml.ckks.libraries``); "simulation" compiles
#: for fhe="simulate" only, without a CKKS library, and "ckksml-engine" is experimental (see ``ckksml.engine``)
BACKEND_NAMES = ("openfhe", "seal", "lattigo", "ckksml-engine", "simulation")


@dataclass
class CKKSParams:
    """CKKS cryptographic parameters.

    Args:
        security_level: one of ``SECURITY_LEVELS`` (HE standard). ``"none"`` is insecure (tests).
        ring_dim: ring dimension N (power of two). ``None`` = smallest secure N.
        scaling_mod_size: bits of each rescaling prime (the CKKS scale Delta). ``"auto"`` tries
            ``scale_candidates`` (descending) and keeps the largest one giving the smallest N, or, with
            ``multiparty``, the largest one that any N allows.
        scale_candidates: candidate scales for ``"auto"``. Larger = more precision, more modulus.
        first_mod_size: bits of the first prime q0 (decryption precision headroom).
        scaling_technique: OpenFHE rescaling strategy (FLEXIBLEAUTO is the precise default). SEAL always works
            like FLEXIBLEAUTO (exact scale of each level).
        key_switch_technique: HYBRID (default, best for depth > ~5) or BV (OpenFHE only).
        num_large_digits: dnum for HYBRID key switching (``None`` = OpenFHE default). Smaller
            dnum = smaller keys/faster key switching but a larger auxiliary modulus P. OpenFHE only.
        secret_key_dist: secret key distribution (SEAL: UNIFORM_TERNARY only).
        multiplicative_depth: ``None`` = exact depth measured by a dry run of the program. With bootstrapping:
            the levels of a fresh or bootstrapped ciphertext (``None`` = as many as the security level allows).
        depth_margin: extra levels on top of the measured depth (safety margin, default 0).
        batch_size: number of slots used (``None`` = N/2, all slots).
        n_threads: OpenMP threads for OpenFHE. ``None`` = OpenFHE's default in ckksml, 1 thread, set
            with OMP_NUM_THREADS while OpenFHE loads (19-30x faster than OpenFHE's all-threads default
            on the dev machine; see ckksml/_threads.py). An explicit value is applied best-effort. Lattigo
            computes independent operations in parallel on this many threads (default: one per CPU, or
            ``CKKSML_NUM_THREADS``). SEAL runs on one thread.
        extra: free-form values kept with the parameters.
        backend: CKKS library that runs the model: ``"openfhe"``, ``"lattigo"`` or ``"seal"`` (or the experimental
            ``"ckksml-engine"``, linear models only, never chosen by default). ``None`` = the
            ``CKKSML_BACKEND`` environment variable, else the first installed library, in that order, that can run
            the model (a model too deep for SEAL runs on Lattigo or OpenFHE when one of them is installed); with no
            library installed, the model compiles for ``fhe="simulate"`` only. ``"simulation"`` asks for that
            mode on any system.
        bootstrapping: refresh ciphertexts during the computation, so that models deeper than any ring allows
            (a network with many layers) can run; lattigo backend, 128-bit classic security. ``None`` (default):
            only for a model that no ring can hold; ``True``: always (to compare, or to test); ``False``: never.
            Each bootstrap takes seconds and its keys gigabytes, so a model that fits a ring runs much faster
            without.
        multiparty: compile for several data owners who hold shares of the secret key (``ckksml.multiparty``);
            lattigo backend, one more level (the server masks each owner's results), no bootstrapping.
    """

    security_level: str = "128_classic"
    ring_dim: int | None = None
    scaling_mod_size: int | str = "auto"
    scale_candidates: tuple[int, ...] = (50, 45, 40, 35)
    first_mod_size: int = 60
    scaling_technique: str = "FLEXIBLEAUTO"
    key_switch_technique: str = "HYBRID"
    num_large_digits: int | None = None
    secret_key_dist: str = "UNIFORM_TERNARY"
    multiplicative_depth: int | None = None
    depth_margin: int = 0
    batch_size: int | None = None
    n_threads: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    backend: str | None = None
    bootstrapping: bool | None = None
    multiparty: bool = False

    def __post_init__(self):
        if self.bootstrapping not in (None, True, False):
            raise ValueError(f"bootstrapping must be None, True or False, got {self.bootstrapping!r}")
        if self.multiparty not in (True, False):
            raise ValueError(f"multiparty must be True or False, got {self.multiparty!r}")
        if self.multiparty and self.bootstrapping:
            raise ValueError("multiparty models cannot bootstrap (the bootstrapping keys are not made jointly)")
        if self.backend is not None and self.backend not in BACKEND_NAMES:
            raise ValueError(f"backend must be None or one of {list(BACKEND_NAMES)}, got {self.backend!r}")
        if self.security_level not in SECURITY_LEVELS:
            raise ValueError(f"security_level must be one of {list(SECURITY_LEVELS)}")
        if self.security_level == "none" and self.ring_dim is None:
            raise ValueError("security_level='none' (insecure) requires an explicit ring_dim")
        if self.scaling_technique not in SCALING_TECHNIQUES:
            raise ValueError(f"scaling_technique must be one of {list(SCALING_TECHNIQUES)}")
        if self.key_switch_technique not in KEY_SWITCH_TECHNIQUES:
            raise ValueError(f"key_switch_technique must be one of {list(KEY_SWITCH_TECHNIQUES)}")
        if self.secret_key_dist not in SECRET_KEY_DISTS:
            raise ValueError(f"secret_key_dist must be one of {list(SECRET_KEY_DISTS)}")
        if self.scaling_mod_size != "auto" and not 20 <= int(self.scaling_mod_size) <= 59:
            raise ValueError("scaling_mod_size must be 'auto' or an int in [20, 59]")
        self.scale_candidates = tuple(sorted({int(s) for s in self.scale_candidates}, reverse=True))

    @property
    def secure(self) -> bool:
        return self.security_level != "none"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["scale_candidates"] = list(self.scale_candidates)
        return d

    @classmethod
    def from_any(cls, value: Union[None, "CKKSParams", dict[str, Any]]) -> "CKKSParams":
        if value is None:
            return cls()
        if isinstance(value, CKKSParams):
            return value
        if isinstance(value, dict):
            return cls(**value)
        raise TypeError(f"ckks_params must be None, a dict or CKKSParams, got {type(value)}")

    @classmethod
    def insecure_test(cls, ring_dim: int = 1 << 13, **kw) -> "CKKSParams":
        """Tiny INSECURE parameters for fast unit tests (never use for real data)."""
        return cls(security_level="none", ring_dim=ring_dim, **kw)
