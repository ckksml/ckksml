"""Inference modes accepted by the ``fhe`` argument of ``predict``, ``predict_proba`` and
``decision_function``."""

from enum import Enum
from typing import Union


class FheMode(str, Enum):
    """How ``predict`` / ``predict_proba`` / ``decision_function`` run.

    DISABLE:  the original scikit-learn model in the clear (float64, no approximation).
    SIMULATE: the exact FHE program (same packing, same polynomial approximations, same clipping)
              evaluated with numpy on clear slot vectors. It predicts the FHE result without
              encryption; the only thing missing is the CKKS noise (~1e-7 relative).
    EXECUTE:  real CKKS encryption (OpenFHE or SEAL): client packs + encrypts, server evaluates on
              ciphertexts, client decrypts + post-processes.
    """

    DISABLE = "disable"
    SIMULATE = "simulate"
    EXECUTE = "execute"

    @staticmethod
    def validate(mode: Union["FheMode", str]) -> "FheMode":
        try:
            return FheMode(mode.value if isinstance(mode, FheMode) else str(mode).lower())
        except ValueError as e:
            raise ValueError(f"fhe must be one of {[m.value for m in FheMode]}, got {mode!r}") from e
