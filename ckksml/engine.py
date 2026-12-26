"""Models on ckksml-engine (https://github.com/kanokobo/ckksml-engine), an experimental engine made for them.

The other backends run a program one CKKS operation at a time. The engine receives the whole model and evaluates it
with its own instructions, so it does not go through ``program.forward`` and has no CKKS context of the usual kind.
It runs linear models with ``fhe_output="score"`` so far, and only when it is asked for by name:
``CKKSParams(backend="ckksml-engine")``. It has had no external review.
"""

from __future__ import annotations

import importlib
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from .ckks.params import CKKSParams
from .programs.linear import LinearProgram

NAME = "ckksml-engine"

#: largest error of a score, relative to the largest score the input ranges allow (absolute below 1)
PRECISION = 1e-9

_SECURITY = {"128_classic": 128, "192_classic": 192, "256_classic": 256}


def _module():
    try:
        return importlib.import_module("ckksml_engine")
    except ImportError as exc:
        raise ImportError(f"backend={NAME!r} needs the ckksml-engine package, which is experimental: "
                          "pip install git+https://github.com/kanokobo/ckksml-engine") from exc


class EngineCircuit:
    """What ``compile`` returns for this backend (``model.fhe_circuit_``), in place of ``CKKSCircuit``."""

    def __init__(self, program, params: CKKSParams):
        if not isinstance(program, LinearProgram) or program.output != "score":
            raise ValueError(f"backend={NAME!r} runs only linear models with fhe_output='score'; use another "
                             "backend for this model")
        if not program.clip:
            raise ValueError(f"backend={NAME!r} always clips inputs to the range seen by compile(); use another "
                             "backend with clipping turned off")
        if params.security_level not in _SECURITY:
            raise ValueError(f"backend={NAME!r} supports security_level {', '.join(_SECURITY)}")
        if params.multiparty or params.bootstrapping:
            raise ValueError(f"backend={NAME!r} supports neither multiparty nor bootstrapping")
        engine = _module()
        self.program, self.program_depth, self.op_counts = program, 0, {}
        self.version = engine.__version__
        weights = np.array([w for w, _ in program.forms], dtype=np.float64)
        intercepts = np.array([b for _, b in program.forms], dtype=np.float64)
        self.plan = engine.LinearPlan(weights, intercepts, np.asarray(program.box.lo, dtype=np.float64),
                                      np.asarray(program.box.hi, dtype=np.float64),
                                      precision=PRECISION * max(1.0, program.value_bound()),
                                      security=_SECURITY[params.security_level])
        self._server, self._client = self.plan.server(), None
        # what the estimators read from the context of the other backends
        self.context = SimpleNamespace(library=SimpleNamespace(name=NAME), slots=self.plan.ring_size // 2,
                                       activate=lambda: None)

    def keygen(self, force: bool = False):
        """Create the secret key. There are no other keys."""
        if self._client is None or force:
            self._client = self.plan.client()
        return self

    def key_sizes(self) -> dict[str, int]:
        return {"evaluation_keys": 0}

    def describe(self) -> dict[str, Any]:
        return {"backend": NAME, "backend_version": self.version, "ring_dim": self.plan.ring_size,
                "log2_Q": self.plan.modulus_bits, "score_error_bound": self.plan.error,
                "program_depth": 0, **self.program.describe()}

    def run(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Scores of samples already clipped to the range, computed on ciphertexts, and the time of each step."""
        self.keygen()
        X = np.asarray(X, dtype=np.float64)
        t = [time.perf_counter()]
        request = self._client.encrypt(X)
        t.append(time.perf_counter())
        response = self._server.run(request)
        t.append(time.perf_counter())
        scores = self._client.decrypt(response)
        t.append(time.perf_counter())
        return scores, {"encrypt": t[1] - t[0], "server": t[2] - t[1], "decrypt": t[3] - t[2],
                        "request_bytes": len(request), "response_bytes": len(response)}
