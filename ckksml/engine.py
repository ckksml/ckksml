"""Linear models on ckksml-engine (https://github.com/enkando/ckksml-engine), an experimental engine made for ckksml.

The other backends run a program one CKKS operation at a time. The engine has an instruction for a whole linear
model, so a model with ``fhe_output="score"`` does not go through ``program.forward`` and has no CKKS context of the
usual kind. The other models run on the engine's ciphertext operations (``ckksml.ckks.libraries.engine``). The engine
is used only when it is asked for by name, ``CKKSParams(backend="ckksml-engine")``, and has had no external review.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from .ckks.libraries import LibraryContext, get_library
from .ckks.libraries.engine import LINEAR_CLIENT, LINEAR_SERVER, NAME, SECURITY, package
from .ckks.params import CKKSParams
from .programs.linear import LinearProgram

#: largest error of a score, relative to the largest score the input ranges allow (absolute below 1)
PRECISION = 1e-9


def runs(program, params: CKKSParams) -> bool:
    """Whether the instruction for linear models can evaluate ``program``. It always clips the inputs, and chooses
    its own ring, scale and packing."""
    return (isinstance(program, LinearProgram) and program.output == "score" and program.clip and params.secure
            and params == CKKSParams(security_level=params.security_level, backend=params.backend))


class WholeModel:
    """A linear program as the instruction runs it, for ``ckksml.deployment``: one request holds every sample. The
    clear steps (clipping, labels, probabilities) are those of the program."""

    def __init__(self, program):
        self.program = program

    def __getattr__(self, name):
        if name == "program" or name.startswith("__"):       # while it is unpickled
            raise AttributeError(name)
        return getattr(self.program, name)

    def layout(self, slots: int, n_samples: int | None = None) -> WholeModel:
        return self

    def n_inputs(self, group: int) -> int:
        return 1

    def pack(self, X: np.ndarray):
        yield [X]

    def forward(self, evaluator, requests, layout, group: int):
        return [evaluator.run(requests[0])]

    def unpack(self, groups, n: int) -> np.ndarray:
        return groups[0][0]


class LinearContext(LibraryContext):
    """The client or the server of the instruction, with the interface of the CKKS contexts. Ciphertexts are the bytes
    to send. The only key is the secret one."""

    def __init__(self, library, spec: bytes = b"", server: bytes = b""):
        self.library, self._spec, self._server = library, spec, server
        self._runner = package().LinearServer.from_bytes(server) if server else None
        self.secret_key = None

    def estimate_key_bytes(self, n_rotations: int) -> int:
        return 0

    def keygen(self, rotations=()) -> None:
        self.secret_key, self.public_key = package().LinearClient.from_spec(self._spec), True

    def encrypt(self, X: np.ndarray) -> bytes:
        return self.secret_key.encrypt(np.asarray(X, dtype=np.float64))

    def decrypt(self, response: bytes, length: int | None = None) -> np.ndarray:
        return self.secret_key.decrypt(response)

    def evaluator(self) -> LinearContext:
        return self

    def run(self, request: bytes) -> bytes:
        """The server: from encrypted samples to encrypted scores."""
        return self._runner.run(request)

    def ready(self, values) -> list:
        return list(values)

    def save_context(self) -> bytes:
        """What a client needs. It does not contain the model."""
        return LINEAR_CLIENT + self._spec

    def save_server(self) -> bytes:
        """What the server needs, with the model."""
        return LINEAR_SERVER + self._server

    def save_public_key(self) -> bytes:
        return b""

    def save_secret_key(self) -> bytes:
        return self.secret_key.to_bytes()

    def load_keys(self, public_key: bytes, secret_key: bytes) -> None:
        self.secret_key, self.public_key = package().LinearClient.from_bytes(bytes(secret_key)), True

    def save_evaluation_keys(self) -> list[bytes]:
        return [b""]

    def load_evaluation_keys(self, blobs) -> None:
        pass

    def save_ciphertext(self, ct: bytes) -> bytes:
        return ct

    def load_ciphertext(self, data: bytes) -> bytes:
        return bytes(data)


class EngineCircuit:
    """What ``compile`` returns for this backend (``model.fhe_circuit_``), in place of ``CKKSCircuit``."""

    def __init__(self, program, params: CKKSParams):
        engine = package()
        self.program, self.program_depth, self.op_counts = program, 0, {}
        self.version = engine.__version__
        weights = np.array([w for w, _ in program.forms], dtype=np.float64)
        intercepts = np.array([b for _, b in program.forms], dtype=np.float64)
        self.plan = engine.LinearPlan(weights, intercepts, np.asarray(program.box.lo, dtype=np.float64),
                                      np.asarray(program.box.hi, dtype=np.float64),
                                      precision=PRECISION * max(1.0, program.value_bound()),
                                      security=SECURITY[params.security_level])
        library = get_library(NAME)
        self.lib = LinearContext(library, self.plan.spec(), self.plan.server().to_bytes())
        # what the estimators and the deployment read from the context of the other backends
        self.context = SimpleNamespace(library=library, lib=self.lib, ring_dim=self.plan.ring_size, depth=0,
                                       scale_bits=None, slots=self.plan.ring_size // 2, rotations=[], bootstrap=None,
                                       describe=self.describe, activate=lambda: None)

    def keygen(self, force: bool = False):
        """Create the secret key. There are no other keys."""
        if force or not self.lib.has_keys:
            self.lib.keygen()
        return self

    def key_sizes(self) -> dict[str, int]:
        return {"eval_keys_bytes": 0, "public_key_bytes": 0}

    def describe(self) -> dict[str, Any]:
        return {"backend": NAME, "backend_version": self.version, "ring_dim": self.plan.ring_size,
                "log2_Q": self.plan.modulus_bits, "score_error_bound": self.plan.error,
                "program_depth": 0, **self.program.describe()}

    def run(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Scores of samples already clipped to the range, computed on ciphertexts, and the time of each step."""
        self.keygen()
        X = np.asarray(X, dtype=np.float64)
        t = [time.perf_counter()]
        request = self.lib.encrypt(X)
        t.append(time.perf_counter())
        response = self.lib.evaluator().run(request)
        t.append(time.perf_counter())
        scores = self.lib.decrypt(response)
        t.append(time.perf_counter())
        return scores, {"encrypt": t[1] - t[0], "server": t[2] - t[1], "decrypt": t[3] - t[2],
                        "request_bytes": len(request), "response_bytes": len(response)}
