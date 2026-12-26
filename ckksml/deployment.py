"""Client / server deployment of a compiled model.

    # developer (model owner)
    FHEModelDev("deploy/", model).save()              # -> deploy/server.zip, deploy/client.zip

    # client (data owner)
    client = FHEModelClient("deploy/", key_dir="keys/")
    client.generate_private_and_evaluation_keys()
    eval_keys = client.get_serialized_evaluation_keys()            # bytes -> server (once)
    enc_in = client.encrypt_serialize(X)                           # bytes -> server

    # server (only public material)
    server = FHEModelServer("deploy/")
    enc_out = server.run(enc_in, eval_keys)                        # bytes -> client

    # client
    y = client.predict(enc_out)            # or predict_proba / deserialize_decrypt

What each side holds:
* server.zip: crypto context + full CKKS program (weights, thresholds, approximations).
* client.zip: crypto context + the program's *client view*: the input box used for clipping (per-feature
  bounds of the calibration data, widened by input_margin), the packing layout and the clear
  post-processing; no weights, thresholds, leaf values, training points or approximation intervals.
* Secret key: only on the client. The server receives public evaluation keys (relinearization +
  the rotation keys the program needs) and ciphertexts.

Wire format for ciphertexts / keys (client <-> server) is a small length-prefixed binary container
with a JSON header: no pickle is ever deserialized from the other party. ``*.zip`` artifacts written
by ``FHEModelDev`` contain pickles and must come from the trusted model owner.
"""

import json
import os
import pickle
import struct
import threading
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import engine
from .base import strip_caches
from .ckks.context import refreshing
from .ckks.libraries import get_library
from .ckks.params import CKKSParams
from .common.utils import to_numpy_2d

MAGIC = b"CKKSML1\n"


def _pack(header: dict, blobs: Sequence[bytes]) -> bytes:
    """MAGIC | len(header) | header JSON | (len(blob) | blob)*"""
    h = json.dumps({**header, "n_blobs": len(blobs)}).encode()
    parts = [MAGIC, struct.pack("<Q", len(h)), h]
    for b in blobs:
        parts += [struct.pack("<Q", len(b)), b]
    return b"".join(parts)


def _unpack(data: bytes):
    if not data.startswith(MAGIC):
        raise ValueError("Not a ckksml payload")
    try:
        pos = len(MAGIC)
        (hl,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        if pos + hl > len(data):
            raise ValueError("Truncated ckksml payload")
        header = json.loads(data[pos:pos + hl])
        pos += hl
        blobs = []
        for _ in range(int(header["n_blobs"])):
            (bl,) = struct.unpack_from("<Q", data, pos)
            pos += 8
            if pos + bl > len(data):
                raise ValueError("Truncated ckksml payload")
            blobs.append(data[pos:pos + bl])
            pos += bl
    except (struct.error, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed ckksml payload") from exc
    if pos != len(data):
        raise ValueError("Malformed ckksml payload: trailing bytes")
    return header, blobs


def _write_private(path: Path, data: bytes) -> None:
    """Write a file that only its owner can read (the secret key)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.chmod(path, 0o600)


def _backend_of(meta: dict) -> str:
    """The CKKS library of an artifact (artifacts written before ckksml had several libraries are OpenFHE)."""
    return str(meta.get("backend", "openfhe"))


def _load_context(meta: dict, data: bytes):
    return get_library(_backend_of(meta)).load_context(data, int(meta["slots"]))


def _check_backend(header: dict, expected: str, what: str) -> None:
    got = header.get("backend", "openfhe")
    if got != expected:
        raise ValueError(f"These {what} come from the {got} backend, but the model was compiled with {expected}; "
                         "the client and the server must use the same backend")


# ----------------------------------------------------------------------------- developer
class FHEModelDev:
    """Model owner: writes the artifacts of a compiled model.

    ``save()`` writes ``server.zip`` (crypto context and the full CKKS program) and ``client.zip``
    (crypto context and the program's client view, without weights) to ``path_dir``.
    """

    def __init__(self, path_dir: str, model=None):
        self.path_dir = Path(path_dir)
        self.model = model

    def save(self) -> Path:
        """Write ``server.zip`` and ``client.zip`` and return the folder."""
        m = self.model
        m._check_compiled()
        ctx = m.fhe_circuit_.context
        program = strip_caches(m.program_)
        linear = isinstance(m.fhe_circuit_, engine.EngineCircuit)      # the engine evaluates the whole model at once
        client_context = ctx.lib.save_context()
        server_context = ctx.lib.save_server() if linear else client_context
        meta = {"model": type(m).__name__, "slots": ctx.slots, "rotations": list(ctx.rotations),
                "params": ctx.describe(), "library": "ckksml", "backend": ctx.library.name,
                "backend_version": ctx.library.version()}
        classes = getattr(m.sklearn_model_, "classes_", None)
        self.path_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.path_dir / "server.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("crypto_context.bin", server_context)
            z.writestr("program.pkl", pickle.dumps(engine.WholeModel(program) if linear else program))
            z.writestr("meta.json", json.dumps(meta, default=str))
        view = program.client_view() if hasattr(program, "client_view") else program
        view = engine.WholeModel(view) if linear else view
        with zipfile.ZipFile(self.path_dir / "client.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("crypto_context.bin", client_context)
            z.writestr("client.pkl", pickle.dumps({"program": view, "classes": classes}))
            client_params = {k: v for k, v in meta["params"].items()
                             if k not in ("max_abs_value_bound", "op_counts_per_group")}
            if "bootstrapping" in client_params:       # the bound of the model's values stays on the server
                client_params["bootstrapping"] = {k: v for k, v in client_params["bootstrapping"].items()
                                                  if k != "log2_value_bound"}
            client_meta = dict(meta, params=client_params)
            z.writestr("meta.json", json.dumps(client_meta, default=str))
        return self.path_dir


# ----------------------------------------------------------------------------- client
class FHEModelClient:
    """Data owner: generates the keys, encrypts the inputs and decrypts the results.

    ``path_dir`` holds the ``client.zip`` written by ``FHEModelDev``; it must come from the trusted
    model owner. With ``key_dir``, the keys are stored there and reused by later clients; the secret
    key file is readable by its owner only.
    """

    def __init__(self, path_dir: str, key_dir: str | None = None):
        with zipfile.ZipFile(Path(path_dir) / "client.zip") as z:
            context = z.read("crypto_context.bin")
            spec = pickle.loads(z.read("client.pkl"))
            self.meta = json.loads(z.read("meta.json"))
        self.backend = _backend_of(self.meta)
        self.lib = _load_context(self.meta, context)
        self.program, self.classes = spec["program"], spec["classes"]
        self.slots = int(self.meta["slots"])
        self.key_dir = Path(key_dir) if key_dir else None
        self.keys = None

    @property
    def cc(self):
        """The OpenFHE crypto context (OpenFHE backend only)."""
        return self.lib.cc

    def generate_private_and_evaluation_keys(self, force: bool = False):
        """Create the key pair and the evaluation keys, or load them from ``key_dir``."""
        if self.keys is not None and not force:
            return
        sk_path = self.key_dir / "secret_key.bin" if self.key_dir else None
        if sk_path is not None and sk_path.exists() and not force:
            self.lib.load_keys((self.key_dir / "public_key.bin").read_bytes(), sk_path.read_bytes())
            self.keys = (self.lib.public_key, self.lib.secret_key)
            self._eval_keys = (self.key_dir / "evaluation_keys.bin").read_bytes()
            return
        self.lib.keygen(self.meta["rotations"])
        self.keys = (self.lib.public_key, self.lib.secret_key)
        blobs = self.lib.save_evaluation_keys()
        self._eval_keys = _pack({"kind": "evaluation_keys", "rotations": bool(self.meta["rotations"]),
                                 "bootstrapping": "bootstrapping" in self.meta.get("params", {}),
                                 "backend": self.backend}, blobs)
        if self.key_dir is not None:
            self.key_dir.mkdir(parents=True, exist_ok=True)
            _write_private(self.key_dir / "secret_key.bin", self.lib.save_secret_key())
            (self.key_dir / "public_key.bin").write_bytes(self.lib.save_public_key())
            (self.key_dir / "evaluation_keys.bin").write_bytes(self._eval_keys)

    def get_serialized_evaluation_keys(self) -> bytes:
        """The public evaluation keys to send to the server (once per key pair)."""
        self.generate_private_and_evaluation_keys()
        return self._eval_keys

    def encrypt_serialize(self, X) -> bytes:
        """Clip, pack and encrypt X; returns the serialized input ciphertexts."""
        self.generate_private_and_evaluation_keys()
        X = self.program.preprocess(to_numpy_2d(X))
        layout = self.program.layout(self.slots, n_samples=len(X))
        blobs, sizes = [], []
        for vecs in layout.pack(X):
            sizes.append(len(vecs))
            for v in vecs:
                blobs.append(self.lib.save_ciphertext(self.lib.encrypt(np.ascontiguousarray(v, dtype=np.float64))))
        return _pack({"kind": "input", "n": len(X), "group_sizes": sizes, "backend": self.backend}, blobs)

    def deserialize_decrypt(self, serialized_result: bytes) -> np.ndarray:
        """Raw FHE outputs (before the clear post-processing), shape (n, n_outputs)."""
        self.generate_private_and_evaluation_keys()
        header, blobs = _unpack(serialized_result)
        _check_backend(header, self.backend, "results")
        n = int(header["n"])
        layout = self.program.layout(self.slots, n_samples=n)
        groups, k = [], 0
        for size in header["group_sizes"]:
            outs = []
            for b in blobs[k:k + size]:
                outs.append(self.lib.decrypt(self.lib.load_ciphertext(b), self.slots))
            groups.append(outs)
            k += size
        return layout.unpack(groups, n)

    def predict(self, serialized_result: bytes) -> np.ndarray:
        """Decrypt the server's result and return the predictions, as the model's ``predict``."""
        idx = self.program.postprocess_predict(self.deserialize_decrypt(serialized_result))
        if getattr(self.program, "returns_labels", False):   # multi-output models return labels directly
            return idx
        return np.asarray(self.classes)[idx] if self.classes is not None else idx

    def predict_proba(self, serialized_result: bytes) -> np.ndarray:
        """Decrypt the server's result and return the probabilities, as the model's ``predict_proba``."""
        return self.program.postprocess_proba(self.deserialize_decrypt(serialized_result))


# ----------------------------------------------------------------------------- server
class FHEModelServer:
    """Server: evaluates the model on encrypted inputs with the client's public evaluation keys.

    ``path_dir`` holds the ``server.zip`` written by ``FHEModelDev``; it must come from the trusted
    model owner. The server never sees the secret key or clear data.
    """

    def __init__(self, path_dir: str):
        with zipfile.ZipFile(Path(path_dir) / "server.zip") as z:
            context = z.read("crypto_context.bin")
            self.program = pickle.loads(z.read("program.pkl"))
            self.meta = json.loads(z.read("meta.json"))
        self.backend = _backend_of(self.meta)
        self.lib = _load_context(self.meta, context)
        self.slots = int(self.meta["slots"])
        self._loaded_keys = None
        # one request at a time: the CKKS library holds one client's evaluation keys, and a request that loaded
        # other keys while this one runs would compute with the wrong ones
        self._lock = threading.RLock()

    @property
    def cc(self):
        """The OpenFHE crypto context (OpenFHE backend only)."""
        return self.lib.cc

    def _params(self) -> CKKSParams:
        """The parameters the depth analysis of the program depends on (for the bootstrapping evaluator)."""
        return CKKSParams(scaling_technique=self.meta.get("params", {}).get("scaling_technique", "FLEXIBLEAUTO"))

    def load_evaluation_keys(self, serialized_evaluation_keys: bytes):
        """Load a client's evaluation keys; ``run`` calls it and skips keys already loaded."""
        with self._lock:
            self._load_evaluation_keys(serialized_evaluation_keys)

    def _load_evaluation_keys(self, serialized_evaluation_keys: bytes):
        if self._loaded_keys == serialized_evaluation_keys:
            return
        header, blobs = _unpack(serialized_evaluation_keys)
        if header.get("kind") != "evaluation_keys":
            raise ValueError("Not an evaluation-key payload")
        _check_backend(header, self.backend, "evaluation keys")
        if not blobs or (header.get("rotations") and self.lib.separate_rotation_keys and len(blobs) < 2):
            raise ValueError("Malformed evaluation-key payload")
        bootstrapping = bool(self.meta.get("params", {}).get("bootstrapping"))
        if bootstrapping and not header.get("bootstrapping"):
            raise ValueError("This model bootstraps: the evaluation keys must include the bootstrapping keys")
        self.lib.load_evaluation_keys(blobs if header.get("rotations") or bootstrapping else blobs[:1])
        self._loaded_keys = serialized_evaluation_keys

    def run(self, serialized_encrypted_data: bytes, serialized_evaluation_keys: bytes) -> bytes:
        """Evaluate the model on the encrypted inputs and return the encrypted outputs.

        Requests from several threads are safe and run one after the other; each one uses every core."""
        with self._lock:
            return self._run(serialized_encrypted_data, serialized_evaluation_keys)

    def _run(self, serialized_encrypted_data: bytes, serialized_evaluation_keys: bytes) -> bytes:
        self._load_evaluation_keys(serialized_evaluation_keys)
        header, blobs = _unpack(serialized_encrypted_data)
        if header.get("kind") != "input":
            raise ValueError("Not an encrypted-input payload")
        _check_backend(header, self.backend, "encrypted inputs")
        sizes = header.get("group_sizes")
        if (not isinstance(sizes, list) or not all(isinstance(s, int) and s >= 0 for s in sizes)
                or sum(sizes) != len(blobs) or not isinstance(header.get("n"), int) or header["n"] < 1):
            raise ValueError("Malformed encrypted-input payload")
        n = int(header["n"])
        layout = self.program.layout(self.slots, n_samples=n)
        backend = refreshing(self.lib.evaluator(), get_library(self.backend), self._params(),
                             self.meta.get("params", {}).get("bootstrapping"))
        out_blobs: list[bytes] = []
        out_sizes = []
        k = 0
        for g, size in enumerate(header["group_sizes"]):
            if size != layout.n_inputs(g):
                raise ValueError("Input does not match the model's packing layout")
            cts = [self.lib.load_ciphertext(b) for b in blobs[k:k + size]]
            k += size
            outs = backend.ready(self.program.forward(backend, cts, layout, g))
            out_sizes.append(len(outs))
            out_blobs.extend(self.lib.save_ciphertext(c) for c in outs)
        return _pack({"kind": "output", "n": n, "group_sizes": out_sizes, "backend": self.backend}, out_blobs)
