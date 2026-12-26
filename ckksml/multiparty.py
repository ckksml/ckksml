"""Several data owners, one encrypted request: multiparty CKKS on the lattigo backend.

The parties (hospitals, banks, ...) hold additive shares of one secret key; no party, and not the server, can
decrypt alone. Each party encrypts its own samples under the collective public key, the server adds the requests
into one batch (CKKS packs many samples per ciphertext, so the parties share the cost of the run), evaluates the
model, and keeps for each party only the slots of its own samples. Every party then helps switch each party's
results to that party's own key, so each party decrypts its own predictions and nothing else.

    # model owner: compile with multiparty=True and deploy as usual
    model = LogisticRegression(ckks_params=CKKSParams(backend="lattigo", multiparty=True)).fit(X, y).compile(X)
    FHEModelDev("deploy/", model).save()

    server = MultipartyServer("deploy/", n_parties=3)
    parties = [MultipartyClient("deploy/", party=i, n_parties=3) for i in range(3)]

    # keys, two rounds (once)
    setup = server.setup()
    answer = server.combine_key_shares([p.key_shares(setup) for p in parties])
    server.combine_relinearization_shares([p.relinearization_share(answer) for p in parties])

    # a request: every party sends its samples, every party helps decrypt
    batch = server.batch([len(X0), len(X1), len(X2)])
    output = server.run([p.encrypt_serialize(X, batch) for p, X in zip(parties, (X0, X1, X2))])
    results = server.combine_decryption_shares(output, [p.decryption_shares(output) for p in parties])
    y0 = parties[0].predict(results[0])

Messages are bytes in ckksml's payload format; how they travel between the parties and the server is up to the
application. Every message names its kind, its backend and its party, and is checked on arrival.

Security model. The parties and the server follow the protocol (semi-honest), and the server does not collude
with a party: a server allied with party k could ask every party for decryption shares of another party's
ciphertexts aimed at party k, which no party can tell from its own results. A party alone learns only its own
predictions, and the server alone learns nothing. The shares of a decryption carry Gaussian noise of standard
deviation 2^noise_flooding_bits, which hides each party's secret key in them. It leaves an error of standard
deviation 2^(noise_flooding_bits - scale bits) * sqrt(n_parties * ring_dim / 2) in the results: about 1e-4 with
the default 30 bits, the 50-bit scale chosen for these models and two parties. The keys of a party live in its
MultipartyClient, for one session.
"""

from __future__ import annotations

import os

import numpy as np

from .ckks.context import FLOODING_BITS
from .common.utils import to_numpy_2d
from .deployment import FHEModelClient, FHEModelServer, _check_backend, _pack, _unpack

__all__ = ["MultipartyClient", "MultipartyServer"]


def _check_multiparty(meta: dict) -> None:
    if not meta.get("params", {}).get("multiparty"):
        raise ValueError("This model was not compiled for several data owners; compile it with "
                         "CKKSParams(backend='lattigo', multiparty=True)")


def _read(data: bytes, kind: str, backend: str, n_blobs: int | None = None):
    header, blobs = _unpack(data)
    if header.get("kind") != kind:
        raise ValueError(f"Expected a {kind} message, got {header.get('kind')!r}")
    _check_backend(header, backend, f"{kind} messages")
    if n_blobs is not None and len(blobs) != n_blobs:
        raise ValueError(f"Malformed {kind} message")
    return header, blobs


def _counts(header: dict, n_parties: int) -> list[int]:
    counts = header.get("counts")
    if (not isinstance(counts, list) or len(counts) != n_parties
            or not all(isinstance(c, int) and c >= 0 for c in counts) or sum(counts) < 1):
        raise ValueError("Malformed batch: it needs a number of samples (>= 0) per party")
    return counts


def _by_party(messages, kind: str, backend: str, n_parties: int):
    """The messages of every party, in party order (each party exactly once)."""
    if len(messages) != n_parties:
        raise ValueError(f"Expected {n_parties} {kind} messages, got {len(messages)}")
    out = [None] * n_parties
    for m in messages:
        header, blobs = _read(m, kind, backend)
        k = header.get("party")
        if not isinstance(k, int) or not 0 <= k < n_parties or out[k] is not None:
            raise ValueError(f"{kind} messages must come from parties 0 to {n_parties - 1}, each once")
        out[k] = (header, blobs)
    return out


class _Batch:
    """Where the samples of each party go in a request: party k's samples follow those of the parties before it."""

    def __init__(self, program, slots: int, counts: list[int]):
        self.counts = counts
        self.n = sum(counts)
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(int)
        self.layout = program.layout(slots, n_samples=self.n)

    def owner_party(self, samples: np.ndarray) -> np.ndarray:
        """Party of each sample index; -1 for padding (indices outside the batch)."""
        party = np.searchsorted(self.offsets, samples, side="right") - 1
        return np.where((samples >= 0) & (samples < self.n), party, -1)

    def groups_of(self, k: int) -> list[int]:
        """Groups whose outputs hold results of party k."""
        return [g for g in range(self.layout.n_groups)
                if np.any(self.owner_party(self.layout.output_owner(g)) == k)]


class MultipartyServer(FHEModelServer):
    """The server of a multiparty model: aggregates the keys, runs the joint requests, combines the decryptions.

    ``path_dir`` holds the ``server.zip`` of a model compiled with ``CKKSParams(multiparty=True)``.
    """

    def __init__(self, path_dir: str, n_parties: int):
        super().__init__(path_dir)
        _check_multiparty(self.meta)
        if not isinstance(n_parties, int) or n_parties < 2:
            raise ValueError("n_parties must be an integer >= 2")
        self.n_parties = n_parties
        self.seed = os.urandom(32)          # public: the common random polynomials of the key protocols
        self.keys_ready = False

    def setup(self) -> bytes:
        """The public parameters of the session, for every party."""
        return _pack({"kind": "multiparty_setup", "backend": self.backend, "n_parties": self.n_parties,
                      "seed": self.seed.hex()}, [])

    def combine_key_shares(self, messages) -> bytes:
        """First round: the parties' key shares, one message per party. Returns the answer for every party."""
        parties = _by_party(messages, "multiparty_keys", self.backend, self.n_parties)
        if any(len(blobs) != 1 for _, blobs in parties):
            raise ValueError("Malformed multiparty_keys message")
        with self._lock:                                    # the keys of a request that is running stay in place
            answer = self.lib.mp_server_round1(self.seed, self.meta["rotations"], [blobs[0] for _, blobs in parties])
        return _pack({"kind": "multiparty_keys_answer", "backend": self.backend, "n_parties": self.n_parties},
                     [answer])

    def combine_relinearization_shares(self, messages) -> None:
        """Second round: the collective evaluation keys are ready after it."""
        parties = _by_party(messages, "multiparty_relinearization", self.backend, self.n_parties)
        if any(len(blobs) != 1 for _, blobs in parties):
            raise ValueError("Malformed multiparty_relinearization message")
        with self._lock:
            self.lib.mp_server_round2([blobs[0] for _, blobs in parties])
            self.keys_ready = True

    def batch(self, counts) -> bytes:
        """A request with ``counts[k]`` samples of party k: where each party puts its samples."""
        counts = [int(c) for c in counts]
        _counts({"counts": counts}, self.n_parties)
        return _pack({"kind": "multiparty_batch", "backend": self.backend, "counts": counts}, [])

    def run(self, requests) -> bytes:
        """Add the parties' encrypted samples into one batch, evaluate the model, and keep for each party only the
        slots of its own results. Returns the output, for every party (``decryption_shares``)."""
        with self._lock:
            return self._run_batch(requests)

    def _run_batch(self, requests) -> bytes:
        if not self.keys_ready:
            raise RuntimeError("The multiparty keys are not ready: run the two key rounds first")
        parties = _by_party(requests, "multiparty_input", self.backend, self.n_parties)
        counts = _counts(parties[0][0], self.n_parties)
        sizes = parties[0][0].get("group_sizes")
        if any(h.get("counts") != counts or h.get("group_sizes") != sizes for h, _ in parties):
            raise ValueError("The requests of the parties are not for the same batch")
        batch = _Batch(self.program, self.slots, counts)
        layout = batch.layout
        if (not isinstance(sizes, list) or len(sizes) != layout.n_groups
                or any(s != layout.n_inputs(g) for g, s in enumerate(sizes))
                or any(len(blobs) != sum(sizes) for _, blobs in parties)):
            raise ValueError("The requests do not match the model's packing layout")
        B = self.lib.evaluator()
        outputs, k = [], 0
        for g, size in enumerate(sizes):
            cts = []
            for i in range(size):
                parts = [self.lib.load_ciphertext(blobs[k + i]) for _, blobs in parties]
                acc = parts[0]
                for p in parts[1:]:
                    acc = B.add(acc, p)
                cts.append(acc)
            k += size
            outputs.append(B.ready(self.program.forward(B, cts, layout, g)))
        blobs, plan = [], []
        for party in range(self.n_parties):
            groups = batch.groups_of(party)
            plan.append(groups)
            for g in groups:
                mask = (batch.owner_party(layout.output_owner(g)) == party).astype(np.float64)
                blobs += [self.lib.save_ciphertext(B.mul(o, mask)) for o in outputs[g]]
        n_outputs = [len(o) for o in outputs]
        return _pack({"kind": "multiparty_output", "backend": self.backend, "counts": counts, "groups": plan,
                      "n_outputs": n_outputs}, blobs)

    def combine_decryption_shares(self, output: bytes, shares) -> list[bytes]:
        """Every party's decryption shares of ``output``; returns the result of each party, in party order."""
        header, blobs = _read(output, "multiparty_output", self.backend)
        parties = _by_party(shares, "multiparty_decryption", self.backend, self.n_parties)
        if any(len(b) != len(blobs) for _, b in parties):
            raise ValueError("Every party must send one decryption share per ciphertext of the output")
        results, k = [], 0
        for party, groups in enumerate(header["groups"]):
            count = sum(header["n_outputs"][g] for g in groups)
            switched = []
            for i in range(k, k + count):
                ct = self.lib.load_ciphertext(blobs[i])
                switched.append(self.lib.save_ciphertext(
                    self.lib.mp_decrypt_combine(ct, [b[i] for _, b in parties])))
            k += count
            results.append(_pack({"kind": "multiparty_result", "backend": self.backend, "party": party,
                                  "counts": header["counts"], "groups": groups,
                                  "n_outputs": header["n_outputs"]}, switched))
        return results


class MultipartyClient(FHEModelClient):
    """Party ``party`` (0 to n_parties - 1) of a multiparty model: holds its share of the secret key, encrypts its
    samples, helps decrypt every party's results and decrypts its own.

    ``noise_flooding_bits``: log2 of the standard deviation of the noise that hides this party's key share in its
    decryption shares (see the module documentation for the precision it costs).
    """

    def __init__(self, path_dir: str, party: int, n_parties: int, noise_flooding_bits: float = FLOODING_BITS):
        super().__init__(path_dir)
        _check_multiparty(self.meta)
        if not (isinstance(n_parties, int) and n_parties >= 2 and isinstance(party, int) and 0 <= party < n_parties):
            raise ValueError("party must be an integer from 0 to n_parties - 1, with n_parties >= 2")
        self.party, self.n_parties = party, n_parties
        self.noise_flooding_bits = float(noise_flooding_bits)
        self.keys_ready = False

    def _header(self, kind: str, **extra) -> dict:
        return {"kind": kind, "backend": self.backend, "party": self.party, **extra}

    def generate_private_and_evaluation_keys(self, force: bool = False):
        raise RuntimeError("The keys of a multiparty model are made jointly: use key_shares and "
                           "relinearization_share")

    def get_serialized_evaluation_keys(self) -> bytes:
        raise RuntimeError("The server makes the evaluation keys of a multiparty model from the parties' shares")

    def key_shares(self, setup: bytes) -> bytes:
        """First round: this party's share of the secret key is sampled; its key shares for the server."""
        header, _ = _read(setup, "multiparty_setup", self.backend, 0)
        if header.get("n_parties") != self.n_parties:
            raise ValueError(f"The session has {header.get('n_parties')} parties, this client expects "
                             f"{self.n_parties}")
        seed = bytes.fromhex(str(header.get("seed", "")))
        if len(seed) < 16:
            raise ValueError("The session seed is too short")
        return _pack(self._header("multiparty_keys"), [self.lib.mp_party_round1(seed, self.meta["rotations"])])

    def relinearization_share(self, answer: bytes) -> bytes:
        """Second round: reads the collective public key; this party's relinearization share for the server."""
        header, blobs = _read(answer, "multiparty_keys_answer", self.backend, 1)
        if header.get("n_parties") != self.n_parties:
            raise ValueError("The answer of the server is for another number of parties")
        share = self.lib.mp_party_round2(blobs[0])
        self.keys_ready = True
        return _pack(self._header("multiparty_relinearization"), [share])

    def encrypt_serialize(self, X, batch: bytes) -> bytes:
        """This party's samples, encrypted under the collective key at the places ``batch`` gives them. The other
        parties' places hold zeros and the padding a 1/n_parties share of its value, so that the sum of the
        requests is the batch of all the samples."""
        if not self.keys_ready:
            raise RuntimeError("The multiparty keys are not ready: run the two key rounds first")
        header, _ = _read(batch, "multiparty_batch", self.backend, 0)
        counts = _counts(header, self.n_parties)
        X = self.program.preprocess(to_numpy_2d(X))
        if len(X) != counts[self.party]:
            raise ValueError(f"The batch has {counts[self.party]} samples of party {self.party}, got {len(X)}")
        b = _Batch(self.program, self.slots, counts)
        full = np.repeat(np.asarray(self.program.box.center, dtype=np.float64)[None, :], b.n, axis=0)
        full[b.offsets[self.party]:b.offsets[self.party + 1]] = X
        blobs, sizes = [], []
        for g, vecs in enumerate(b.layout.pack(full)):
            owner = b.owner_party(b.layout.input_owner(g))
            weight = np.where(owner == self.party, 1.0, np.where(owner < 0, 1.0 / self.n_parties, 0.0))
            sizes.append(len(vecs))
            for v in vecs:
                v = np.ascontiguousarray(v * weight[:len(v)], dtype=np.float64)
                blobs.append(self.lib.save_ciphertext(self.lib.encrypt(v)))
        return _pack(self._header("multiparty_input", counts=counts, group_sizes=sizes), blobs)

    def decryption_shares(self, output: bytes) -> bytes:
        """This party's share of the switch of every party's results to that party's own key."""
        if not self.keys_ready:
            raise RuntimeError("The multiparty keys are not ready")
        header, blobs = _read(output, "multiparty_output", self.backend)
        counts = _counts(header, self.n_parties)
        batch = _Batch(self.program, self.slots, counts)
        groups, n_outputs = header.get("groups"), header.get("n_outputs")
        expected = [batch.groups_of(k) for k in range(self.n_parties)]
        if groups != expected or n_outputs is None or len(n_outputs) != batch.layout.n_groups:
            raise ValueError("Malformed multiparty output")
        targets = [k for k in range(self.n_parties) for g in groups[k] for _ in range(n_outputs[g])]
        if len(targets) != len(blobs):
            raise ValueError("Malformed multiparty output")
        shares = [self.lib.mp_decrypt_share(self.lib.load_ciphertext(b), k, self.noise_flooding_bits)
                  for b, k in zip(blobs, targets)]
        return _pack(self._header("multiparty_decryption"), shares)

    def deserialize_decrypt(self, serialized_result: bytes) -> np.ndarray:
        """Raw outputs of this party's samples (before the clear post-processing), shape (n, n_outputs)."""
        header, blobs = _read(serialized_result, "multiparty_result", self.backend)
        if header.get("party") != self.party:
            raise ValueError(f"This result is for party {header.get('party')}, not {self.party}")
        counts = _counts(header, self.n_parties)
        batch = _Batch(self.program, self.slots, counts)
        groups, n_outputs = header.get("groups"), header.get("n_outputs")
        if groups != batch.groups_of(self.party) or len(n_outputs) != batch.layout.n_groups \
                or len(blobs) != sum(n_outputs[g] for g in groups):
            raise ValueError("Malformed multiparty result")
        outs, k = [], 0
        for g in range(batch.layout.n_groups):
            if g in groups:
                outs.append([self.lib.decrypt(self.lib.load_ciphertext(b), self.slots)
                             for b in blobs[k:k + n_outputs[g]]])
                k += n_outputs[g]
            else:
                outs.append([np.zeros(self.slots) for _ in range(n_outputs[g])])
        rows = batch.layout.unpack(outs, batch.n)
        return rows[batch.offsets[self.party]:batch.offsets[self.party + 1]]
