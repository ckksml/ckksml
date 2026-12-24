"""CKKS programs and data layouts (packing of client data into SIMD slots).

A ``CKKSProgram`` is what ``compile`` produces for a model: constants, calibrated ranges, polynomial
approximations and the encrypted forward pass. A ``Layout`` decides how a batch of samples is
packed into slot vectors (the client encrypts one ciphertext per vector) and how outputs are read.
A batch is split into groups; ``pack`` yields the vectors of one group at a time, so the client holds
the plaintext of one group, not of the whole batch.

Layouts
-------
FeatureMajor  ("column" packing)   vector f, slot s  = X[s, f]
    + no rotations at all (linear layers are weighted sums of ciphertexts, ``EvalLinearWSum``)
    + one ciphertext per feature holds N/2 samples -> best throughput for large batches
    - always ``n_features`` input ciphertexts, even for one sample

SampleMajor   ("row" packing)      slot s*B + f      = X[s, f],   B = next_pow2(n_features)
    + one ciphertext holds N/(2B) samples -> 1 input ciphertext for small batches (smallest request)
    - inner products need log2(B) rotations (rotation keys; each rotation is a key switch, so a
      one-sample request can take longer to evaluate than a full FeatureMajor group)

Block         (kernels, packed MLPs, trees)   slot b*S + s = X[s, f] in every block b
    + the server puts different constants (support vectors, neurons, trees) in different blocks
    - S = next_pow2(batch) samples per group, capped by the number of blocks a program needs

``packing="auto"`` uses SampleMajor when the batch fits in one ciphertext, FeatureMajor otherwise.
"""

import warnings
from collections.abc import Iterator, Sequence

import numpy as np

from ..common.utils import next_pow2


class CKKSInputRangeWarning(UserWarning):
    """Inputs outside the range calibrated by ``compile`` were clipped to it before encryption, so the
    predictions of those samples can differ from the clear model."""


class InputBox:
    """Per-feature calibration box [lo, hi]; inputs are clipped into it on the client side.

    Clipping is what makes the ranges of every later approximation *guaranteed* (not just observed
    on calibration data): e.g. the score of a linear model over a box is exactly bounded by interval
    arithmetic.
    """

    def __init__(self, X: np.ndarray, margin: float = 0.0, bounds=None):
        """``bounds``: the ``input_bounds`` parameter (ckksml.bounds); None takes the minimum and maximum of X."""
        from ..bounds import resolve

        lo, hi = resolve(bounds, np.asarray(X, dtype=np.float64))
        width = np.maximum(hi - lo, 1e-12)
        self.lo = lo - margin * width
        self.hi = hi + margin * width

    def with_center(self, X: np.ndarray) -> np.ndarray:
        """Calibration rows plus the box centre. Unused slots are padded with the centre (a statistic,
        not a training record, so it can ship in the client artifact); adding it to the calibration
        set puts it inside every data-calibrated range, so padding never leaves an approximation
        interval."""
        return np.vstack([X, self.center[None, :]])

    def clip(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.lo, self.hi)

    @property
    def center(self) -> np.ndarray:
        return (np.asarray(self.lo) + np.asarray(self.hi)) / 2.0

    def linear_range(self, w: np.ndarray, b: float = 0.0):
        """Exact [min, max] of w.x + b over the box (interval arithmetic is exact for one linear form)."""
        w = np.asarray(w, dtype=np.float64)
        lo = np.where(w >= 0, w * self.lo, w * self.hi).sum() + b
        hi = np.where(w >= 0, w * self.hi, w * self.lo).sum() + b
        return float(lo), float(hi)


# ==============================================================================================
class Layout:
    n_groups: int

    def n_inputs(self, group: int) -> int:
        raise NotImplementedError

    def pack_group(self, X: np.ndarray, group: int) -> list[np.ndarray]:
        """Slot vectors of one group (the client encrypts one ciphertext per vector)."""
        raise NotImplementedError

    def pack(self, X: np.ndarray) -> Iterator[list[np.ndarray]]:
        """Slot vectors of every group, one group at a time."""
        for g in range(self.n_groups):
            yield self.pack_group(X, g)

    def unpack(self, outs_per_group: list[list[np.ndarray]], n: int) -> np.ndarray:
        raise NotImplementedError

    # Several data owners in one request (ckksml/multiparty.py) need to know which sample each slot belongs to.
    def input_owner(self, group: int) -> np.ndarray:
        """Index (in the whole batch) of the sample whose values each slot of the group's input vectors holds;
        -1 for padding."""
        raise NotImplementedError(f"{type(self).__name__} does not support several data owners")

    def output_owner(self, group: int) -> np.ndarray:
        """Index of the sample whose result each slot of the group's outputs holds, -1 for slots that hold no
        result (intermediate values that may mix samples)."""
        raise NotImplementedError(f"{type(self).__name__} does not support several data owners")


class FeatureMajorLayout(Layout):
    """``fill``: value of each feature in unused slots. Padding with the centre of the calibration
    box (not 0, which may lie outside it) keeps every slot inside the approximation ranges, so
    polynomials never blow up in slots nobody reads."""

    kind = "feature"

    def __init__(self, n_features: int, slots: int, n_samples: int, fill=None):
        self.n_features, self.slots = n_features, slots
        self.per_group = slots
        self.n_groups = max(1, -(-n_samples // slots))
        self.fill = np.zeros(n_features) if fill is None else np.asarray(fill, dtype=np.float64)

    def n_inputs(self, group):
        return self.n_features

    def pack_group(self, X, g):
        part = X[g * self.slots:(g + 1) * self.slots]
        vecs = []
        for f in range(self.n_features):
            v = np.full(self.slots, self.fill[f])
            v[:len(part)] = part[:, f]
            vecs.append(v)
        return vecs

    def unpack(self, outs_per_group, n):
        cols = [np.stack([o[: self.slots] for o in outs], axis=1) for outs in outs_per_group]
        return np.concatenate(cols, axis=0)[:n]

    def input_owner(self, group):       # sample i of the group in slot i; operations stay in their slot
        return group * self.slots + np.arange(self.slots)

    output_owner = input_owner


class SampleMajorLayout(Layout):
    kind = "sample"

    def __init__(self, n_features: int, slots: int, n_samples: int, block: int = None, fill=None):
        self.n_features, self.slots = n_features, slots
        self.block = block or next_pow2(n_features)
        if self.block > slots:
            raise ValueError("feature block larger than the number of slots")
        self.per_group = slots // self.block
        self.n_groups = max(1, -(-n_samples // self.per_group))
        self.fill = np.zeros(n_features) if fill is None else np.asarray(fill, dtype=np.float64)

    def n_inputs(self, group):
        return 1

    def pack_group(self, X, g):
        part = X[g * self.per_group:(g + 1) * self.per_group]
        v = np.zeros(self.slots)
        m = np.zeros((self.per_group, self.block))
        m[:, : self.n_features] = self.fill
        m[: len(part), : self.n_features] = part
        v[: self.per_group * self.block] = m.ravel()
        return [v]

    def unpack(self, outs_per_group, n):
        """Output k of sample s is read at slot s*block (each output is its own ciphertext)."""
        cols = [np.stack([o[: self.per_group * self.block: self.block] for o in outs], axis=1)
                for outs in outs_per_group]
        return np.concatenate(cols, axis=0)[:n]

    def input_owner(self, group):
        owner = np.full(self.slots, -1)
        used = self.per_group * self.block
        owner[:used] = group * self.per_group + np.arange(used) // self.block
        return owner

    def output_owner(self, group):
        """Only slot s*block: the rotations that sum a block bring values of the next sample into its other
        slots."""
        owner = np.full(self.slots, -1)
        owner[: self.per_group * self.block: self.block] = group * self.per_group + np.arange(self.per_group)
        return owner

    def start_mask(self, inside: float = 1.0, outside: float = 0.0) -> np.ndarray:
        """``inside`` at slot s*block (where results are read), ``outside`` everywhere else."""
        out = np.full(self.slots, outside)
        out[: self.per_group * self.block: self.block] = inside
        return out

    def tile(self, w: Sequence[float]) -> np.ndarray:
        """Repeat a per-feature vector in every sample block (plaintext operand)."""
        blk = np.zeros(self.block)
        blk[: len(w)] = w
        out = np.zeros(self.slots)
        out[: self.per_group * self.block] = np.tile(blk, self.per_group)
        return out


class BlockLayout(Layout):
    """slot = block * S + sample: a group holds S = next_pow2(batch) samples (at most ``max_samples``),
    repeated by the client in each of the slots // S blocks; the server places different constants in
    different blocks. Subclasses build those constants in ``server_constants`` and may change the
    per-sample input values (``sample_rows``) and the value of unused sample positions (``pad_row``)."""

    def __init__(self, program, slots: int, n_samples: int, max_samples: int = None):
        self.program, self.slots = program, slots
        self.S = min(next_pow2(n_samples), max_samples or slots)
        self.blocks_per_ct = slots // self.S
        self.n_groups = max(1, -(-n_samples // self.S))
        self._consts = None

    @property
    def consts(self):
        """Server-side constants for this block size, built on first use (the client never needs them)."""
        if self._consts is None:
            self._consts = self.server_constants()
        return self._consts

    def server_constants(self):
        raise NotImplementedError

    def n_inputs(self, group):
        return len(self.program.box.lo)

    def sample_rows(self, X: np.ndarray) -> np.ndarray:
        """Input values of each sample, one row per sample (default: the features)."""
        return X

    def pad_row(self) -> np.ndarray:
        """Values of an unused sample position: the box centre, inside every approximation range."""
        return self.program.box.center

    def pack_group(self, X, g):
        rows = self.sample_rows(X[g * self.S:(g + 1) * self.S])
        block = np.tile(np.asarray(self.pad_row(), dtype=np.float64), (self.S, 1))
        block[: len(rows)] = rows
        return [np.tile(block[:, k], self.blocks_per_ct) for k in range(block.shape[1])]

    def unpack(self, outs_per_group, n):
        rows = [np.stack([o[: self.S] for o in outs], axis=1) for outs in outs_per_group]
        return np.concatenate(rows, axis=0)[:n]

    def input_owner(self, group):
        """Sample s of the group in slot b*S + s of every block; the programs rotate by multiples of S only, so a
        slot never receives the values of another sample."""
        return group * self.S + np.arange(self.slots) % self.S

    output_owner = input_owner


def choose_layout(packing: str, n_features: int, slots: int, n_samples: int, fill=None) -> Layout:
    if packing == "feature":
        return FeatureMajorLayout(n_features, slots, n_samples, fill=fill)
    if packing == "sample":
        return SampleMajorLayout(n_features, slots, n_samples, fill=fill)
    if packing != "auto":
        raise ValueError("packing must be 'auto', 'feature' or 'sample'")
    sm = SampleMajorLayout(n_features, slots, n_samples, fill=fill)
    return sm if sm.n_groups == 1 else FeatureMajorLayout(n_features, slots, n_samples, fill=fill)


# ==============================================================================================
class CKKSProgram:
    """Base program: input box + clipping; subclasses implement forward and post-processing."""

    def trace_counts(self, slots: int) -> list[int]:
        """Batch sizes ``compile`` dry-runs, so that every layout the program may pick is traced
        (depth = max over them, rotation keys = union)."""
        if self.packing == "auto":
            return [1, slots + 1]
        return [1]

    def extra_rotations(self, slots: int) -> set:
        """Rotation indices needed by layouts that are not traced (default: none)."""
        return set()

    def value_bound(self) -> float:
        """Upper bound on |value| of every slot of every ciphertext of the program. It limits the
        CKKS scale (values must stay below 2^(first_mod - scale - 1) to decrypt). Default: inputs."""
        return float(max(np.abs(self.box.lo).max(), np.abs(self.box.hi).max(), 1.0))

    def __init__(self, box: InputBox, clip: bool, packing: str = "feature"):
        self.box, self.clip, self.packing = box, clip, packing

    #: True when clipping to the box cannot change any output (trees whose thresholds all lie inside the
    #: box); clipping then never warns
    clip_is_exact = False

    #: optional client-side transformation applied before clipping (e.g. binarization of inputs for
    #: BernoulliNB). It must use only public hyper-parameters, since the client artifact holds it.
    input_transform = None

    def preprocess(self, X: np.ndarray) -> np.ndarray:
        if self.input_transform is not None:
            X = self.input_transform(X)
        if not np.all(np.isfinite(X)):
            raise ValueError("Input contains NaN or infinite values after the client-side steps")
        if X.shape[1] != len(self.box.lo):
            hint = (" A 1D array is read as a single feature: use X.reshape(1, -1) for a single sample."
                    if X.shape[1] == 1 else "")
            raise ValueError(f"Expected {len(self.box.lo)} features, got {X.shape[1]}.{hint}")
        if not self.clip:
            return X
        Xc = self.box.clip(X)
        if not self.clip_is_exact:
            _warn_clipped(X, Xc)
        return Xc


def _warn_clipped(X: np.ndarray, Xc: np.ndarray) -> None:
    changed = Xc != X
    rows = int(np.count_nonzero(changed.any(axis=1)))
    if not rows:
        return
    feats = np.flatnonzero(changed.any(axis=0))
    shown = ", ".join(str(int(f)) for f in feats[:8]) + (", ..." if len(feats) > 8 else "")
    warnings.warn(f"{rows} of {len(X)} samples have values outside the range calibrated by compile(X) (feature "
                  f"columns {shown}). They were clipped to that range before encryption, so their predictions can "
                  "differ from the clear model. Call compile with data that covers every expected input, or widen "
                  "the range with input_margin.", CKKSInputRangeWarning, stacklevel=5)


class Binarizer:
    """x -> 1.0 if x > threshold else 0.0 (picklable, so it can ship in the client artifact)."""

    def __init__(self, threshold: float):
        self.threshold = float(threshold)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) > self.threshold).astype(np.float64)

    def layout(self, slots: int, n_samples: int) -> Layout:
        raise NotImplementedError

    def forward(self, B, inputs: list, layout: Layout, group: int) -> list:
        raise NotImplementedError

    def describe(self) -> dict:
        return {}


class OneHot:
    """Category indices -> one-hot columns (feature by feature), for CategoricalNB. Categories outside
    [0, n_categories - 1] are clipped to the nearest one (scikit-learn raises an error for them)."""

    def __init__(self, n_categories):
        self.n_categories = [int(n) for n in n_categories]

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        cols = []
        for f, n in enumerate(self.n_categories):
            idx = np.clip(np.rint(X[:, f]).astype(np.int64), 0, n - 1)
            cols.append(np.eye(n)[idx])
        return np.hstack(cols)
