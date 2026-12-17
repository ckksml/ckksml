"""CKKS program for kernel models: SVC, NuSVC, SVR, NuSVR and KernelRidge.

    out_k(x) = sum_i C[k, i] K(s_i, x) + b[k]          (s_i: support vectors / training points)

Kernels (scikit-learn definitions):

  linear    K = s.x                         collapsed to one linear form per output: exact, depth 1
  poly      K = (gamma s.x + coef0)^degree  exact polynomial of a linear form
  rbf       K = exp(-gamma ||x - s||^2)     u = ||x - s||^2 computed exactly (depth 1), then
                                            exp(-gamma u) by one Chebyshev interpolant
  sigmoid   K = tanh(gamma s.x + coef0)     Chebyshev interpolant of tanh

Packing of the non-linear kernels (``KernelLayout``): slot = block * S + sample, one block per
support vector, S = next_pow2(batch size) samples per block. The client sends each feature tiled over
all blocks; the server subtracts (rbf) or multiplies by (poly, sigmoid) the support vector values as
plaintext vectors, so the kernel values of every (support vector, sample) pair in a ciphertext are
computed by one polynomial evaluation. A rotation sum over the blocks adds the weighted kernel values.
The number of polynomial evaluations is ceil(m * S / (N/2)) for m support vectors: one for small
batches, m for batches that fill the slots (the same as one ciphertext per support vector).

Guaranteed intervals: inputs are clipped to the calibration box, so the argument of each approximated
function lies in a range computed exactly from the box. For rbf, ||x - s||^2 is a sum of independent
per-feature terms, and its range over the box is the sum of the per-feature ranges of (x_f - s_f)^2.
For sigmoid, gamma s.x + coef0 is a linear form whose range is exact.

The approximation tolerance is set on the output: |error of out_k| <= approx_tol, so each kernel
value is approximated to approx_tol / max_k sum_i |C[k, i]|.
"""


import numpy as np

from ..ckks.approx import ChebyshevApprox
from ..common.utils import next_pow2
from .core import BlockLayout, CKKSProgram, FeatureMajorLayout, InputBox
from .linear import _design_sign

KERNELS = ("linear", "poly", "rbf", "sigmoid", "ball")


class _NegExpScaled:
    """u -> exp(-gamma u) (picklable)."""

    def __init__(self, gamma):
        self.gamma = float(gamma)

    def __call__(self, u):
        return np.exp(-self.gamma * np.asarray(u, dtype=np.float64))


class KernelLayout(BlockLayout):
    """One block per support vector; the client tiles each feature over every block."""

    kind = "kernel"

    def server_constants(self):  # support vectors and coefficients
        return self.program.chunk_constants(self.S, self.blocks_per_ct)


class KernelProgram(CKKSProgram):
    def __init__(self, box: InputBox, clip: bool, S: np.ndarray, C: np.ndarray, b: np.ndarray, kernel: str,
                 gamma: float, degree: int, coef0: float, task: str, output: str = "score",
                 approx: dict | None = None, ovo_classes: int = 0, feature_weights=None):
        super().__init__(box, clip, packing="feature" if kernel == "linear" else "kernel")
        # rbf with one length scale per feature: u = sum_f w_f (x_f - s_f)^2 (one more level)
        self.fw = None if feature_weights is None else np.asarray(feature_weights, dtype=np.float64)
        if kernel not in KERNELS:
            raise ValueError(f"kernel={kernel!r} is not supported in FHE; use one of {KERNELS}")
        keep = np.flatnonzero(np.any(np.atleast_2d(np.asarray(C)) != 0, axis=0))   # drop zero coefficients
        self.S = np.asarray(S, dtype=np.float64)[keep]
        self.C = np.atleast_2d(np.asarray(C, dtype=np.float64))[:, keep]
        self.b = np.atleast_1d(np.asarray(b, dtype=np.float64)).reshape(-1)
        self.kernel, self.gamma, self.degree, self.coef0 = kernel, float(gamma), int(degree), float(coef0)
        self.task, self.output = task, output
        self.approx = approx or {}
        self.ovo_classes = ovo_classes          # > 2: outputs are one-vs-one decision values
        self.n_out = self.C.shape[0]
        self.n_features = len(box.lo)
        self._chunk_cache = {}

    # ------------------------------------------------------------------ ranges
    def arg_ranges(self):
        """Exact range over the box of the argument of each kernel evaluation (per support vector):
        u = ||x - s||^2 for rbf, gamma s.x + coef0 for poly and sigmoid."""
        lo, hi, S = np.asarray(self.box.lo), np.asarray(self.box.hi), self.S
        if self.kernel in ("rbf", "ball"):
            a, c = (lo[None, :] - S) ** 2, (hi[None, :] - S) ** 2
            inside = (lo[None, :] <= S) & (hi[None, :] >= S)
            w = np.ones(S.shape[1]) if self.fw is None else self.fw
            return np.where(inside, 0.0, np.minimum(a, c)) @ w, np.maximum(a, c) @ w
        ranges = np.array([self.box.linear_range(self.gamma * s, self.coef0) for s in S])
        return ranges[:, 0], ranges[:, 1]

    def _pad_arg_range(self):
        """Argument range of the padding blocks (support vector = box centre)."""
        c, lo, hi = self.box.center, np.asarray(self.box.lo), np.asarray(self.box.hi)
        if self.kernel in ("rbf", "ball"):
            w = np.ones(len(c)) if self.fw is None else self.fw
            return 0.0, float(np.maximum((lo - c) ** 2, (hi - c) ** 2) @ w)
        return self.box.linear_range(self.gamma * c, self.coef0)

    def kernel_bound(self) -> float:
        """Upper bound on |K| over the box."""
        if self.kernel in ("rbf", "sigmoid"):
            return 1.0 + float(self.approx.get("kernel_tol", 0.0))
        if self.kernel == "ball":
            return 1.0 + 1e-2
        if self.kernel == "poly":
            lo, hi = self.arg_ranges()
            plo, phi = self._pad_arg_range()
            return float(max(np.maximum(np.abs(lo), np.abs(hi)).max(), abs(plo), abs(phi)) ** self.degree)
        return 0.0

    def value_bound(self) -> float:
        xmax = np.maximum(np.abs(self.box.lo), np.abs(self.box.hi))
        bound = float(max(xmax.max(), 1.0))
        if self.kernel == "linear":
            Wc = self.C @ self.S
            return max(bound, float((np.abs(Wc) @ xmax + np.abs(self.b)).max()))
        lo, hi = self.arg_ranges()
        plo, phi = self._pad_arg_range()
        bound = max(bound, float(np.abs(lo).max()), float(np.abs(hi).max()), abs(plo), abs(phi))
        if self.kernel in ("rbf", "ball"):   # x_f - s_f and its square
            span = np.maximum(np.abs(self.box.hi - self.S.min(axis=0)), np.abs(self.S.max(axis=0) - self.box.lo))
            bound = max(bound, float(span.max()), float((span ** 2).max()))
        else:                      # partial sums of gamma s.x
            bound = max(bound, float((np.abs(self.gamma * self.S) @ xmax + abs(self.coef0)).max()))
        Kmax = self.kernel_bound()
        return max(bound, Kmax, float((np.abs(self.C).sum(axis=1) * Kmax + np.abs(self.b)).max()))

    def client_view(self) -> "KernelProgram":
        import copy

        view = copy.copy(self)
        view.S = view.C = view.b = None
        view.approx, view._chunk_cache = {}, {}
        return view

    # ------------------------------------------------------------------ layout and constants
    def trace_counts(self, slots):
        return [1]

    def extra_rotations(self, slots):
        """Block sums rotate by S * 2^i; S depends on the batch size of each call, so every power of two
        below the slot count may be needed (non-linear kernels only)."""
        if self.kernel == "linear":
            return set()
        return {1 << k for k in range(int(np.log2(slots)))}

    def layout(self, slots, n_samples):
        if self.kernel == "linear":
            return FeatureMajorLayout(self.n_features, slots, n_samples, fill=self.box.center)
        return KernelLayout(self, slots, n_samples)

    def chunk_constants(self, S: int, blocks_per_ct: int):
        """Per chunk of support vectors: per-feature plaintext vectors (support vector values, repeated
        over the S samples of each block) and per-output coefficient vectors; padding blocks hold the
        box centre with coefficient 0."""
        key = (S, blocks_per_ct)
        if key in self._chunk_cache:
            return self._chunk_cache[key]
        m, slots = len(self.S), S * blocks_per_ct
        n_chunks = max(1, -(-m // blocks_per_ct))
        chunks = []
        for ch in range(n_chunks):
            idx = np.arange(ch * blocks_per_ct, min(m, (ch + 1) * blocks_per_ct))
            used = len(idx)
            count = min(blocks_per_ct, next_pow2(used))       # blocks that the rotation sum must add
            SV = np.tile(self.box.center, (blocks_per_ct, 1))
            SV[:used] = self.S[idx]
            coef = np.zeros((self.n_out, blocks_per_ct))
            coef[:, :used] = self.C[:, idx]
            scale = self.gamma if self.kernel not in ("rbf", "ball") else 1.0
            feats = [np.ascontiguousarray(np.repeat(scale * SV[:, f], S)[:slots]) for f in range(self.n_features)]
            alphas = [np.ascontiguousarray(np.repeat(coef[k], S)[:slots]) for k in range(self.n_out)]
            chunks.append({"feats": feats, "alphas": alphas, "count": count})
        self._chunk_cache[key] = chunks
        return chunks

    # ------------------------------------------------------------------ forward
    def _kernel_chunk(self, B, inputs, ch):
        if self.kernel in ("rbf", "ball"):   # u = sum_f (x_f - s_f)^2   (depth 1)
            sq = [B.square(B.sub(x, sv)) for x, sv in zip(inputs, ch["feats"])]
            u = B.sum(sq) if self.fw is None else B.wsum(sq, self.fw)
            if self.kernel == "ball":        # [u <= r^2] = step((r^2 - u) / R)
                a = self.approx
                return B.step(B.add(B.mul(u, -1.0 / a["R"]), a["r2"] / a["R"]), a["sign"])
            return B.cheb(u, self.approx["kernel"])  # K = exp(-gamma u)
        t = B.add(B.sum([B.mul(x, gs) for x, gs in zip(inputs, ch["feats"])]), self.coef0)   # gamma s.x + coef0
        if self.kernel == "poly":
            return t if self.degree == 1 else B.poly(t, [0.0] * self.degree + [1.0])
        return B.cheb(t, self.approx["kernel"])

    def forward(self, B, inputs, layout, group):
        if self.kernel == "linear":
            Wc = self.C @ self.S
            outs = [B.wsum(inputs, Wc[k], float(self.b[k])) for k in range(self.n_out)]
        else:
            acc = [None] * self.n_out
            for ch in layout.consts:
                K = self._kernel_chunk(B, inputs, ch)
                for k in range(self.n_out):
                    t = B.rot_sum(B.mul(K, ch["alphas"][k]), layout.S, ch["count"])
                    acc[k] = t if acc[k] is None else B.add(acc[k], t)
            outs = [B.add(a, float(self.b[k])) if self.b[k] != 0 else a for k, a in enumerate(acc)]
        if self.output == "label":
            return [B.step(B.mul(outs[0], 1.0 / self.approx["R"]), self.approx["sign"])]
        return outs

    # ------------------------------------------------------------------ clear post-processing
    def _ovo_votes(self, dec):
        """libsvm voting: pair (i, j) votes for i when its decision value is > 0, else for j."""
        n = self.ovo_classes
        votes = np.zeros((len(dec), n), dtype=np.int64)
        p = 0
        for i in range(n):
            for j in range(i + 1, n):
                pos = dec[:, p] > 0
                votes[pos, i] += 1
                votes[~pos, j] += 1
                p += 1
        return votes

    def postprocess_predict(self, raw):
        if self.task == "regression":
            return raw.ravel() if raw.shape[1] == 1 else raw
        if self.output == "label":
            return (raw[:, 0] > 0.5).astype(int)
        if self.ovo_classes > 2:
            return np.argmax(self._ovo_votes(raw), axis=1)    # first maximum, as libsvm
        return (raw[:, 0] > 0).astype(int)

    def postprocess_decision(self, raw):
        if self.output != "score":
            raise ValueError("decision_function needs fhe_output='score'")
        return raw.ravel() if raw.shape[1] == 1 else raw

    def postprocess_proba(self, raw):
        raise ValueError("predict_proba of kernel SVMs uses Platt scaling and pairwise coupling inside libsvm; "
                         "it is not available for encrypted inference (use decision_function or predict)")

    def describe(self):
        d = {"model": f"kernel:{self.kernel}", "fhe_output": self.output, "support_vectors": len(self.S),
             "n_outputs": self.n_out, "gamma": self.gamma}
        a = self.approx.get("kernel")
        if a is not None:
            d.update({"kernel_degree": a.degree, "kernel_interval": [a.lo, a.hi], "kernel_max_err": a.max_error})
        if "sign" in self.approx:
            d["sign"] = self.approx["sign"].to_dict()
        return d


def build_kernel_program(est, X: np.ndarray, S, C, b, kernel: str, gamma: float, degree: int, coef0: float,
                         task: str, ovo_classes: int = 0, feature_weights=None) -> KernelProgram:
    box = InputBox(X, est.input_margin, getattr(est, "input_bounds", None))
    Xc = box.with_center(box.clip(X) if est.clip_inputs else X)
    output = getattr(est, "fhe_output", "score")
    if output not in ("score", "label"):
        raise ValueError("kernel models support fhe_output='score' or 'label'")
    if output == "label" and (task != "classification" or ovo_classes > 2):
        raise ValueError("fhe_output='label' is available for binary kernel classifiers only")
    prog = KernelProgram(box, est.clip_inputs, S, C, b, kernel, gamma, degree, coef0, task, output,
                         ovo_classes=ovo_classes, feature_weights=feature_weights)
    approx: dict = {}
    if kernel in ("rbf", "sigmoid") and len(prog.S):
        lo, hi = prog.arg_ranges()
        plo, phi = prog._pad_arg_range()
        a_lo, a_hi = float(min(lo.min(), plo)), float(max(hi.max(), phi))
        if a_hi - a_lo < 1e-9:
            a_hi = a_lo + 1e-3
        weight = max(float(np.abs(prog.C).sum(axis=1).max()), 1e-12)
        tol = est.approx_tol / weight
        func, name = (_NegExpScaled(gamma), "exp_neg") if kernel == "rbf" else (np.tanh, "tanh")
        approx["kernel"] = ChebyshevApprox.fit(name, a_lo, a_hi, degree=est.approx_degree, tol=tol,
                                               max_degree=est.max_approx_degree, func=func)
        approx["kernel_tol"] = approx["kernel"].max_error
    prog.approx = approx
    if output == "label":
        if kernel == "linear":
            lo, hi = box.linear_range((prog.C @ prog.S)[0], float(prog.b[0]))
            R = max(abs(lo), abs(hi), 1e-12)
        else:
            R = float(np.abs(prog.C[0]).sum() * prog.kernel_bound() + abs(prog.b[0]))
        dec = est.sklearn_model_.decision_function(Xc).ravel()
        approx["R"] = R
        approx["sign"] = _design_sign(est, np.abs(dec) / R)
    return prog
