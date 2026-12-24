"""CKKS program for models whose scores are quadratic polynomials of the input (exact, no approximation).

    score_k(x) = sum_r A[k, r] * (U[r] . x + V[r])^2  +  W[k] . x  +  c[k]

* GaussianNB: U = identity (one square per feature, shared by every class), A = -1 / (2 var),
  W = theta / var. The joint log-likelihood is then computed exactly.
* QuadraticDiscriminantAnalysis: for class k, U rows are the scaled principal directions
  R_k S_k^(-1/2) of its covariance, V = -mu_k . U, A = -1/2 on its own rows.

Encrypted cost: one squaring per basis form (a unit form squares an input ciphertext directly,
depth 1; a general form costs one weighted sum and one squaring, depth 2), then one weighted sum
per output. Feature-major packing: one ciphertext per feature, N/2 samples per ciphertext.

``fhe_output``:
* "score" (default): the scores; the client applies argmax / softmax, as scikit-learn does.
* "label": one-hot of the argmax, computed with composite signs on the pairwise score differences.
  Each difference is again a quadratic form; its range over the clipping box is bounded by interval
  arithmetic, which guarantees the normalized input of the sign lies in [-1, 1].
"""


import numpy as np

from .core import CKKSProgram, FeatureMajorLayout, InputBox
from .linear import _design_sign, _softmax


class QuadraticProgram(CKKSProgram):
    def __init__(self, box: InputBox, clip: bool, U: np.ndarray, V: np.ndarray, A: np.ndarray, W: np.ndarray,
                 c: np.ndarray, output: str = "score", approx: dict | None = None):
        super().__init__(box, clip, packing="feature")
        self.U, self.V, self.A, self.W, self.c = (np.asarray(a, dtype=np.float64) for a in (U, V, A, W, c))
        self.output = output
        self.approx = approx or {}
        self.n_out = self.A.shape[0]
        self.n_features = self.U.shape[1]
        # basis forms equal to a single input feature are squared directly (one level less)
        self.unit = [int(np.flatnonzero(self.U[r])[0]) if (np.count_nonzero(self.U[r]) == 1
                     and self.U[r][np.flatnonzero(self.U[r])[0]] == 1.0 and self.V[r] == 0.0) else None
                     for r in range(len(self.U))]

    @property
    def pairs(self):
        return [(i, j) for i in range(self.n_out) for j in range(i + 1, self.n_out)]

    # ------------------------------------------------------------------ ranges
    def _square_ranges(self):
        """Exact range of each basis form over the box, and the range of its square."""
        lo, hi = np.empty(len(self.U)), np.empty(len(self.U))
        for r in range(len(self.U)):
            lo[r], hi[r] = self.box.linear_range(self.U[r], self.V[r])
        sq_lo = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(lo * lo, hi * hi))
        sq_hi = np.maximum(lo * lo, hi * hi)
        return lo, hi, sq_lo, sq_hi

    def form_range(self, a: np.ndarray, w: np.ndarray, c: float):
        """Guaranteed [min, max] of sum_r a_r (U_r.x + V_r)^2 + w.x + c over the box."""
        _, _, sq_lo, sq_hi = self._square_ranges()
        lo = np.minimum(a * sq_lo, a * sq_hi).sum()
        hi = np.maximum(a * sq_lo, a * sq_hi).sum()
        llo, lhi = self.box.linear_range(w, c)
        return float(lo + llo), float(hi + lhi)

    def value_bound(self) -> float:
        xmax = np.maximum(np.abs(self.box.lo), np.abs(self.box.hi))
        lo, hi, _, sq_hi = self._square_ranges()
        bound = float(max(xmax.max(), 1.0, np.abs(lo).max(initial=0), np.abs(hi).max(initial=0), sq_hi.max(initial=0)))
        for r in range(len(self.U)):  # partial sums of the weighted sum that builds each basis form
            bound = max(bound, float(np.abs(self.U[r]) @ xmax + abs(self.V[r])))
        for k in range(self.n_out):
            bound = max(bound, float(np.abs(self.A[k]) @ sq_hi + np.abs(self.W[k]) @ xmax + abs(self.c[k])))
        return bound

    def client_view(self) -> "QuadraticProgram":
        import copy

        view = copy.copy(self)
        view.U = view.V = view.A = view.W = view.c = None
        view.approx, view.unit = {}, []
        return view

    # ------------------------------------------------------------------ forward
    def layout(self, slots, n_samples):
        return FeatureMajorLayout(self.n_features, slots, n_samples, fill=self.box.center)

    def forward(self, B, inputs, layout, group):
        squares = []
        for r, f in enumerate(self.unit):
            if f is not None:
                squares.append(B.square(inputs[f]))
            else:
                squares.append(B.square(B.wsum(inputs, self.U[r], float(self.V[r]))))
        values = squares + list(inputs)
        if self.output == "score":
            return [B.wsum(values, np.concatenate([self.A[k], self.W[k]]), float(self.c[k])) for k in range(self.n_out)]
        if self.output != "label":
            raise ValueError(f"unsupported fhe_output {self.output!r}")
        R = self.approx["R"]
        args = []
        for (i, j), Rp in zip(self.pairs, R):  # (score_i - score_j) / R, folded into one weighted sum
            w = np.concatenate([self.A[i] - self.A[j], self.W[i] - self.W[j]]) / Rp
            args.append(B.wsum(values, w, float((self.c[i] - self.c[j]) / Rp)))
        steps = dict(zip(self.pairs, B.step_many(args, self.approx["sign"])))
        if self.n_out == 2:
            st = steps[(0, 1)]
            return [st, B.sub(B.mul(st, -1.0), -1.0)]
        onehot = []
        for i in range(self.n_out):
            fs = [steps[(i, j)] if i < j else B.sub(B.mul(steps[(j, i)], -1.0), -1.0)
                  for j in range(self.n_out) if j != i]
            onehot.append(B.product(fs))
        return onehot

    # ------------------------------------------------------------------ clear post-processing
    def postprocess_predict(self, raw):
        return np.argmax(raw, axis=1)

    def postprocess_proba(self, raw):
        if self.output != "score":
            raise ValueError("predict_proba needs fhe_output='score'")
        return _softmax(raw)

    def postprocess_decision(self, raw):
        if self.output != "score":
            raise ValueError("decision_function needs fhe_output='score'")
        return raw[:, 1] - raw[:, 0] if raw.shape[1] == 2 else raw

    def describe(self):
        d = {"model": "quadratic", "fhe_output": self.output, "basis_forms": len(self.U),
             "unit_forms": sum(f is not None for f in self.unit), "n_outputs": self.n_out}
        if "sign" in self.approx:
            d["sign"] = self.approx["sign"].to_dict()
        return d


def build_quadratic_program(est, X: np.ndarray, U, V, A, W, c) -> QuadraticProgram:
    box = InputBox(X, est.input_margin, getattr(est, "input_bounds", None))
    Xc = box.with_center(box.clip(X) if est.clip_inputs else X)
    output = est.fhe_output
    if output not in ("score", "label"):
        raise ValueError(f"{type(est).__name__} supports fhe_output='score' or 'label'")
    prog = QuadraticProgram(box, est.clip_inputs, U, V, A, W, c, output=output)
    if output == "label":
        R, margins = [], []
        Q = (Xc @ prog.U.T + prog.V) ** 2
        scores = Q @ prog.A.T + Xc @ prog.W.T + prog.c
        for i, j in prog.pairs:
            lo, hi = prog.form_range(prog.A[i] - prog.A[j], prog.W[i] - prog.W[j], prog.c[i] - prog.c[j])
            Rp = max(abs(lo), abs(hi), 1e-12)
            R.append(Rp)
            margins.append(np.abs(scores[:, i] - scores[:, j]) / Rp)
        prog.approx = {"R": R, "sign": _design_sign(est, np.concatenate(margins))}
    return prog
