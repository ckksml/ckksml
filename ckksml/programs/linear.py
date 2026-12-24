"""CKKS program shared by every linear model (regressors, classifiers, SVMs, SGD, GLMs).

Encrypted part, by ``fhe_output`` (the first row is the default):

  fhe_output   regressors        binary classifiers        multiclass classifiers       GLMs (log link)
  ----------   ---------------   -----------------------   --------------------------   ------------------
  "score"      X.W + b           X.W + b                   X.W + b                      X.W + b
  "proba"      -                 sigmoid(X.W+b)            softmax(X.W+b)               -
  "label"      -                 1[X.W+b > 0]              one-hot argmax               -
  "prediction" -                 -                         -                            exp(X.W + b)

Rationale for the extended modes (see DESIGN.md, section 3):
* "label": the server returns a step of the decision value, close to 0 or 1, which can feed further
  encrypted computation (e.g. a homomorphic count of predicted positives). It is not label-only access:
  the decrypted value is a real number that still depends on the margin inside the sign's uncertainty
  band (and, through the residual error, outside it), so a client choosing its queries can recover the
  decision function, as with "score" (Tramer et al., USENIX Security 2016).
* "proba"/"prediction": the server returns the *model output* (calibrated probability, expected
  count/claim) still encrypted, so it can be aggregated homomorphically (e.g. expected number of
  positives or total expected claims over a batch) before anyone decrypts anything.

With fhe_output="score" nothing is approximated, and the box only bounds the values: it is widened by
SCORE_RANGE_SLACK, so inputs moderately outside the calibration range are not clipped.

Approximation ranges are *guaranteed* when inputs are clipped to the calibration box: the range of a
linear form over a box is computed exactly with interval arithmetic ("box" mode). Exceptions, stated
by a CKKSApproximationWarning at compile time: the multiclass softmax when the guaranteed interval of
the sum of exponentials is too wide to invert (its ranges are then calibrated on data), and
range_mode="data" (ranges observed on the calibration data, widened by range_margin).
"""


import numpy as np

from ..ckks.approx import ChebyshevApprox, SignApprox
from .core import CKKSProgram, InputBox, SampleMajorLayout, choose_layout

#: fhe_output="score" evaluates only linear forms: no approximation interval depends on the input box, which
#: then only bounds the magnitude of the values (CKKS headroom). Its box is widened by this many calibration
#: widths on each side, so inputs up to that far outside the calibration range are computed exactly instead of
#: being clipped; the cost is at most log2(3) bits of headroom.
SCORE_RANGE_SLACK = 1.0


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def proba_rule(sk) -> str:
    """How scikit-learn turns the decision values of a fitted linear classifier into probabilities."""
    if not hasattr(sk, "predict_proba"):
        return "none"
    if getattr(sk, "loss", None) == "modified_huber":
        return "modified_huber"
    classes = getattr(sk, "classes_", None)
    if (type(sk).__name__ in ("LogisticRegression", "LogisticRegressionCV") and classes is not None
            and len(classes) == 2 and getattr(sk, "multi_class", "auto") == "multinomial"):
        return "binary_softmax"      # softmax([-d, d]) = sigmoid(2d)
    return "default"


def proba_from_decision(raw, multinomial, rule="default"):
    """scikit-learn's predict_proba of a linear classifier, from its decision values."""
    if rule == "none":
        raise AttributeError("this model has no predict_proba (as in scikit-learn)")
    if rule == "modified_huber":
        p = (np.clip(raw, -1, 1) + 1) / 2
        if p.shape[1] == 1:
            return np.stack([1 - p[:, 0], p[:, 0]], axis=1)
        s = p.sum(axis=1, keepdims=True)
        return np.where(s == 0, 1.0 / p.shape[1], p / np.where(s == 0, 1, s))
    if raw.shape[1] == 1:
        p = _sigmoid(2.0 * raw[:, 0] if rule == "binary_softmax" else raw[:, 0])
        return np.stack([1 - p, p], axis=1)
    if multinomial:
        return _softmax(raw)
    p = _sigmoid(raw)
    return p / p.sum(axis=1, keepdims=True)


class ExpApprox:
    """exp on [lo, hi] with range reduction: exp(x) = (exp(x / 2^k))^(2^k).

    A single interpolant of exp on a wide interval has a uniform *absolute* error, i.e. huge
    *relative* error for small outputs (bad for Poisson/Gamma means). Shrinking the interval by 2^k
    and squaring k times keeps the relative error ~2^k * (tiny base error), at cost k levels.
    """

    def __init__(self, lo: float, hi: float, tol_rel: float = 1e-4):
        self.lo, self.hi = float(lo), float(hi)
        width = max(abs(lo), abs(hi))
        self.k = max(0, int(np.ceil(np.log2(max(width, 1e-9)))))  # reduced argument in [-1, 1]
        s = 2.0 ** self.k
        self.base = ChebyshevApprox.fit("exp", lo / s - 1e-9, hi / s + 1e-9, tol=tol_rel * np.exp(-1) / (2 ** self.k))
        self.scale = s

    def __call__(self, x):
        y = self.base(np.asarray(x) / self.scale)
        for _ in range(self.k):
            y = y * y
        return y

    def eval(self, B, ct, prescaled: bool = False):
        """``prescaled``: the input already equals x / 2^k (folded into the linear weights)."""
        if not prescaled:
            ct = B.mul(ct, 1.0 / self.scale)
        y = B.cheb(ct, self.base)
        for _ in range(self.k):
            y = B.square(y)
        return y

    def describe(self):
        return {"exp_base_degree": self.base.degree, "exp_squarings": self.k, "exp_base_interval":
                [self.base.lo, self.base.hi]}


class LinearProgram(CKKSProgram):
    """y = X.W^T + b (W: n_out x n_features) followed by an optional encrypted output transform."""

    def __init__(self, W: np.ndarray, b: np.ndarray, box: InputBox, clip: bool, packing: str, *, task: str,
                 output: str, classes_multinomial: bool = True, approx: dict | None = None,
                 inverse_link: str | None = None):
        super().__init__(box, clip, packing)
        self.W = np.atleast_2d(np.asarray(W, dtype=np.float64))
        self.b = np.atleast_1d(np.asarray(b, dtype=np.float64)).reshape(-1)
        if self.b.size == 1 and self.W.shape[0] > 1:
            self.b = np.repeat(self.b, self.W.shape[0])
        self.task = task                      # "regression" | "classification" | "glm"
        self.output = output                  # "score" | "proba" | "label" | "prediction"
        self.multinomial = classes_multinomial
        self.inverse_link = inverse_link      # None | "exp" (GLM clear post-processing)
        self.approx = approx or {}
        self.n_out = self.W.shape[0]
        self.n_features = self.W.shape[1]
        self.forms = self._output_forms()     # list of (w, b) linear forms actually evaluated in FHE

    def value_bound(self) -> float:
        """Bound on every intermediate value: inputs, (partial) linear forms, approximation outputs."""
        xmax = np.maximum(np.abs(self.box.lo), np.abs(self.box.hi))
        bound = float(max(xmax.max(), 1.0))
        for w, c in self.forms:  # |sum_i w_i x_i + c| over the box, also covers partial rotation sums
            bound = max(bound, float(np.abs(w) @ xmax + abs(c)))
        a = self.approx
        if "exp" in a:
            bound = max(bound, float(np.exp(a["exp"].hi)) * 1.1)
        if "exp_c" in a:
            e_max = max(float(np.exp(e.hi - a["shift"])) for e in a["exp_c"])
            bound = max(bound, self.n_out * e_max * 1.1, 1.1 / a["inverse"].lo)
        return bound

    def client_view(self) -> "LinearProgram":
        """Copy without weights, biases or approximation ranges (what the client may hold)."""
        import copy

        view = copy.copy(self)
        view.W = view.b = None
        view.forms, view.approx = [], {}
        return view

    # ------------------------------------------------------------------ which linear forms run in FHE
    def _output_forms(self):
        W, b, o = self.W, self.b, self.output
        if o in ("score", "prediction") or (o == "proba" and self.n_out == 1):
            forms = [(W[k], b[k]) for k in range(self.n_out)]
            if o == "prediction":  # fold 1/2^k of the exp range reduction into the weights (no extra level)
                s = self.approx["exp"].scale
                forms = [(w / s, c / s) for w, c in forms]
            return forms
        if o == "proba":  # multinomial softmax on normalized scores s_k - (v.x + d)  (same softmax)
            Wf, bf = self.approx["Wf"], self.approx["bf"]
            return [(Wf[k], bf[k]) for k in range(self.n_out)]
        if o == "label" and self.n_out == 1:
            w, c = W[0], b[0]
            R = self.approx["R"][0]
            return [(w / R, c / R)]
        if o == "label":  # pairwise differences s_i - s_j (i < j), each normalized into [-1, 1]
            forms = []
            for (i, j), R in zip(self.pairs, self.approx["R"]):
                forms.append(((W[i] - W[j]) / R, (b[i] - b[j]) / R))
            return forms
        raise ValueError(f"Unsupported output {o!r}")

    @property
    def pairs(self):
        return [(i, j) for i in range(self.n_out) for j in range(i + 1, self.n_out)]

    # ------------------------------------------------------------------ layout / forward
    def _packing(self):
        # Non-linear outputs: in sample-major packing the slots between block starts hold partial
        # rotation sums (outside the calibrated ranges), which the polynomials would blow up.
        # "auto" therefore uses feature-major for them (no garbage slots at all).
        if self.output != "score" and self.packing == "auto":
            return "feature"
        return self.packing

    def trace_counts(self, slots):
        return [1, slots + 1] if self._packing() == "auto" else [1]

    def layout(self, slots, n_samples):
        return choose_layout(self._packing(), self.n_features, slots, n_samples, fill=self.box.center)

    def _safe_input(self, k: int) -> float:
        """A value inside the approximation interval of form k (used for unread slots)."""
        o, a = self.output, self.approx
        if o == "prediction":
            return 0.5 * (a["exp"].base.lo + a["exp"].base.hi)
        if o == "proba" and self.n_out == 1:
            return 0.5 * (a["sigmoid"].lo + a["sigmoid"].hi)
        if o == "proba":
            return 0.5 * (a["exp_c"][k].lo + a["exp_c"][k].hi)
        return 0.0  # sign inputs live in [-1, 1]

    def _linear(self, B, inputs, layout, w, c, k):
        if isinstance(layout, SampleMajorLayout):
            t = B.mul(inputs[0], layout.tile(w))
            t = B.rot_sum(t, 1, layout.block)
            t = B.add(t, c)
            if self.output != "score":  # forced sample packing: replace garbage slots by a safe value (+1 level)
                t = B.add(B.mul(t, layout.start_mask()), layout.start_mask(0.0, self._safe_input(k)))
            return t
        return B.wsum(inputs, w, c)

    def forward(self, B, inputs, layout, group):
        lin = [self._linear(B, inputs, layout, w, c, k) for k, (w, c) in enumerate(self.forms)]
        o = self.output
        if o == "score":
            return lin
        if o == "prediction":
            return [self.approx["exp"].eval(B, v, prescaled=True) for v in lin]
        if o == "proba" and self.n_out == 1:
            return [B.cheb(lin[0], self.approx["sigmoid"])]
        if o == "proba":
            exps = [B.cheb(v, a) for v, a in zip(lin, self.approx["exp_c"])]
            inv = B.cheb(B.sum(exps), self.approx["inverse"])
            return [B.mul(e, inv) for e in exps]
        if o == "label" and self.n_out == 1:
            return [B.step(lin[0], self.approx["sign"])]
        # multiclass one-hot: class i wins iff s_i > s_j for every j != i
        steps = dict(zip(self.pairs, B.step_many(list(lin[:len(self.pairs)]), self.approx["sign"])))
        onehot = []
        for i in range(self.n_out):
            factors = []
            for j in range(self.n_out):
                if j == i:
                    continue
                st = steps[(min(i, j), max(i, j))]
                factors.append(st if i < j else B.sub(B.mul(st, -1.0), -1.0))  # 1 - step  (no level)
            onehot.append(B.product(factors))
        return onehot

    # ------------------------------------------------------------------ clear post-processing (client)
    def postprocess_decision(self, raw):
        if self.output != "score":
            raise ValueError(f"decision_function needs fhe_output='score' (compiled with {self.output!r})")
        return raw.ravel() if raw.shape[1] == 1 else raw

    def postprocess_proba(self, raw):
        if self.output == "score":  # identical to scikit-learn's own post-processing
            return proba_from_decision(raw, self.multinomial, getattr(self, "proba_rule", "default"))
        if self.output == "proba":
            if raw.shape[1] == 1:
                p = np.clip(raw[:, 0], 0.0, 1.0)
                return np.stack([1 - p, p], axis=1)
            p = np.clip(raw, 0.0, None)
            return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-300)
        raise ValueError("predict_proba is not available when fhe_output='label' (only the label is decrypted)")

    def postprocess_predict(self, raw):
        if self.task != "classification":
            y = raw
            if self.output == "score" and self.inverse_link == "exp":
                y = np.exp(raw)  # GLM inverse link in the clear
            return y.ravel() if y.shape[1] == 1 else y
        if raw.shape[1] == 1:
            thr = 0.0 if self.output == "score" else 0.5
            return (raw[:, 0] > thr).astype(int)
        return np.argmax(raw, axis=1)

    def describe(self):
        d = {"model": "linear", "fhe_output": self.output, "n_linear_forms": len(self.forms),
             "packing": self.packing}
        for k, v in self.approx.items():
            if isinstance(v, ChebyshevApprox):
                d[f"{k}_degree"], d[f"{k}_interval"], d[f"{k}_max_err"] = v.degree, [v.lo, v.hi], v.max_error
            elif isinstance(v, SignApprox):
                d[f"{k}"] = v.to_dict()
            elif isinstance(v, ExpApprox):
                d.update(v.describe())
            elif isinstance(v, list) and v and isinstance(v[0], ChebyshevApprox):
                d[f"{k}_degrees"] = [a.degree for a in v]
        return d


# ==============================================================================================
def _ranges(box: InputBox, X: np.ndarray, forms, mode: str, margin: float):
    """[lo, hi] of each linear form: exact over the clipping box, or observed on data (+ margin)."""
    out = []
    for w, c in forms:
        if mode == "box":
            out.append(box.linear_range(w, c))
        else:
            v = X @ w + c
            lo, hi = float(v.min()), float(v.max())
            pad = margin * max(hi - lo, 1e-9)
            out.append((lo - pad, hi + pad))
    return out


def build_linear_program(est, X: np.ndarray, W, b, task: str, multinomial: bool = True,
                         inverse_link: str | None = None, output: str | None = None,
                         box: InputBox | None = None) -> LinearProgram:
    """Calibrate everything the chosen ``fhe_output`` needs and return the program. ``box``: input
    box to use instead of the one observed on X (a neural network passes its propagated intervals)."""
    output = output or getattr(est, "fhe_output", "score")
    if box is None:
        margin = est.input_margin + (SCORE_RANGE_SLACK if output == "score" else 0.0)
        box = InputBox(X, margin, getattr(est, "input_bounds", None))
        Xc = box.with_center(box.clip(X) if est.clip_inputs else X)
    else:
        # the caller (a neural network) already propagated its padding row through the earlier
        # layers and included it in X; the centre of a propagated interval box is not a reachable state
        Xc = box.clip(X) if est.clip_inputs else X
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    b = np.atleast_1d(np.asarray(b, dtype=np.float64)).reshape(-1)
    n_out = W.shape[0]
    approx: dict = {}
    mode = getattr(est, "range_mode", "box")
    margin = getattr(est, "range_margin", 0.1)
    tol = getattr(est, "approx_tol", 1e-3)
    deg = getattr(est, "approx_degree", None)

    if task == "classification" and output in ("proba", "label") and n_out == 1:
        lo, hi = _ranges(box, Xc, [(W[0], b[0])], mode, margin)[0]
        if output == "proba":
            approx["sigmoid"] = ChebyshevApprox.fit("sigmoid", lo, hi, degree=deg, tol=tol)
        else:
            R = max(abs(lo), abs(hi), 1e-12)
            approx["R"] = [R]
            approx["sign"] = _design_sign(est, np.abs(Xc @ W[0] + b[0]) / R)
    elif task == "classification" and output == "proba":
        if not multinomial:
            raise ValueError("fhe_output='proba' for multiclass requires a multinomial (softmax) model")
        # softmax(s) = softmax(s - r(x)) for any r. With r(x) = v.x + d fitted (least squares) to the
        # log-sum-exp of the scores on the calibration data, sum_k exp(s_k - r) stays close to 1 for
        # every sample, so 1/sum is approximated on a narrow interval. r is folded into the weights.
        S = Xc @ W.T + b
        lse = S.max(axis=1) + np.log(np.exp(S - S.max(axis=1, keepdims=True)).sum(axis=1))
        A = np.hstack([Xc, np.ones((len(Xc), 1))])
        sol = np.linalg.lstsq(A, lse, rcond=None)[0]
        Wf, bf = W - sol[:-1], b - sol[-1]
        approx["Wf"], approx["bf"] = Wf, bf
        rng = _ranges(box, Xc, [(Wf[k], bf[k]) for k in range(n_out)], "data", max(margin, 0.25))
        guaranteed = None
        if mode == "box":    # exact ranges of the shifted scores over the box, and of the largest one
            brng = _ranges(box, Xc, [(Wf[k], bf[k]) for k in range(n_out)], "box", 0.0)
            guaranteed = (brng, _min_max_linear(box, Wf, bf))
        approx["exp_c"], approx["inverse"], approx["shift"] = _softmax_approx(Xc @ Wf.T + bf, rng, tol, deg,
                                                                              guaranteed)
    elif task == "classification" and output == "label":
        pairs = [(i, j) for i in range(n_out) for j in range(i + 1, n_out)]
        forms = [(W[i] - W[j], b[i] - b[j]) for i, j in pairs]
        rng = _ranges(box, Xc, forms, "box", 0.0)
        approx["R"] = [max(abs(lo), abs(hi), 1e-12) for lo, hi in rng]
        margins = np.concatenate([np.abs(Xc @ w + c) / R for (w, c), R in zip(forms, approx["R"])])
        approx["sign"] = _design_sign(est, margins)
    elif task == "glm" and output == "prediction":
        lo, hi = _ranges(box, Xc, [(W[0], b[0])], mode, margin)[0]
        approx["exp"] = ExpApprox(lo, hi, tol_rel=getattr(est, "approx_tol", 1e-4))
    elif output not in ("score",):
        raise ValueError(f"fhe_output={output!r} is not supported for this model")

    return LinearProgram(W, b, box, est.clip_inputs, est.packing, task=task, output=output,
                         classes_multinomial=multinomial, approx=approx, inverse_link=inverse_link)


#: largest s_hi / s_lo for which 1/x on [s_lo, s_hi] is evaluated. Measured by running the interpolant on
#: ciphertexts at 128-bit security: a ratio of 1.8e4 decrypts with |exec - sim| = 1.6e-4 (degree 1007); a ratio
#: of 3.8e6 fails to decode (the interpolant amplifies CKKS noise past the decoding limit).
MAX_INVERSE_RATIO = 5e4


def _min_max_linear(box, W, b):
    """min over the box of max_k (W_k.x + b_k), by linear programming: an exact lower bound of the largest
    score (None if the solver fails; the caller then uses max_k min_x)."""
    try:
        from scipy.optimize import linprog

        n, d = W.shape
        c = np.zeros(d + 1)
        c[-1] = 1.0
        res = linprog(c, A_ub=np.hstack([W, -np.ones((n, 1))]), b_ub=-np.asarray(b, dtype=np.float64),
                      bounds=[(float(lo), float(hi)) for lo, hi in zip(box.lo, box.hi)] + [(None, None)],
                      method="highs")
        return float(res.fun) - 1e-9 * (1.0 + abs(float(res.fun))) if res.success else None
    except Exception:  # pragma: no cover
        return None


def _softmax_approx(scores: np.ndarray, ranges, tol: float, degree=None, guaranteed=None):
    """Approximations for softmax(s) = exp(s_c - shift) / sum_k exp(s_k - shift).

    Softmax is invariant to the shift; it is chosen in the middle of the per-sample maxima observed on
    the calibration data, so that both the exponentials and the inverse of their sum stay of moderate
    magnitude (values must fit below 2^(first_mod - scale) to decrypt).

    ``guaranteed`` = (exact ranges of the scores over the input box, lower bound of their maximum or None).
    The sum of exponentials then lies in [exp(max_lo - shift), sum_k exp(hi_k - shift)] for every input of
    the box; these intervals are used when 1/x can be approximated on them (ratio <= MAX_INVERSE_RATIO).
    Otherwise the ranges observed on the data are used (``ranges``; inverse on [min/2, 2 max] of the
    calibration sums) and a CKKSApproximationWarning says that they are not guaranteed.
    """
    import warnings

    from ..ckks.approx import CKKSApproximationWarning

    m = scores.max(axis=1)
    shift = 0.5 * float(m.min() + m.max())
    used, s_lo, s_hi = ranges, None, None
    if guaranteed is not None:
        g_ranges, max_lo = guaranteed
        if max_lo is None:
            max_lo = max(lo for lo, _ in g_ranges)
        g_lo = float(np.exp(max_lo - shift)) * 0.99
        g_hi = float(sum(np.exp(hi - shift) for _, hi in g_ranges)) * 1.01
        if g_hi / g_lo <= MAX_INVERSE_RATIO:
            used, s_lo, s_hi = [(float(lo), float(hi)) for lo, hi in g_ranges], g_lo, g_hi
    f = lambda x, s=shift: np.exp(x - s)  # noqa: E731
    exps = [ChebyshevApprox.fit("exp", lo, hi, degree=degree, tol=tol * np.exp(lo - shift), func=f)
            for lo, hi in used]
    if s_lo is None:
        s_data = np.exp(scores - shift).sum(axis=1)
        s_lo, s_hi = float(s_data.min()) * 0.5, float(s_data.max()) * 2.0
        if guaranteed is not None:
            warnings.warn("softmax: the guaranteed interval of the sum of exponentials over the input box is too "
                          f"wide to invert (ratio above {MAX_INVERSE_RATIO:.0e}); the exponentials and 1/x are "
                          "approximated on ranges calibrated on the data (+25%), which inputs inside the box can "
                          "leave. fhe_output='score' (softmax on the client) is exact.",
                          CKKSApproximationWarning, stacklevel=3)
    if s_hi / s_lo > MAX_INVERSE_RATIO:
        raise ValueError(
            f"fhe_output='proba': the sum of exponentials spans a ratio of {s_hi / s_lo:.3g} on the calibration "
            f"data (limit {MAX_INVERSE_RATIO:.0e}); 1/x cannot be approximated accurately in CKKS over such an "
            "interval. Use fhe_output='score' (softmax on the client) or 'label', or a model "
            "with smaller logits (e.g. stronger regularization).")
    e_max = float(np.exp(max(hi for _, hi in used) - shift))
    inverse = ChebyshevApprox.fit("inverse", s_lo, s_hi, degree=degree, tol=tol / max(e_max, 1e-12))
    return exps, inverse, shift


def _design_sign(est, normalized_margins: np.ndarray) -> SignApprox:
    """Choose eps so that (1 - sign_quantile) of calibration points are decided exactly."""
    q = getattr(est, "sign_quantile", 0.001)
    eps = getattr(est, "sign_eps", None)
    if eps is None:
        m = normalized_margins[normalized_margins > 0]
        eps = float(np.quantile(m, q)) if m.size else 1e-3
    eps = float(np.clip(eps, 2.0 ** -14, 0.25))
    return SignApprox.design(eps=eps, tol=getattr(est, "sign_tol", 1e-2))
