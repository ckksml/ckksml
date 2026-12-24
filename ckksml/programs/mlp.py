"""CKKS program of a fully-connected network (multilayer perceptron), independent of the framework.

The model is given as a list of layers ``[(W, b, activation)]`` (``model.layers()``), so the same
program serves scikit-learn's MLPClassifier / MLPRegressor and the PyTorch networks of ``ckksml.torch``:

* hidden layer:   z = W h + b               one ``EvalLinearWSum`` per neuron (1 level)
                  h = act(z)                Chebyshev interpolant fitted *per neuron* on its calibrated
                                            pre-activation range (or exact for Square / Poly2)
* output layer:   logits (default), or softmax / sigmoid ("proba") or argmax ("label") in FHE.

Feature-major packing: one ciphertext per neuron, all samples of the batch in the slots, so a
batch of N/2 samples costs the same as one sample (no rotations, only a relinearization key).
"""

from types import SimpleNamespace
from typing import Any

import numpy as np

from ..ckks.approx import ChebyshevApprox, get_function
from .core import CKKSProgram, FeatureMajorLayout, InputBox
from .linear import LinearProgram, build_linear_program


# ==============================================================================================
# CKKS program
# ==============================================================================================
def _act_function(name: str):
    return get_function(name)


class NNProgram(CKKSProgram):
    def __init__(self, box: InputBox, clip: bool, hidden: list[dict], head: LinearProgram, task: str):
        super().__init__(box, clip, packing="feature")
        self.hidden, self.head, self.task = hidden, head, task

    def layout(self, slots, n_samples):
        return FeatureMajorLayout(len(self.box.lo), slots, n_samples, fill=self.box.center)

    def forward(self, B, inputs, layout, group):
        h = list(inputs)
        for layer in self.hidden:
            W, b = layer["W"], layer["b"]
            z = [B.wsum(h, W[j], b[j]) for j in range(W.shape[0])]
            kind = layer["kind"]
            if kind == "cheb":
                h = [B.cheb(zj, a) for zj, a in zip(z, layer["approx"])]
            elif kind == "square":
                h = [B.square(zj) for zj in z]
            elif kind == "poly2":
                h = [B.square(zj) for zj in z] + z     # [z^2, z]: coefficients folded into the next layer
            else:
                h = z
        head_layout = FeatureMajorLayout(len(h), layout.slots, 1)
        return self.head.forward(B, h, head_layout, group)

    def value_bound(self) -> float:
        bound = max(super().value_bound(), self.head.value_bound())
        for layer in self.hidden:
            bound = max(bound, layer.get("bound", 1.0))
            for a in layer.get("approx", []):
                bound = max(bound, abs(a.lo), abs(a.hi))
        return bound

    def client_view(self) -> "NNProgram":
        """Copy without any layer weight or activation range."""
        import copy

        view = copy.copy(self)
        view.hidden = []
        view.head = self.head.client_view()
        view.head.box = None   # the interval of the last hidden layer, observed on data; post-processing needs none
        return view

    def postprocess_predict(self, raw):
        return self.head.postprocess_predict(raw)

    def postprocess_proba(self, raw):
        return self.head.postprocess_proba(raw)

    def postprocess_decision(self, raw):
        return self.head.postprocess_decision(raw)

    def describe(self):
        d = {"model": "mlp", "hidden_layers": len(self.hidden),
             "hidden_neurons": [layer["W"].shape[0] for layer in self.hidden],
             "activation": [layer["kind"] if layer["kind"] != "cheb" else f"cheb:{layer['fname']}"
                            for layer in self.hidden]}
        degs = [sorted({a.degree for a in layer["approx"]}) for layer in self.hidden if layer["kind"] == "cheb"]
        if degs:
            d["activation_degrees"] = degs
            d["activation_max_error"] = max(a.max_error for layer in self.hidden if layer["kind"] == "cheb"
                                            for a in layer["approx"])
        d.update({f"head_{k}": v for k, v in self.head.describe().items()})
        return d


def _interval_linear(W, b, lo, hi):
    """Exact range of W h + b for h in the box [lo, hi] (per output)."""
    Wp, Wn = np.maximum(W, 0.0), np.minimum(W, 0.0)
    return Wp @ lo + Wn @ hi + b, Wp @ hi + Wn @ lo + b


def _interval_square(lo, hi):
    a, c = lo * lo, hi * hi
    return np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(a, c)), np.maximum(a, c)


def _check_fidelity(approx_out: np.ndarray, exact_out: np.ndarray, task: str, range_mode: str):
    """Warn when the polynomial activations change the network's outputs on the calibration data: with
    range_mode="box" the guaranteed intervals of a deep network grow layer after layer, the data use a small part
    of them, and the error of a ReLU interpolant, fixed relative to its interval, outweighs the values."""
    import warnings

    from ..ckks.approx import CKKSApproximationWarning

    if task == "classification":
        def labels(o):
            return (o[:, 0] > 0) if o.shape[1] == 1 else o.argmax(axis=1)
        changed = float(np.mean(labels(approx_out) != labels(exact_out)))
        if changed <= 0.01:
            return
        what = f"change {changed:.0%} of the predicted classes"
    else:
        spread = float(np.ptp(exact_out)) or 1.0
        err = float(np.abs(approx_out - exact_out).max()) / spread
        if err <= 0.05:
            return
        what = f"move the outputs by up to {err:.0%} of their range"
    hint = (" With range_mode='box' the intervals the activations are fitted on grow with each layer; "
            "range_mode='data' fits them on the calibration data, or a smooth activation such as tanh needs a "
            "lower degree." if range_mode == "box" else " A smooth activation such as tanh, or fewer layers, helps.")
    warnings.warn(f"The polynomial activations {what} on the calibration data.{hint}",
                  CKKSApproximationWarning, stacklevel=4)


def build_nn_program(est, X: np.ndarray, model, task: str) -> NNProgram:
    """Fold polynomial activations, fit the per-neuron activation approximations and build the head.

    ``model.layers()`` returns ``[(W, b, activation)]`` in float64; ``activation`` is the descriptor of
    ``ckksml.nn.describe_activation`` (None after the last layer).

    Ranges (``range_mode``):
    * "box" (default): interval bound propagation from the clipped input box. Every pre-activation of
      every input inside the box lies inside the interval its polynomial was fitted on, so the
      encrypted evaluation never leaves an approximation interval (outside it a Chebyshev series
      diverges and decryption fails). Intervals are wider than the data, so degrees may be higher.
    * "data": ranges observed on the calibration data (+ range_margin); tighter, but an input whose
      pre-activation falls outside them gives a wrong result.
    Activations are fitted on the *approximated* forward pass, so later layers see what FHE computes.
    """
    box = InputBox(X, est.input_margin, getattr(est, "input_bounds", None))
    H = box.with_center(box.clip(X) if est.clip_inputs else X)
    lo_in, hi_in = np.asarray(box.lo, dtype=np.float64), np.asarray(box.hi, dtype=np.float64)
    use_box = est.range_mode == "box"
    layers = model.layers()
    hidden: list[dict] = []
    fold = None  # coefficients (c0, c1, c2) of the previous polynomial activation to fold
    Hc = H       # the same layers with exact activations
    for li, (W, b, act) in enumerate(layers):
        if fold is not None:
            fname, (c0, c1, c2) = fold
            # Poly2 sends [z^2, z] to the next layer (even when c1 = 0); Square sends z^2
            W_eff = np.concatenate([W * c2, W * c1], axis=1) if fname == "poly2" else W * c2
            b_eff = b + c0 * W.sum(axis=1)
        else:
            W_eff, b_eff = W, b
        if li == len(layers) - 1:
            break
        Z = H @ W_eff.T + b_eff
        Zc = Hc @ W_eff.T + b_eff
        if act[0] == "exact":
            Hc = np.concatenate([Zc * Zc, Zc], axis=1) if act[1] == "poly2" else Zc * Zc
        else:
            Hc = _act_function(act[1])(Zc)
        zlo_box, zhi_box = _interval_linear(W_eff, b_eff, lo_in, hi_in)
        kind, name, coeffs = act
        layer = {"W": W_eff, "b": b_eff}
        if kind == "exact":
            layer["kind"] = name
            fold = (name, tuple(coeffs))
            H = np.concatenate([Z * Z, Z], axis=1) if name == "poly2" else Z * Z
            slo, shi = _interval_square(zlo_box, zhi_box)
            lo_in, hi_in = ((np.concatenate([slo, zlo_box]), np.concatenate([shi, zhi_box])) if name == "poly2"
                            else (slo, shi))
            zlo, zhi = zlo_box, zhi_box
        else:
            layer["kind"], layer["fname"] = "cheb", name
            f = _act_function(name)
            approx, out_lo, out_hi = [], [], []
            for j in range(Z.shape[1]):
                if use_box:
                    lo, hi = float(zlo_box[j]), float(zhi_box[j])
                    pad = 1e-6 * max(hi - lo, 1e-3)
                else:
                    lo, hi = float(Z[:, j].min()), float(Z[:, j].max())
                    pad = est.range_margin * max(hi - lo, 1e-3)
                lo, hi = lo - pad, hi + pad
                scale = max(np.abs(f(np.array([lo, hi]))).max(), 1e-3)
                a = ChebyshevApprox.fit(name, lo, hi, degree=est.activation_degree, tol=est.activation_tol * scale,
                                        max_degree=est.max_activation_degree, func=f)
                approx.append(a)
                grid = a(np.linspace(lo, hi, 2001))  # range of the *approximated* activation on its interval
                out_lo.append(float(grid.min()))
                out_hi.append(float(grid.max()))
            layer["approx"] = approx
            H = np.stack([a(Z[:, j]) for j, a in enumerate(approx)], axis=1)
            zlo, zhi = np.array([a.lo for a in approx]), np.array([a.hi for a in approx])
            lo_in, hi_in = np.array(out_lo), np.array(out_hi)
            fold = None
        # magnitude of this layer's pre-activations and outputs
        layer["bound"] = float(max(np.abs(zlo).max(), np.abs(zhi).max(), np.abs(lo_in).max(), np.abs(hi_in).max(),
                                   np.abs(Z).max(), np.abs(H).max(), 1.0))
        if not use_box:
            layer["bound"] *= 1.0 + 2.0 * est.range_margin
        hidden.append(layer)

    _check_fidelity(H @ W_eff.T + b_eff, Hc @ W_eff.T + b_eff, task, est.range_mode)
    # output head: logits (score) / sigmoid-softmax (proba) / argmax (label), via the linear program
    n_out = W_eff.shape[0]
    output = est.fhe_output
    if task == "classification" and n_out == 2 and output in ("proba", "label"):
        W_head, b_head = (W_eff[1] - W_eff[0])[None, :], np.array([b_eff[1] - b_eff[0]])
    else:
        W_head, b_head = W_eff, b_eff
    head_est = SimpleNamespace(input_margin=0.0, clip_inputs=False, packing="feature", fhe_output=output,
                               range_mode=est.range_mode, range_margin=est.range_margin, approx_tol=est.approx_tol,
                               approx_degree=est.approx_degree, sign_quantile=est.sign_quantile,
                               sign_eps=est.sign_eps, sign_tol=est.sign_tol)
    head_box = None
    if use_box:  # the head's input box is the propagated interval of the last hidden layer
        head_box = InputBox(H, 0.0)
        head_box.lo, head_box.hi = np.minimum(lo_in, H.min(axis=0)), np.maximum(hi_in, H.max(axis=0))
    head = build_linear_program(head_est, H, W_head, b_head, task=task, multinomial=True, box=head_box)
    return NNProgram(box, est.clip_inputs, hidden, head, task)


# CKKS parameters shared by the PyTorch networks (ckksml.torch) and scikit-learn's MLP
NN_CKKS_PARAMS: dict[str, Any] = {
    "ckks_params": None,
    "clip_inputs": True,
    "input_margin": 0.0,
    "input_bounds": None,
    "packing": "feature",         # "feature": one ciphertext per neuron | "neuron": neuron-packed (logits)
    "fhe_output": "score",
    "activation_tol": 3e-3,       # per-neuron activation error, relative to max|act| on its range
    "activation_degree": None,    # force a Chebyshev degree
    "max_activation_degree": 247,
    "range_mode": "box",       # "box": interval propagation (guaranteed) | "data": observed ranges
    "range_margin": 0.2,       # widening of data ranges (range_mode="data")
    "approx_tol": 1e-3,
    "approx_degree": None,
    "sign_quantile": 1e-3,
    "sign_eps": None,
    "sign_tol": 1e-2,
}
