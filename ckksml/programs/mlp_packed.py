"""Neuron-packed CKKS program for multilayer perceptrons.

Layout: slot = block * S + sample, one block per neuron, S = next_pow2(batch size) samples per
block. The client sends each input feature tiled over every block (as for kernel models).

* First layer: z = sum_f x_f * Wvec_f + bvec, where Wvec_f holds the weight of each neuron in its
  block (plaintext), so one ciphertext holds the pre-activations of up to N/(2S) neurons (depth 1).
* Activation: one polynomial evaluation per ciphertext instead of one per neuron.
  - ReLU and leaky ReLU are positively homogeneous: f(z) = M f(z / M) for M > 0. Each neuron is
    divided by M_j = max |z_j| over its guaranteed interval (folded into its weights), so every
    neuron is evaluated on [-1, 1] by the same interpolant, and M_j is folded into the next layer.
  - Other activations (tanh, logistic, GELU, ...) use one interpolant on the union of the neurons'
    intervals.
  - Square and Poly2 are evaluated exactly.
* Next hidden layer: for each neuron k, r_k = rotation sum over all blocks of h * Wvec_k (the full
  cyclic sum leaves z_k in every block), then z' = sum_k r_k * mask_k + bvec places each neuron in
  its block (2 levels per layer).
* Output layer: logit_k = rotation sum of h * Wvec_k over the used blocks; read in block 0.

Intervals are propagated from the clipping box (interval bound propagation, as in ``ckksml.programs.mlp``), so every
clipped input stays inside every approximation interval; padding blocks have zero weights, so their
pre-activation is 0, which lies inside every interval.

Cost per layer: ceil(H * S / (N/2)) polynomial evaluations instead of H. Batches that fill the slots
(S = N/2) fall back to one ciphertext per neuron, the cost of the feature-major program.
Only ``fhe_output="score"`` (logits) uses this program; probabilities and labels in FHE use ``ckksml.programs.mlp``.
"""


import numpy as np

from ..ckks.approx import ChebyshevApprox
from ..common.utils import next_pow2
from .core import BlockLayout, CKKSProgram, InputBox
from .linear import _sigmoid, _softmax
from .mlp import _act_function, _check_fidelity, _interval_linear, _interval_square

HOMOGENEOUS = ("relu",)


def _is_homogeneous(name: str) -> bool:
    return name in HOMOGENEOUS or name.startswith("leaky_relu:")


class NeuronLayout(BlockLayout):
    """One block per neuron; the client tiles each feature over every block."""

    kind = "neuron"

    def server_constants(self):
        return self.program.constants(self.S, self.blocks_per_ct)


class PackedMLPProgram(CKKSProgram):
    def __init__(self, box: InputBox, clip: bool, layers: list[dict], W_out: np.ndarray, b_out: np.ndarray,
                 task: str, bound: float):
        super().__init__(box, clip, packing="neuron")
        self.layers, self.W_out, self.b_out, self.task = layers, W_out, b_out, task
        self.n_out = W_out.shape[0]
        self._bound = bound
        self._cache = {}

    # ------------------------------------------------------------------ program interface
    def trace_counts(self, slots):
        return [1]

    def extra_rotations(self, slots):
        return {1 << k for k in range(int(np.log2(slots)))}

    def value_bound(self) -> float:
        return max(super().value_bound(), self._bound)

    def layout(self, slots, n_samples):
        return NeuronLayout(self, slots, n_samples)

    def client_view(self) -> "PackedMLPProgram":
        import copy

        view = copy.copy(self)
        view.layers, view.W_out, view.b_out, view._cache = [], None, None, {}
        return view

    # ------------------------------------------------------------------ plaintext constants
    def constants(self, S: int, bpc: int):
        key = (S, bpc)
        if key in self._cache:
            return self._cache[key]
        slots = S * bpc

        def vec(per_block):
            return np.ascontiguousarray(np.repeat(per_block, S)[:slots])

        def chunks_of(n):
            return [np.arange(c * bpc, min(n, (c + 1) * bpc)) for c in range(max(1, -(-n // bpc)))]

        out = []
        prev_post = None                          # per-neuron factor of the previous layer's output
        prev_chunks = None
        for li, L in enumerate(self.layers):
            W, b, pre = L["W"], L["b"], L["pre"]  # pre: per-neuron divisor applied before the activation
            H = W.shape[0]
            chunks = chunks_of(H)
            layer = {"chunks": len(chunks)}
            if li == 0:
                lc = []
                for idx in chunks:
                    Wb = np.zeros((W.shape[1], bpc))
                    bb = np.zeros(bpc)
                    Wb[:, :len(idx)] = (W[idx] / pre[idx, None]).T
                    bb[:len(idx)] = b[idx] / pre[idx]
                    lc.append({"W": [vec(Wb[f]) if np.any(Wb[f]) else None for f in range(W.shape[1])],
                               "b": vec(bb)})
                layer["first"] = lc
            else:
                Wp = W * prev_post[None, :]       # weights on the previous layer's packed outputs
                per_neuron = []
                for k in range(H):
                    per_chunk = []
                    for idx in prev_chunks:
                        wb = np.zeros(bpc)
                        wb[:len(idx)] = Wp[k, idx]
                        per_chunk.append(vec(wb) if np.any(wb) else None)
                    per_neuron.append(per_chunk)
                masks = []
                for idx in chunks:
                    m_k = []
                    for pos, k in enumerate(idx):
                        mb = np.zeros(bpc)
                        mb[pos] = 1.0 / pre[k]
                        m_k.append((k, vec(mb)))
                    bb = np.zeros(bpc)
                    bb[:len(idx)] = b[idx] / pre[idx]
                    masks.append({"masks": m_k, "b": vec(bb)})
                layer["weights"], layer["place"] = per_neuron, masks
            out.append(layer)
            prev_post, prev_chunks = L["post"], chunks
        Wo = self.W_out * prev_post[None, :]
        head = []
        for k in range(self.n_out):
            per_chunk = []
            for idx in prev_chunks:
                wb = np.zeros(bpc)
                wb[:len(idx)] = Wo[k, idx]
                per_chunk.append(vec(wb) if np.any(wb) else None)
            head.append(per_chunk)
        count = min(bpc, next_pow2(max(len(idx) for idx in prev_chunks)))
        res = {"layers": out, "head": head, "head_count": count}
        self._cache[key] = res
        return res

    # ------------------------------------------------------------------ forward
    def _activate(self, B, z, L):
        if L["kind"] == "cheb":
            return B.cheb(z, L["approx"])
        if L["kind"] == "square":
            return B.square(z)
        if L["kind"] == "poly2":
            return B.poly(z, L["coeffs"])
        return z

    @staticmethod
    def _dot(B, cts, vecs):
        parts = [B.mul(c, v) for c, v in zip(cts, vecs) if v is not None]
        return B.sum(parts) if parts else None

    def forward(self, B, inputs, layout, group):
        K = layout.consts
        S, bpc = layout.S, layout.blocks_per_ct
        h = None
        for L, C in zip(self.layers, K["layers"]):
            if "first" in C:
                zs = []
                for ch in C["first"]:
                    z = self._dot(B, inputs, ch["W"])
                    zs.append(B.add(z if z is not None else B.mul(inputs[0], 0.0), ch["b"]))
            else:
                r = {}
                for k, per_chunk in enumerate(C["weights"]):
                    acc = self._dot(B, h, per_chunk)
                    if acc is not None:
                        r[k] = B.rot_sum(acc, S, bpc)            # full cyclic sum: z_k in every block
                zs = []
                for ch in C["place"]:
                    parts = [B.mul(r[k], m) for k, m in ch["masks"] if k in r]
                    z = B.sum(parts) if parts else B.mul(h[0], 0.0)
                    zs.append(B.add(z, ch["b"]))
            h = [self._activate(B, z, L) for z in zs]
        outs = []
        for k, per_chunk in enumerate(K["head"]):
            acc = self._dot(B, h, per_chunk)
            if acc is None:
                acc = B.mul(h[0], 0.0)
            o = B.rot_sum(acc, S, K["head_count"])
            outs.append(B.add(o, float(self.b_out[k])) if self.b_out[k] != 0 else o)
        return outs

    # ------------------------------------------------------------------ clear post-processing
    def postprocess_predict(self, raw):
        if self.task != "classification":
            return raw.ravel() if raw.shape[1] == 1 else raw
        if raw.shape[1] == 1:
            return (raw[:, 0] > 0).astype(int)
        return np.argmax(raw, axis=1)

    def postprocess_proba(self, raw):
        if raw.shape[1] == 1:
            p = _sigmoid(raw[:, 0])
            return np.stack([1 - p, p], axis=1)
        return _softmax(raw)

    def postprocess_decision(self, raw):
        return raw.ravel() if raw.shape[1] == 1 else raw

    def describe(self):
        d = {"model": "mlp:neuron-packed", "hidden_layers": len(self.layers),
             "hidden_neurons": [L["W"].shape[0] for L in self.layers],
             "activation": [L["kind"] if L["kind"] != "cheb" else f"cheb:{L['fname']}" for L in self.layers]}
        degs = [L["approx"].degree for L in self.layers if L["kind"] == "cheb"]
        if degs:
            d["activation_degrees"] = degs
            d["activation_max_error"] = max(L["approx"].max_error for L in self.layers if L["kind"] == "cheb")
        return d


def build_packed_mlp_program(est, X: np.ndarray, model, task: str) -> PackedMLPProgram:
    """``model.layers()``: [(W (out, in), b, activation descriptor or None)], the last one linear.
    Activation descriptors: ('cheb', name, None) | ('exact', 'square' | 'poly2', coeffs)."""
    box = InputBox(X, est.input_margin, getattr(est, "input_bounds", None))
    H = box.with_center(box.clip(X) if est.clip_inputs else X)
    lo_in, hi_in = np.asarray(box.lo, dtype=np.float64), np.asarray(box.hi, dtype=np.float64)
    xmax = np.maximum(np.abs(lo_in), np.abs(hi_in))
    use_box = est.range_mode == "box"
    raw_layers = model.layers()
    layers = []
    bound = float(max(xmax.max(), 1.0))
    hmax = xmax                                                     # bound on |inputs| of the current layer
    Hc = H                                                          # the same layers with exact activations
    for _li, (W, b, act) in enumerate(raw_layers[:-1]):
        W, b = np.asarray(W, dtype=np.float64), np.asarray(b, dtype=np.float64)
        Z = H @ W.T + b
        if act[0] == "cheb":
            Hc = _act_function(act[1])(Hc @ W.T + b)
        elif act[1] == "square":
            Hc = (Hc @ W.T + b) ** 2
        else:
            Zc = Hc @ W.T + b
            Hc = act[2][0] + act[2][1] * Zc + act[2][2] * Zc * Zc
        if use_box:
            zlo, zhi = _interval_linear(W, b, lo_in, hi_in)
        else:
            pad = est.range_margin * np.maximum(Z.max(axis=0) - Z.min(axis=0), 1e-3)
            zlo, zhi = Z.min(axis=0) - pad, Z.max(axis=0) + pad
        zlo, zhi = np.minimum(zlo, Z.min(axis=0)), np.maximum(zhi, Z.max(axis=0))
        kind, name, coeffs = act
        L = {"W": W, "b": b}
        n = W.shape[0]
        if kind == "exact":
            L["kind"], L["pre"], L["post"] = name, np.ones(n), np.ones(n)
            if name == "square":
                Hn = Z * Z
                lo_in, hi_in = _interval_square(zlo, zhi)
            else:
                c0, c1, c2 = (float(c) for c in coeffs)
                L["coeffs"] = [c0, c1, c2]
                Hn = c0 + c1 * Z + c2 * Z * Z
                grid = np.linspace(zlo, zhi, 401)
                vals = c0 + c1 * grid + c2 * grid * grid
                lo_in, hi_in = vals.min(axis=0), vals.max(axis=0)
        else:
            f = _act_function(name)
            L["kind"], L["fname"] = "cheb", name
            if _is_homogeneous(name):
                M = np.maximum(np.maximum(np.abs(zlo), np.abs(zhi)), 1e-9)
                a_lo, a_hi = -1.0 - 1e-6, 1.0 + 1e-6
                scale = 1.0
                L["pre"], L["post"] = M, M
            else:
                a_lo, a_hi = float(min(zlo.min(), 0.0)), float(max(zhi.max(), 0.0))
                pad = 1e-6 * max(a_hi - a_lo, 1e-3)
                a_lo, a_hi = a_lo - pad, a_hi + pad
                scale = max(float(np.abs(f(np.array([a_lo, a_hi]))).max()), 1e-3)
                L["pre"], L["post"] = np.ones(n), np.ones(n)
            approx = ChebyshevApprox.fit(name, a_lo, a_hi, degree=est.activation_degree, tol=est.activation_tol * scale,
                                         max_degree=est.max_activation_degree, func=f)
            L["approx"] = approx
            T = Z / L["pre"]
            Hn = approx(T) * L["post"]
            # guaranteed output interval of each neuron: range of the interpolant on its input interval
            tlo, thi = zlo / L["pre"], zhi / L["pre"]
            grid = np.linspace(tlo, thi, 801)
            vals = approx(grid) * L["post"]
            lo_in, hi_in = vals.min(axis=0), vals.max(axis=0)
            bound = max(bound, float(max(abs(a_lo), abs(a_hi))))
        # magnitudes: partial sums of the pre-activation (first layer: inputs times weights; later layers:
        # rotation sums of weighted outputs), the pre-activation itself and the outputs
        partial = np.maximum(np.abs(W / L["pre"][:, None]) @ hmax + np.abs(b / L["pre"]), np.abs(W) @ hmax + np.abs(b))
        bound = max(bound, float(partial.max()), float(np.abs(zlo).max()), float(np.abs(zhi).max()))
        hmax = np.maximum(np.abs(lo_in), np.abs(hi_in))
        bound = max(bound, float(hmax.max()), float(np.abs(Hn).max()))
        H = Hn
        layers.append(L)
    W_out, b_out, _ = raw_layers[-1]
    W_out, b_out = np.atleast_2d(np.asarray(W_out, dtype=np.float64)), np.asarray(b_out, dtype=np.float64).reshape(-1)
    bound = max(bound, float((np.abs(W_out) @ hmax + np.abs(b_out)).max()))
    if not layers:
        raise ValueError("the neuron-packed program needs at least one hidden layer")
    _check_fidelity(H @ W_out.T + b_out, Hc @ W_out.T + b_out, task, est.range_mode)
    return PackedMLPProgram(box, est.clip_inputs, layers, W_out, b_out, task, bound * 1.05)
