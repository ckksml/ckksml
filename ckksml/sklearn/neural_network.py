"""scikit-learn's own multilayer perceptrons (``sklearn.neural_network``) with encrypted inference.

The fitted ``coefs_`` / ``intercepts_`` are evaluated by the same program as NeuralNetClassifier:
each hidden activation (relu, tanh, logistic) is a Chebyshev interpolant per neuron, fitted on the
interval of its pre-activation propagated from the clipping box, so no input can leave it. With
``activation="identity"`` the network is linear and its layers are multiplied into a single linear
form before compilation (exact, depth 1).

``packing``: "auto" (default) uses the neuron-packed program (``_mlp_packed``) for
``fhe_output="score"``: one polynomial evaluation per ciphertext of neurons instead of one per
neuron. "feature" forces one ciphertext per neuron (the program of NeuralNetClassifier).
"""


import numpy as np
from sklearn import neural_network as sk_nn

from ..base import BaseCKKSEstimator, CKKSClassifierMixin, CKKSRegressorMixin
from ..programs.mlp import NN_CKKS_PARAMS, build_nn_program
from ..programs.mlp_packed import build_packed_mlp_program

_ACT = {"relu": "relu", "tanh": "tanh", "logistic": "sigmoid"}

MLP_EXTRA = {k: NN_CKKS_PARAMS[k] for k in ("fhe_output", "activation_tol", "activation_degree",
                                            "max_activation_degree", "range_mode", "range_margin", "approx_tol",
                                            "approx_degree", "sign_quantile", "sign_eps", "sign_tol")}


class SklearnMLPView:
    """Layer view of a fitted MLPClassifier / MLPRegressor in the format of ``ckksml.programs.mlp.build_nn_program``:
    [(W (n_out, n_in), b, activation descriptor or None)], with identity layers multiplied out."""

    def __init__(self, model):
        self.model = model

    def layers(self) -> list:
        m = self.model
        if getattr(m, "out_activation_", "identity") not in ("identity", "logistic", "softmax"):
            raise ValueError(f"unsupported output activation {m.out_activation_!r}")
        if m.out_activation_ == "logistic" and m.n_outputs_ > 1:
            raise ValueError("multilabel MLPClassifier is not supported in FHE")
        act = m.activation
        if act != "identity" and act not in _ACT:
            raise ValueError(f"unsupported activation {act!r}")
        mats = [(np.asarray(W, dtype=np.float64).T, np.asarray(b, dtype=np.float64))
                for W, b in zip(m.coefs_, m.intercepts_)]
        if act == "identity":  # the whole network is affine: compose it
            W, b = mats[0]
            for W2, b2 in mats[1:]:
                W, b = W2 @ W, W2 @ b + b2
            return [(W, b, None)]
        out = []
        for i, (W, b) in enumerate(mats):
            desc: tuple | None = ("cheb", _ACT[act], None) if i < len(mats) - 1 else None
            out.append((W, b, desc))
        return out


class _SkMLPBase(BaseCKKSEstimator):
    _extra_params = MLP_EXTRA
    _task = "classification"

    def _make_program(self, X):
        view = SklearnMLPView(self.sklearn_model_)
        hidden = len(view.layers()) > 1
        if self.packing in ("auto", "neuron") and self.fhe_output == "score" and hidden:
            return build_packed_mlp_program(self, X, view, self._task)
        if self.packing == "neuron":
            raise ValueError("packing='neuron' needs fhe_output='score' and at least one non-identity hidden layer")
        return build_nn_program(self, X, view, self._task)


class MLPClassifier(CKKSClassifierMixin, _SkMLPBase):
    """scikit-learn MLP classifier. FHE: the whole network (logits), plus sigmoid/softmax (proba) or
    argmax (label) with ``fhe_output``."""

    sklearn_model_class = sk_nn.MLPClassifier


class MLPRegressor(CKKSRegressorMixin, _SkMLPBase):
    """scikit-learn MLP regressor. FHE: the whole network."""

    sklearn_model_class = sk_nn.MLPRegressor
    _task = "regression"
