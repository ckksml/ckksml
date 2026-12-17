"""Decision trees (``sklearn.tree``) with encrypted inference.

``n_bits`` (default 6) quantizes the inputs on the calibration box; ``fit`` trains the scikit-learn
tree on the quantized grid, and the encrypted bit-wise comparisons are *exact* on that grid: they equal
the model's own comparison on every quantized input (thresholds are read from the model's comparison).
``n_bits=None`` keeps float inputs and uses the composite polynomial sign for comparisons instead.
"""

from sklearn import tree as sk_tree

from ..base import BaseCKKSEstimator, CKKSClassifierMixin, CKKSRegressorMixin
from ..common.utils import to_numpy_2d
from ..programs.core import InputBox
from ..programs.trees import FeatureQuantizer, build_tree_program, extract_sklearn

TREE_EXTRA = {
    "n_bits": 6,                # input quantization bits (None = float inputs + composite sign)
    "fhe_output": "per_tree",   # "per_tree" | "score" | "proba" | "label"
    "approx_tol": 1e-3,         # sigmoid/softmax approximation tolerance (fhe_output='proba')
    "approx_degree": None,
    "sign_quantile": 1e-3,      # float mode / label mode: calibration quantile defining eps
    "sign_eps": None,
    "sign_tol": 1e-4,           # float mode: max |step - {0,1}| (errors add up over leaves)
}


class _TreeBase(BaseCKKSEstimator):
    _extra_params = TREE_EXTRA
    _kind = "dt"
    _task = "classification"

    def fit(self, X, y, **fit_params):
        X = to_numpy_2d(X)
        if self.n_bits is not None:
            q = FeatureQuantizer(InputBox(X, self.input_margin, getattr(self, "input_bounds", None)), self.n_bits)
            X_train = q.dequant(q.quant(X))
            self.quantizer_ = q
        else:
            X_train = X
            self.quantizer_ = None
        self.sklearn_model_ = self.sklearn_model_class(**self.get_sklearn_params())
        self.sklearn_model_.fit(X_train, y, **fit_params)
        self._on_fitted(X)
        return self

    def _extract(self, X):
        return extract_sklearn(self.sklearn_model_, self._kind, self._task)

    def _make_program(self, X):
        quantizer = None
        if self.n_bits is not None:
            quantizer = self.__dict__.get("quantizer_")
            if quantizer is None or quantizer.n_bits != self.n_bits:  # from_sklearn_model: grid from X
                quantizer = FeatureQuantizer(InputBox(X, self.input_margin, getattr(self, "input_bounds", None)),
                                             self.n_bits)
                self.quantizer_ = quantizer
        X_eval = quantizer.dequant(quantizer.quant(X)) if quantizer is not None else X
        return build_tree_program(self, X, self._extract(X_eval), quantizer)


class DecisionTreeClassifier(CKKSClassifierMixin, _TreeBase):
    sklearn_model_class = sk_tree.DecisionTreeClassifier


class DecisionTreeRegressor(CKKSRegressorMixin, _TreeBase):
    sklearn_model_class = sk_tree.DecisionTreeRegressor
    _task = "regression"


class ExtraTreeClassifier(CKKSClassifierMixin, _TreeBase):
    """A single extremely randomized tree (same encrypted program as DecisionTreeClassifier)."""

    sklearn_model_class = sk_tree.ExtraTreeClassifier


class ExtraTreeRegressor(CKKSRegressorMixin, _TreeBase):
    sklearn_model_class = sk_tree.ExtraTreeRegressor
    _task = "regression"
