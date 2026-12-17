"""Support vector machines (``sklearn.svm``) with encrypted inference.

* LinearSVC, LinearSVR: linear models (``_linear``).
* SVC, NuSVC, SVR, NuSVR: kernel models (``_kernel``) with the linear, polynomial, RBF or sigmoid
  kernel. The decision function sum_i alpha_i K(s_i, x) + b is computed on encrypted data; the
  polynomial kernel is exact, RBF and sigmoid use Chebyshev interpolants on intervals computed
  exactly from the clipping box. Multiclass SVC computes the one-vs-one decision values in FHE and
  the client applies libsvm's vote, as scikit-learn does.
"""

import numpy as np
from sklearn import svm as sk_svm
from sklearn.utils.multiclass import _ovr_decision_function

from ..base import BaseCKKSEstimator, CKKSClassifierMixin, CKKSRegressorMixin
from ..common.fhe_mode import FheMode
from ..common.utils import to_numpy_2d
from ..programs.kernel import build_kernel_program
from .linear_model import _LinearClassifierBase, _LinearRegressorBase

KERNEL_EXTRA = {
    "fhe_output": "score",       # "score" (decision function / prediction) | "label" (binary classifiers)
    "approx_tol": 1e-3,          # max abs error of the decision function due to the kernel approximation
    "approx_degree": None,       # force a Chebyshev degree (rbf, sigmoid)
    "max_approx_degree": 247,
    "sign_quantile": 1e-3,
    "sign_eps": None,
    "sign_tol": 1e-2,
}


class LinearSVR(_LinearRegressorBase):
    sklearn_model_class = sk_svm.LinearSVR


class LinearSVC(_LinearClassifierBase):
    """Linear SVM classifier. FHE: decision function (score) or the label."""

    sklearn_model_class = sk_svm.LinearSVC


def _kernel_args(sk):
    return dict(kernel=sk.kernel, gamma=float(sk._gamma), degree=int(sk.degree), coef0=float(sk.coef0))


class _KernelSVCBase(CKKSClassifierMixin, BaseCKKSEstimator):
    _extra_params = KERNEL_EXTRA

    def _make_program(self, X):
        sk = self.sklearn_model_
        K = len(sk.classes_)
        if K == 2:
            return build_kernel_program(self, X, sk.support_vectors_, sk.dual_coef_, sk.intercept_,
                                        task="classification", **_kernel_args(sk))
        # one-vs-one: pair (i, j) uses the support vectors of classes i and j (libsvm layout)
        starts = np.concatenate([[0], np.cumsum(sk.n_support_)])
        pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
        C = np.zeros((len(pairs), len(sk.support_vectors_)))
        for p, (i, j) in enumerate(pairs):
            C[p, starts[i]:starts[i + 1]] = sk.dual_coef_[j - 1, starts[i]:starts[i + 1]]
            C[p, starts[j]:starts[j + 1]] = sk.dual_coef_[i, starts[j]:starts[j + 1]]
        return build_kernel_program(self, X, sk.support_vectors_, C, sk.intercept_, task="classification",
                                    ovo_classes=K, **_kernel_args(sk))

    def _multiclass(self):
        return len(self.sklearn_model_.classes_) > 2

    def decision_function(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return self.sklearn_model_.decision_function(to_numpy_2d(X))
        dec = self.program_.postprocess_decision(self._raw_predict(X, fhe))
        if self._multiclass() and self.decision_function_shape == "ovr":
            return _ovr_decision_function(dec < 0, -dec, len(self.classes_))
        return dec

    def predict(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        if fhe != FheMode.DISABLE and self._multiclass() and self.break_ties and self.decision_function_shape == "ovr":
            return self.classes_[np.argmax(self.decision_function(X, fhe=fhe), axis=1)]
        return super().predict(X, fhe=fhe)


class SVC(_KernelSVCBase):
    """C-support vector classifier with a linear, polynomial, RBF or sigmoid kernel."""

    sklearn_model_class = sk_svm.SVC


class NuSVC(_KernelSVCBase):
    """Nu-support vector classifier (same encrypted program as SVC)."""

    sklearn_model_class = sk_svm.NuSVC


class _KernelSVRBase(CKKSRegressorMixin, BaseCKKSEstimator):
    _extra_params = KERNEL_EXTRA

    def _make_program(self, X):
        sk = self.sklearn_model_
        return build_kernel_program(self, X, sk.support_vectors_, sk.dual_coef_, sk.intercept_, task="regression",
                                    **_kernel_args(sk))


class SVR(_KernelSVRBase):
    """Epsilon-support vector regression with a linear, polynomial, RBF or sigmoid kernel."""

    sklearn_model_class = sk_svm.SVR


class NuSVR(_KernelSVRBase):
    sklearn_model_class = sk_svm.NuSVR
