"""Kernel ridge regression (``sklearn.kernel_ridge``) with encrypted inference.

The prediction sum_i alpha_i K(x_i, x) runs over every training point, so the encrypted cost grows
with the training set: one kernel evaluation per training point for N/2 samples at once. The linear
kernel (scikit-learn's default) collapses to a single linear form.
"""

import numpy as np
from sklearn import kernel_ridge as sk_kr

from ..base import BaseCKKSEstimator, CKKSRegressorMixin
from ..programs.kernel import build_kernel_program
from .svm import KERNEL_EXTRA

_ALIASES = {"linear": "linear", "poly": "poly", "polynomial": "poly", "rbf": "rbf", "sigmoid": "sigmoid"}


class KernelRidge(CKKSRegressorMixin, BaseCKKSEstimator):
    """Kernel ridge regression with a linear, polynomial, RBF or sigmoid kernel."""

    sklearn_model_class = sk_kr.KernelRidge
    _extra_params = {k: v for k, v in KERNEL_EXTRA.items() if not k.startswith("sign")}

    def _make_program(self, X):
        sk = self.sklearn_model_
        if not isinstance(sk.kernel, str) or sk.kernel not in _ALIASES:
            raise ValueError(f"kernel={sk.kernel!r} is not supported in FHE; use one of {sorted(_ALIASES)}")
        if sk.kernel_params:
            raise ValueError("kernel_params is not supported; set gamma, degree and coef0 directly")
        S = np.asarray(sk.X_fit_, dtype=np.float64)
        gamma = sk.gamma if sk.gamma is not None else 1.0 / S.shape[1]   # scikit-learn's pairwise default
        C = np.asarray(sk.dual_coef_, dtype=np.float64).reshape(len(S), -1).T
        return build_kernel_program(self, X, S, C, np.zeros(C.shape[0]), kernel=_ALIASES[sk.kernel],
                                    gamma=float(gamma), degree=int(sk.degree), coef0=float(sk.coef0),
                                    task="regression")
