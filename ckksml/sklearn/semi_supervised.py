"""Label propagation and label spreading (``sklearn.semi_supervised``) with encrypted inference.

With the RBF kernel, the class scores of a new sample are sum_i exp(-gamma ||x - x_i||^2) D_ik over
the training points (D: fitted label distributions): a kernel expansion, evaluated by the kernel
program. The client normalizes the scores into probabilities and takes the argmax, as scikit-learn.
The kernel values are approximated to an absolute error ``approx_tol`` per score; with a large gamma
the scores themselves become small, so ``approx_tol`` must be lowered accordingly (``describe()``
reports the error of the interpolant). The "knn" kernel is not supported.
"""

import numpy as np
from sklearn import semi_supervised as sk_ss

from ..base import BaseCKKSEstimator, CKKSClassifierMixin
from ..programs.kernel import build_kernel_program
from .meta import PostProgram, _Post
from .svm import KERNEL_EXTRA


class _ScorePost(_Post):
    def proba(self, inner, raw):
        p = np.clip(raw, 0, None)
        s = p.sum(axis=1, keepdims=True)
        return np.divide(p, s, out=np.full_like(p, 1.0 / p.shape[1]), where=s > 0)

    def predict(self, inner, raw):
        return np.argmax(raw, axis=1)


class _LabelBase(CKKSClassifierMixin, BaseCKKSEstimator):
    _extra_params = {k: v for k, v in KERNEL_EXTRA.items() if not k.startswith("sign")}

    def _make_program(self, X):
        sk = self.sklearn_model_
        if sk.kernel != "rbf":
            raise ValueError("only kernel='rbf' is supported in FHE")
        Xtr = np.asarray(sk.X_, dtype=np.float64)
        D = np.asarray(sk.label_distributions_, dtype=np.float64)
        prog = build_kernel_program(self, X, Xtr, D.T, np.zeros(D.shape[1]), kernel="rbf", gamma=float(sk.gamma),
                                    degree=1, coef0=0.0, task="regression")
        return PostProgram(prog, _ScorePost())


class LabelPropagation(_LabelBase):
    sklearn_model_class = sk_ss.LabelPropagation


class LabelSpreading(_LabelBase):
    sklearn_model_class = sk_ss.LabelSpreading
