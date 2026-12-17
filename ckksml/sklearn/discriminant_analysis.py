"""Discriminant analysis (``sklearn.discriminant_analysis``) with encrypted inference.

* LinearDiscriminantAnalysis: linear decision function, same program as the linear classifiers
  (score, softmax/sigmoid probabilities or label).
* QuadraticDiscriminantAnalysis: per-class quadratic decision function
      d_k(x) = -1/2 ||(x - mu_k) R_k S_k^(-1/2)||^2 - 1/2 sum log S_k + log prior_k
  computed exactly as a sum of squares of linear forms (see ``_quadratic``).
"""

import numpy as np
from sklearn import discriminant_analysis as sk_da

from ..base import BaseCKKSEstimator, CKKSClassifierMixin
from ..programs.quadratic import build_quadratic_program
from .linear_model import CLASSIFIER_EXTRA, _LinearClassifierBase


class LinearDiscriminantAnalysis(_LinearClassifierBase):
    """LDA classifier. FHE: decision function (score), probabilities (proba) or label.
    ``transform`` (dimensionality reduction) runs in the clear."""

    sklearn_model_class = sk_da.LinearDiscriminantAnalysis

    def _is_multinomial(self) -> bool:
        return True  # predict_proba is the softmax of the decision function (sigmoid when binary)

    def transform(self, X):
        return self.sklearn_model_.transform(X)


class QuadraticDiscriminantAnalysis(CKKSClassifierMixin, BaseCKKSEstimator):
    """QDA classifier. FHE: the per-class quadratic scores (score) or the label."""

    sklearn_model_class = sk_da.QuadraticDiscriminantAnalysis
    _extra_params = {"fhe_output": "score", "sign_quantile": CLASSIFIER_EXTRA["sign_quantile"],
                     "sign_eps": None, "sign_tol": CLASSIFIER_EXTRA["sign_tol"]}

    def _make_program(self, X):
        sk = self.sklearn_model_
        K = len(sk.classes_)
        U, V, owner = [], [], []
        c = np.empty(K)
        for k in range(K):
            M = sk.rotations_[k] * (sk.scalings_[k] ** -0.5)      # (d, rank): columns are basis directions
            for j in range(M.shape[1]):
                U.append(M[:, j])
                V.append(-float(sk.means_[k] @ M[:, j]))
                owner.append(k)
            c[k] = -0.5 * float(np.sum(np.log(sk.scalings_[k]))) + float(np.log(sk.priors_[k]))
        A = np.zeros((K, len(U)))
        A[owner, np.arange(len(U))] = -0.5
        W = np.zeros((K, X.shape[1]))
        return build_quadratic_program(self, X, np.array(U), np.array(V), A, W, c)
