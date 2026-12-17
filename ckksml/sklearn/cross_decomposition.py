"""Partial least squares and CCA (``sklearn.cross_decomposition``) with encrypted inference.

``predict`` centres X with the training mean and applies coef_ (already expressed on the unscaled
inputs) and intercept_. The centring is folded into the bias, so the encrypted program is one linear
form per target (exact). ``transform`` (projection on the latent components) runs in the clear.
"""

import numpy as np
from sklearn import cross_decomposition as sk_cd

from .linear_model import _LinearRegressorBase


class _PLSBase(_LinearRegressorBase):
    def _linear_params(self):
        sk = self.sklearn_model_
        coef = np.atleast_2d(np.asarray(sk.coef_, dtype=np.float64))     # (n_targets, n_features)
        b = np.asarray(sk.intercept_, dtype=np.float64).reshape(-1) - coef @ sk._x_mean
        return coef, b

    def transform(self, X, Y=None):
        return self.sklearn_model_.transform(X, Y) if Y is not None else self.sklearn_model_.transform(X)


class PLSRegression(_PLSBase):
    sklearn_model_class = sk_cd.PLSRegression


class PLSCanonical(_PLSBase):
    sklearn_model_class = sk_cd.PLSCanonical


class CCA(_PLSBase):
    sklearn_model_class = sk_cd.CCA
