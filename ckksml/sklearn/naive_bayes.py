"""Naive Bayes classifiers (``sklearn.naive_bayes``) with encrypted inference.

The joint log-likelihood jll_k(x) = log P(y = k) + log P(x | y = k) is a polynomial of x:

* MultinomialNB, ComplementNB: linear in x (counts weighted by log feature probabilities);
* BernoulliNB: linear in the binarized x; the client binarizes with the public ``binarize``
  threshold before encryption;
* CategoricalNB: linear in the one-hot encoding of the categories; the client one-hot encodes with
  the public number of categories of each feature;
* GaussianNB: quadratic in x (sum of squared standardized deviations).

The encrypted program computes the joint log-likelihoods exactly; ``predict_proba`` applies the
softmax on the client, exactly as scikit-learn normalizes them.
"""

import numpy as np
from sklearn import naive_bayes as sk_nb

from ..base import BaseCKKSEstimator, CKKSClassifierMixin
from ..programs.core import Binarizer, OneHot
from ..programs.quadratic import build_quadratic_program
from .linear_model import CLASSIFIER_EXTRA, _LinearClassifierBase


class _LinearNBBase(_LinearClassifierBase):
    """Joint log-likelihood X.W^T + b; the softmax of it is scikit-learn's predict_proba."""

    def _is_multinomial(self) -> bool:
        return True

    def _make_program(self, X):
        if self.fhe_output == "proba" and len(self.sklearn_model_.classes_) < 2:
            raise ValueError("fhe_output='proba' needs at least two classes")
        return super()._make_program(X)


class MultinomialNB(_LinearNBBase):
    """Multinomial naive Bayes (count features). FHE: joint log-likelihood (score), softmax (proba) or label."""

    sklearn_model_class = sk_nb.MultinomialNB

    def _linear_params(self):
        sk = self.sklearn_model_
        return sk.feature_log_prob_, sk.class_log_prior_


class ComplementNB(_LinearNBBase):
    """Complement naive Bayes. scikit-learn adds the class prior only when there is a single class."""

    sklearn_model_class = sk_nb.ComplementNB

    def _linear_params(self):
        sk = self.sklearn_model_
        b = sk.class_log_prior_ if len(sk.classes_) == 1 else np.zeros(len(sk.classes_))
        return sk.feature_log_prob_, b


class BernoulliNB(_LinearNBBase):
    """Bernoulli naive Bayes. The client binarizes its inputs (public ``binarize`` threshold) before
    encryption; the server computes log P(y) + sum_f [x_f log p_f + (1 - x_f) log(1 - p_f)]."""

    sklearn_model_class = sk_nb.BernoulliNB

    def _linear_params(self):
        sk = self.sklearn_model_
        neg = np.log(1.0 - np.exp(sk.feature_log_prob_))
        return sk.feature_log_prob_ - neg, sk.class_log_prior_ + neg.sum(axis=1)

    def _transform(self):
        return Binarizer(self.binarize) if self.binarize is not None else None

    def _make_program(self, X):
        tr = self._transform()
        Z = tr(X) if tr is not None else X
        if tr is not None:     # binarized inputs: the box is [0, 1] for every feature, whatever was observed
            Z = np.vstack([Z, np.zeros((1, Z.shape[1])), np.ones((1, Z.shape[1]))])
        prog = super()._make_program(Z)
        prog.input_transform = tr
        return prog


class CategoricalNB(_LinearNBBase):
    """Categorical naive Bayes. jll_k = log P(y = k) + sum_f log P(x_f | y = k) is linear in the one-hot
    encoding of x, which the client computes before encryption."""

    sklearn_model_class = sk_nb.CategoricalNB

    def _linear_params(self):
        sk = self.sklearn_model_
        return np.hstack(sk.feature_log_prob_), sk.class_log_prior_

    def _make_program(self, X):
        tr = OneHot(self.sklearn_model_.n_categories_)
        Z = tr(X)
        # one-hot inputs: the box is [0, 1] for every column (categories absent from X must not be clipped to 0)
        Z = np.vstack([Z, np.zeros((1, Z.shape[1])), np.ones((1, Z.shape[1]))])
        prog = super()._make_program(Z)
        prog.input_transform = tr
        return prog


class GaussianNB(CKKSClassifierMixin, BaseCKKSEstimator):
    """Gaussian naive Bayes. FHE: the joint log-likelihood, a quadratic polynomial of x, computed exactly
    with one squaring per feature (shared by all classes); or the label (``fhe_output='label'``)."""

    sklearn_model_class = sk_nb.GaussianNB
    _extra_params = {"fhe_output": "score", "sign_quantile": CLASSIFIER_EXTRA["sign_quantile"],
                     "sign_eps": None, "sign_tol": CLASSIFIER_EXTRA["sign_tol"]}

    def _make_program(self, X):
        sk = self.sklearn_model_
        theta, var = sk.theta_, sk.var_
        d = theta.shape[1]
        A = -0.5 / var                                            # coefficients of x_f^2
        W = theta / var                                           # coefficients of x_f
        c = (np.log(sk.class_prior_) - 0.5 * np.log(2.0 * np.pi * var).sum(axis=1)
             - 0.5 * (theta ** 2 / var).sum(axis=1))
        return build_quadratic_program(self, X, np.eye(d), np.zeros(d), A, W, c)
