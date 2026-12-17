"""Linear models of ``sklearn.linear_model`` with encrypted inference.

Every constructor accepts *all* parameters of the corresponding scikit-learn class plus the CKKS
parameters listed in ``_extra_params`` (see ``base.COMMON_EXTRA_PARAMS``).

Every estimator here predicts through a linear form X.W + b, so the encrypted program is the same
for all of them (``_linear.LinearProgram``) and is exact: no quantization, no approximation in the
default ``fhe_output="score"``. Only the training procedure differs, and training runs in the clear.
"""

import numpy as np
from sklearn import linear_model as sk_lm

from ..base import BaseCKKSEstimator, CKKSClassifierMixin, CKKSRegressorMixin
from ..common.fhe_mode import FheMode
from ..programs.linear import build_linear_program, proba_rule

CLASSIFIER_EXTRA = {
    "fhe_output": "score",      # "score" (linear part) | "proba" | "label"
    "approx_tol": 1e-3,         # max abs error of the sigmoid / softmax approximations
    "approx_degree": None,      # force a Chebyshev degree instead of the tolerance-driven choice
    "range_mode": "box",        # "box": ranges guaranteed by input clipping | "data": observed (+margin)
    "range_margin": 0.1,        # widening of data ranges (range_mode="data")
    "sign_quantile": 1e-3,      # label mode: fraction of calibration points allowed inside the sign's eps band
    "sign_eps": None,           # label mode: explicit eps (normalized margin decided exactly)
    "sign_tol": 1e-2,           # label mode: max |step - {0,1}| outside the eps band
}


class _LinearRegressorBase(CKKSRegressorMixin, BaseCKKSEstimator):
    # uniform API with the other models: for a linear regressor the score *is* the prediction
    _extra_params = {"fhe_output": "score"}

    def _linear_params(self):
        """(W, b) of the fitted model: prediction = X @ W.T + b."""
        sk = self.sklearn_model_
        return sk.coef_, sk.intercept_

    def _make_program(self, X):
        if self.fhe_output not in ("score", "prediction"):
            raise ValueError("Linear regressors only support fhe_output='score' (the prediction itself)")
        W, b = self._linear_params()
        return build_linear_program(self, X, W, b, task="regression", output="score")


class _LinearClassifierBase(CKKSClassifierMixin, BaseCKKSEstimator):
    _extra_params = CLASSIFIER_EXTRA

    def _is_multinomial(self) -> bool:
        return False

    def _linear_params(self):
        """(W, b) of the fitted model: decision scores = X @ W.T + b."""
        sk = self.sklearn_model_
        return sk.coef_, sk.intercept_

    def _make_program(self, X):
        sk = self.sklearn_model_
        if self.fhe_output == "proba" and not hasattr(sk, "predict_proba"):
            raise ValueError(f"{type(self).__name__} has no predict_proba; use fhe_output='score' or 'label'")
        W, b = self._linear_params()
        rule = proba_rule(sk)
        if self.fhe_output == "proba" and rule == "binary_softmax":
            W, b = 2.0 * np.asarray(W), 2.0 * np.asarray(b)      # softmax([-d, d]) = sigmoid(2d)
        prog = build_linear_program(self, X, W, b, task="classification", multinomial=self._is_multinomial())
        prog.proba_rule = rule
        return prog


def _logistic_is_multinomial(sk) -> bool:
    """True when the fitted logistic model uses a softmax over classes (scikit-learn rules)."""
    if len(sk.classes_) <= 2:
        return False
    mc = getattr(sk, "multi_class", "auto")
    if mc == "ovr":
        return False
    return not (mc in ("auto", "deprecated") and getattr(sk, "solver", "lbfgs") == "liblinear")


# ---------------------------------------------------------------------------------- regressors
class LinearRegression(_LinearRegressorBase):
    """Ordinary least squares. FHE: X.W + b, in floating point (no quantization)."""

    sklearn_model_class = sk_lm.LinearRegression


class Ridge(_LinearRegressorBase):
    sklearn_model_class = sk_lm.Ridge


class RidgeCV(_LinearRegressorBase):
    sklearn_model_class = sk_lm.RidgeCV


class Lasso(_LinearRegressorBase):
    sklearn_model_class = sk_lm.Lasso


class LassoCV(_LinearRegressorBase):
    sklearn_model_class = sk_lm.LassoCV


class ElasticNet(_LinearRegressorBase):
    sklearn_model_class = sk_lm.ElasticNet


class ElasticNetCV(_LinearRegressorBase):
    sklearn_model_class = sk_lm.ElasticNetCV


class MultiTaskLasso(_LinearRegressorBase):
    sklearn_model_class = sk_lm.MultiTaskLasso


class MultiTaskLassoCV(_LinearRegressorBase):
    sklearn_model_class = sk_lm.MultiTaskLassoCV


class MultiTaskElasticNet(_LinearRegressorBase):
    sklearn_model_class = sk_lm.MultiTaskElasticNet


class MultiTaskElasticNetCV(_LinearRegressorBase):
    sklearn_model_class = sk_lm.MultiTaskElasticNetCV


class Lars(_LinearRegressorBase):
    sklearn_model_class = sk_lm.Lars


class LarsCV(_LinearRegressorBase):
    sklearn_model_class = sk_lm.LarsCV


class LassoLars(_LinearRegressorBase):
    sklearn_model_class = sk_lm.LassoLars


class LassoLarsCV(_LinearRegressorBase):
    sklearn_model_class = sk_lm.LassoLarsCV


class LassoLarsIC(_LinearRegressorBase):
    sklearn_model_class = sk_lm.LassoLarsIC


class OrthogonalMatchingPursuit(_LinearRegressorBase):
    sklearn_model_class = sk_lm.OrthogonalMatchingPursuit


class OrthogonalMatchingPursuitCV(_LinearRegressorBase):
    sklearn_model_class = sk_lm.OrthogonalMatchingPursuitCV


class BayesianRidge(_LinearRegressorBase):
    """Bayesian ridge regression. FHE: the predictive mean X.W + b (``return_std`` is not available)."""

    sklearn_model_class = sk_lm.BayesianRidge


class ARDRegression(_LinearRegressorBase):
    """Automatic relevance determination. FHE: the predictive mean X.W + b."""

    sklearn_model_class = sk_lm.ARDRegression


class HuberRegressor(_LinearRegressorBase):
    """Robust regression (Huber loss). Only training differs from least squares."""

    sklearn_model_class = sk_lm.HuberRegressor


class QuantileRegressor(_LinearRegressorBase):
    """Linear quantile regression (pinball loss)."""

    sklearn_model_class = sk_lm.QuantileRegressor


class TheilSenRegressor(_LinearRegressorBase):
    sklearn_model_class = sk_lm.TheilSenRegressor


class RANSACRegressor(_LinearRegressorBase):
    """RANSAC with a linear base estimator (the default LinearRegression, or any model with coef_)."""

    sklearn_model_class = sk_lm.RANSACRegressor

    def _linear_params(self):
        inner = self.sklearn_model_.estimator_
        if not hasattr(inner, "coef_"):
            raise ValueError("RANSACRegressor needs a linear base estimator (with coef_ and intercept_)")
        return inner.coef_, getattr(inner, "intercept_", 0.0)


if hasattr(sk_lm, "PassiveAggressiveRegressor"):  # removed in scikit-learn 1.10

    class PassiveAggressiveRegressor(_LinearRegressorBase):
        sklearn_model_class = sk_lm.PassiveAggressiveRegressor


class SGDRegressor(_LinearRegressorBase):
    sklearn_model_class = sk_lm.SGDRegressor


# ---------------------------------------------------------------------------------- classifiers
class LogisticRegression(_LinearClassifierBase):
    """Logistic regression. FHE: X.W + b (score), sigmoid/softmax (proba) or the label."""

    sklearn_model_class = sk_lm.LogisticRegression

    def _is_multinomial(self) -> bool:
        return _logistic_is_multinomial(self.sklearn_model_)


class LogisticRegressionCV(_LinearClassifierBase):
    """Logistic regression with built-in cross-validation of C (same encrypted program)."""

    sklearn_model_class = sk_lm.LogisticRegressionCV

    def _is_multinomial(self) -> bool:
        return _logistic_is_multinomial(self.sklearn_model_)


class RidgeClassifier(_LinearClassifierBase):
    """Least-squares classifier on {-1, 1} targets. FHE: decision function or label (no probabilities)."""

    sklearn_model_class = sk_lm.RidgeClassifier


class RidgeClassifierCV(_LinearClassifierBase):
    sklearn_model_class = sk_lm.RidgeClassifierCV


class Perceptron(_LinearClassifierBase):
    sklearn_model_class = sk_lm.Perceptron


if hasattr(sk_lm, "PassiveAggressiveClassifier"):  # removed in scikit-learn 1.10

    class PassiveAggressiveClassifier(_LinearClassifierBase):
        sklearn_model_class = sk_lm.PassiveAggressiveClassifier


class SGDClassifier(_LinearClassifierBase):
    """Linear classifier trained by SGD. Multiclass is one-vs-rest (normalized sigmoids for proba).

    ``fhe_output='proba'`` requires ``loss='log_loss'`` (sigmoid) and binary classification.
    """

    sklearn_model_class = sk_lm.SGDClassifier

    def _make_program(self, X):
        if self.fhe_output == "proba" and self.loss != "log_loss":
            raise ValueError("fhe_output='proba' requires loss='log_loss'")
        return super()._make_program(X)

    def predict_proba(self, X, fhe="disable"):
        if self.sklearn_model_.loss == "modified_huber" and FheMode.validate(fhe) != FheMode.DISABLE:
            raw = self._raw_predict(X, fhe)
            # scikit-learn's modified_huber probability: (clip(score, -1, 1) + 1) / 2
            p = (np.clip(raw, -1, 1) + 1) / 2
            if p.shape[1] == 1:
                return np.stack([1 - p[:, 0], p[:, 0]], axis=1)
            s = p.sum(axis=1, keepdims=True)
            return np.where(s == 0, 1.0 / p.shape[1], p / np.where(s == 0, 1, s))
        return super().predict_proba(X, fhe=fhe)
