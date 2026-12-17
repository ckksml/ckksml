"""Generalized linear models (PoissonRegressor, GammaRegressor, TweedieRegressor).

By default the linear predictor eta = X.W + b is computed on encrypted data and the inverse link
exp(eta) is applied in the clear on the client. With ``fhe_output="prediction"`` we also evaluate exp in FHE,
with range reduction (relative error ~ approx_tol on the whole range), so the server returns the
encrypted expected value (counts, claim amounts...) - which can then be summed homomorphically,
e.g. the total expected claims of a portfolio without decrypting any individual prediction.
"""

from sklearn import linear_model as sk_lm

from ..base import BaseCKKSEstimator, CKKSRegressorMixin
from ..programs.linear import build_linear_program

GLM_EXTRA = {
    "fhe_output": "score",   # "score" (linear predictor) | "prediction" (exp in FHE)
    "approx_tol": 1e-4,      # relative error of exp
    "range_mode": "box",
    "range_margin": 0.1,
}


class _GLMBase(CKKSRegressorMixin, BaseCKKSEstimator):
    _extra_params = GLM_EXTRA

    def _link_is_log(self) -> bool:
        return True

    def _make_program(self, X):
        sk = self.sklearn_model_
        if self._link_is_log():
            return build_linear_program(self, X, sk.coef_, sk.intercept_, task="glm", inverse_link="exp")
        # identity link: the linear predictor *is* the prediction, nothing else to evaluate
        return build_linear_program(self, X, sk.coef_, sk.intercept_, task="regression", output="score")


class PoissonRegressor(_GLMBase):
    sklearn_model_class = sk_lm.PoissonRegressor


class GammaRegressor(_GLMBase):
    sklearn_model_class = sk_lm.GammaRegressor


class TweedieRegressor(_GLMBase):
    sklearn_model_class = sk_lm.TweedieRegressor

    def _link_is_log(self) -> bool:
        link = self.sklearn_model_.link
        if link == "auto":
            return self.sklearn_model_.power > 0
        return link == "log"
