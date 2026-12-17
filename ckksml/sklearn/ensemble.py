"""Tree ensembles of ``sklearn.ensemble`` beyond random forests, with encrypted inference.

All of them use the tree program of ``ckksml.programs.trees``: inputs quantized to ``n_bits`` on the calibration
box, exact bit-wise comparisons, one slot block per leaf. The model is trained on the quantization
grid (``fit``); the encrypted comparisons are exact on that grid (they equal the model's own comparison
on every quantized input), so the predictions are those of the model on the quantized inputs.

* ExtraTreesClassifier / Regressor: averaged trees, like random forests.
* GradientBoostingClassifier / Regressor: init + learning_rate * sum of regression trees; the
  constant init term is measured on calibration data.
* HistGradientBoostingClassifier / Regressor: baseline + sum of trees (identity-link losses for
  regression; log loss for classification).
* BaggingClassifier / Regressor of trees: average of tree probabilities / predictions, each tree on
  its own feature subset. BaggingRegressor of linear models: one averaged linear form (exact).
* AdaBoostClassifier (SAMME): a constant vector per leaf, summed exactly; the client applies
  scikit-learn's softmax for probabilities. AdaBoostRegressor: per-tree predictions are encrypted and
  the client takes the weighted median.

Defaults are smaller ensembles than scikit-learn's (20 trees of depth 4 / 3), as for random forests
and XGBoost, to keep the encrypted program small; every scikit-learn parameter can be set.
"""

import numpy as np
from sklearn import ensemble as sk_ens

from ..base import CKKSClassifierMixin, CKKSRegressorMixin
from ..programs.linear import build_linear_program
from ..programs.trees import (
    extract_adaboost,
    extract_bagging,
    extract_gradient_boosting,
    extract_hist_gradient_boosting,
    extract_random_trees_embedding,
)
from .rf import RF_EXTRA
from .tree import TREE_EXTRA, _TreeBase

GB_EXTRA = {**TREE_EXTRA, "n_estimators": 20, "max_depth": 3}
HGB_EXTRA = {**TREE_EXTRA, "max_iter": 20, "max_depth": 4}


class ExtraTreesClassifier(CKKSClassifierMixin, _TreeBase):
    sklearn_model_class = sk_ens.ExtraTreesClassifier
    _extra_params = RF_EXTRA
    _kind = "rf"


class ExtraTreesRegressor(CKKSRegressorMixin, _TreeBase):
    sklearn_model_class = sk_ens.ExtraTreesRegressor
    _extra_params = RF_EXTRA
    _kind = "rf"
    _task = "regression"


class GradientBoostingClassifier(CKKSClassifierMixin, _TreeBase):
    sklearn_model_class = sk_ens.GradientBoostingClassifier
    _extra_params = GB_EXTRA

    def _extract(self, X):
        return extract_gradient_boosting(self.sklearn_model_, "classification", X)


class GradientBoostingRegressor(CKKSRegressorMixin, _TreeBase):
    sklearn_model_class = sk_ens.GradientBoostingRegressor
    _extra_params = GB_EXTRA
    _task = "regression"

    def _extract(self, X):
        return extract_gradient_boosting(self.sklearn_model_, "regression", X)


class HistGradientBoostingClassifier(CKKSClassifierMixin, _TreeBase):
    sklearn_model_class = sk_ens.HistGradientBoostingClassifier
    _extra_params = HGB_EXTRA

    def _extract(self, X):
        return extract_hist_gradient_boosting(self.sklearn_model_, "classification", X)


class HistGradientBoostingRegressor(CKKSRegressorMixin, _TreeBase):
    sklearn_model_class = sk_ens.HistGradientBoostingRegressor
    _extra_params = HGB_EXTRA
    _task = "regression"

    def _extract(self, X):
        return extract_hist_gradient_boosting(self.sklearn_model_, "regression", X)


BAG_EXTRA = {**TREE_EXTRA, "n_estimators": 10}
ADA_EXTRA = {**TREE_EXTRA, "n_estimators": 50}


def _is_tree_base(est):
    return est is None or hasattr(est, "tree_") or type(est).__name__ in (
        "DecisionTreeClassifier", "DecisionTreeRegressor", "ExtraTreeClassifier", "ExtraTreeRegressor")


class BaggingClassifier(CKKSClassifierMixin, _TreeBase):
    sklearn_model_class = sk_ens.BaggingClassifier
    _extra_params = BAG_EXTRA

    def _extract(self, X):
        return extract_bagging(self.sklearn_model_, "classification")


class BaggingRegressor(CKKSRegressorMixin, _TreeBase):
    """Bagging of trees (tree program) or of linear regressors (one averaged linear form)."""

    sklearn_model_class = sk_ens.BaggingRegressor
    _extra_params = BAG_EXTRA
    _task = "regression"

    def fit(self, X, y, **fit_params):
        if _is_tree_base(self.estimator):
            return super().fit(X, y, **fit_params)
        from ..base import BaseCKKSEstimator

        return BaseCKKSEstimator.fit(self, X, y, **fit_params)

    def _make_program(self, X):
        sk = self.sklearn_model_
        if all(hasattr(e, "tree_") for e in sk.estimators_):
            return super()._make_program(X)
        from .meta import LinearUnit

        d = sk.n_features_in_
        W, b = np.zeros((1, d)), np.zeros(1)
        for est, feats in zip(sk.estimators_, sk.estimators_features_):
            u = LinearUnit(est, self)
            np.add.at(W, (slice(None), feats), u.W)   # repeated features add up
            b += u.b
        n = len(sk.estimators_)
        return build_linear_program(self, X, W / n, b / n, task="regression", output="score")

    def _extract(self, X):
        return extract_bagging(self.sklearn_model_, "regression")


class AdaBoostClassifier(CKKSClassifierMixin, _TreeBase):
    sklearn_model_class = sk_ens.AdaBoostClassifier
    _extra_params = ADA_EXTRA

    def _extract(self, X):
        return extract_adaboost(self.sklearn_model_, "classification")

    def decision_function(self, X, fhe="disable"):
        if fhe == "disable":
            return self.sklearn_model_.decision_function(X)
        return self.program_.postprocess_decision(self._raw_predict(X, fhe))


class AdaBoostRegressor(CKKSRegressorMixin, _TreeBase):
    sklearn_model_class = sk_ens.AdaBoostRegressor
    _extra_params = ADA_EXTRA
    _task = "regression"

    def _extract(self, X):
        return extract_adaboost(self.sklearn_model_, "regression")


class RandomTreesEmbedding(_TreeBase):
    """Totally random trees embedding. FHE: the id of the leaf reached in every tree (exact, per-tree outputs);
    the client one-hot encodes them with the fitted encoder, as scikit-learn's transform."""

    sklearn_model_class = sk_ens.RandomTreesEmbedding
    _extra_params = {**TREE_EXTRA, "n_estimators": 10, "max_depth": 4}
    _task = "regression"

    def fit(self, X, y=None, **fit_params):
        return super().fit(X, None, **fit_params)

    def _extract(self, X):
        return extract_random_trees_embedding(self.sklearn_model_)

    def transform(self, X, fhe="disable"):
        from ..common.fhe_mode import FheMode
        from ..common.utils import to_numpy_2d

        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            out = self.sklearn_model_.transform(to_numpy_2d(X))
            return np.asarray(out.toarray() if hasattr(out, "toarray") else out, dtype=np.float64)
        return self.program_.postprocess_transform(self._raw_predict(X, fhe))
