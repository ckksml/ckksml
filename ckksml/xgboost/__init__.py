"""XGBoost models (XGBoost's scikit-learn interface) with encrypted inference.

Same class names and constructor parameters as XGBoost's scikit-learn interface. The trees use the
encrypted program of the scikit-learn tree ensembles (``ckksml.programs.trees``); ``fhe_output='proba'``
evaluates the sigmoid (binary, on the exact margin range given by the leaf bounds) or the softmax
(multiclass) in FHE, after the encrypted ensemble sum.

* XGBClassifier / XGBRegressor: gradient-boosted trees.
* XGBRFClassifier / XGBRFRegressor: random forests (one boosting round of ``n_estimators`` parallel
  trees). XGBoost already scales the leaf values, so the margin is the plain sum of the trees, as for
  boosting; the program is the same.
* XGBRanker: learning to rank; ``fit`` takes ``group`` or ``qid`` as XGBoost does. Its prediction is the
  ranking score (the margin), handled like a regression (``fhe_output='per_tree'`` or ``'score'``). As in
  XGBoost, it has no ``score`` method.

Defaults are smaller than XGBoost's, to keep the encrypted program small (one slot block per leaf):
20 trees of depth 3 for the boosted models; 20 trees of depth 4 for the random forests, whose trees are
not corrected by later rounds and need more depth (the defaults of ckksml's RandomForest). Every XGBoost
parameter can be set.

Requires ``xgboost`` (``pip install ckksml[xgboost]``).
"""

import xgboost

from ..base import CKKSClassifierMixin, CKKSRegressorMixin
from ..programs.trees import extract_xgboost
from ..sklearn.tree import TREE_EXTRA, _TreeBase

XGB_EXTRA = {**TREE_EXTRA, "max_depth": 3, "n_estimators": 20}
XGB_RF_EXTRA = {**TREE_EXTRA, "max_depth": 4, "n_estimators": 20}


class XGBClassifier(CKKSClassifierMixin, _TreeBase):
    sklearn_model_class = xgboost.XGBClassifier
    _signature_sources = (xgboost.XGBClassifier, xgboost.XGBModel)
    _extra_params = XGB_EXTRA
    _kind = "xgb"

    def _extract(self, X):
        return extract_xgboost(self.sklearn_model_, "classification", X)


class XGBRegressor(CKKSRegressorMixin, _TreeBase):
    sklearn_model_class = xgboost.XGBRegressor
    _signature_sources = (xgboost.XGBRegressor, xgboost.XGBModel)
    _extra_params = XGB_EXTRA
    _kind = "xgb"
    _task = "regression"

    def _extract(self, X):
        return extract_xgboost(self.sklearn_model_, "regression", X)


# XGBoost 3.4 deprecated its random forest classes: they are available while the installed XGBoost has them
if hasattr(xgboost, "XGBRFClassifier"):

    class XGBRFClassifier(XGBClassifier):
        """XGBoost random forest classifier (``n_estimators`` parallel trees in one round)."""

        sklearn_model_class = xgboost.XGBRFClassifier
        _signature_sources = (xgboost.XGBRFClassifier, xgboost.XGBClassifier, xgboost.XGBModel)
        _extra_params = XGB_RF_EXTRA


if hasattr(xgboost, "XGBRFRegressor"):

    class XGBRFRegressor(XGBRegressor):
        """XGBoost random forest regressor (``n_estimators`` parallel trees in one round)."""

        sklearn_model_class = xgboost.XGBRFRegressor
        _signature_sources = (xgboost.XGBRFRegressor, xgboost.XGBRegressor, xgboost.XGBModel)
        _extra_params = XGB_RF_EXTRA


class XGBRanker(_TreeBase):
    """XGBoost ranker: ``fit(X, y, group=...)`` or ``fit(X, y, qid=...)``; ``predict`` returns the ranking
    scores. ``score``, where the installed XGBoost has it, runs in the clear."""

    sklearn_model_class = xgboost.XGBRanker
    _signature_sources = (xgboost.XGBRanker, xgboost.XGBModel)
    _extra_params = XGB_EXTRA
    _kind = "xgb"
    _task = "regression"
    _estimator_type = "ranker"
    predict = CKKSRegressorMixin.predict

    def _extract(self, X):
        return extract_xgboost(self.sklearn_model_, "regression", X)


__all__ = [name for name in ("XGBClassifier", "XGBRFClassifier", "XGBRFRegressor", "XGBRanker", "XGBRegressor")
           if name in globals()]
