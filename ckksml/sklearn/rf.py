"""Random forests (``sklearn.ensemble``) with encrypted inference."""

from sklearn import ensemble as sk_ens

from ..base import CKKSClassifierMixin, CKKSRegressorMixin
from .tree import TREE_EXTRA, _TreeBase

# smaller default ensembles than scikit-learn, to keep the encrypted program small
RF_EXTRA = {**TREE_EXTRA, "n_estimators": 20, "max_depth": 4}


class RandomForestClassifier(CKKSClassifierMixin, _TreeBase):
    sklearn_model_class = sk_ens.RandomForestClassifier
    _extra_params = RF_EXTRA
    _kind = "rf"


class RandomForestRegressor(CKKSRegressorMixin, _TreeBase):
    sklearn_model_class = sk_ens.RandomForestRegressor
    _extra_params = RF_EXTRA
    _kind = "rf"
    _task = "regression"
