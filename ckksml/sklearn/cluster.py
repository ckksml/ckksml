"""Clustering models with a prediction for new samples (``sklearn.cluster``), with encrypted inference.

The encrypted program computes the squared euclidean distances to the model's centres,
||x||^2 - 2 c.x + ||c||^2 (exact). The client takes the nearest centre (``predict``) or the square roots
(``transform``):

* KMeans, MiniBatchKMeans, AffinityPropagation, MeanShift: nearest cluster centre;
* Birch: nearest subcluster centre, then its cluster label;
* BisectingKMeans: the distances to every centre of the bisecting tree; the client walks the tree as
  scikit-learn does (at each node, the nearer of the two children).

DBSCAN, OPTICS, HDBSCAN, AgglomerativeClustering and SpectralClustering only label their training data
(``fit_predict``); they have no prediction for new samples. FeatureAgglomeration is a transformer
(``ckksml.sklearn.transformers``).
"""

import numpy as np
from sklearn import cluster as sk_cluster

from ..base import BaseCKKSEstimator
from ..common.fhe_mode import FheMode
from ..common.utils import to_numpy_2d
from ..programs.core import InputBox
from ..programs.featuremap import SqDistMap
from .transformers import TransformProgram


class ArgminLabeler:
    def __init__(self, labels=None):
        self.labels = None if labels is None else np.asarray(labels)

    def __call__(self, D):
        idx = np.argmin(D, axis=1)
        return idx if self.labels is None else self.labels[idx]


class TreeLabeler:
    """Bisecting tree: nodes[i] = (left index, right index, label); leaves have no children."""

    def __init__(self, nodes):
        self.nodes = nodes

    def __call__(self, D):
        out = np.empty(len(D), dtype=np.int32)
        for s in range(len(D)):
            i = 0
            while self.nodes[i][0] is not None:
                left, right, _ = self.nodes[i]
                i = left if D[s, left] <= D[s, right] else right
            out[s] = self.nodes[i][2]
        return out


class ClusterProgram(TransformProgram):
    def __init__(self, box, clip, centres, labeler, transform_cols):
        super().__init__(box, clip, SqDistMap(centres))
        self.labeler, self.transform_cols = labeler, np.asarray(transform_cols)

    def postprocess_predict(self, raw):
        return self.labeler(raw)

    def postprocess_transform(self, raw):
        return np.sqrt(np.maximum(raw[:, self.transform_cols], 0.0))

    def describe(self):
        return {"model": "cluster", "centres": self.fmap.n_out if self.fmap is not None else None}


class _CentreClusterBase(BaseCKKSEstimator):
    _extra_params = {"fhe_output": "score"}

    def fit(self, X, y=None, **fit_params):
        X = to_numpy_2d(X)
        self.sklearn_model_ = self.sklearn_model_class(**self.get_sklearn_params())
        self.sklearn_model_.fit(X, **fit_params)
        self._on_fitted(X)
        return self

    def _centres(self):
        """(centres, labeler, columns used by transform)."""
        C = np.asarray(self.sklearn_model_.cluster_centers_, dtype=np.float64)
        return C, ArgminLabeler(), np.arange(len(C))

    def _make_program(self, X):
        C, labeler, cols = self._centres()
        box = InputBox(X, self.input_margin, getattr(self, "input_bounds", None))
        return ClusterProgram(box, self.clip_inputs, C, labeler, cols)

    def predict(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return self.sklearn_model_.predict(to_numpy_2d(X))
        return self.program_.postprocess_predict(self._raw_predict(X, fhe))

    def transform(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return self.sklearn_model_.transform(to_numpy_2d(X))
        return self.program_.postprocess_transform(self._raw_predict(X, fhe))

    def fit_predict(self, X, y=None, **fit_params):
        return self.fit(X, **fit_params).sklearn_model_.labels_


class KMeans(_CentreClusterBase):
    sklearn_model_class = sk_cluster.KMeans


class MiniBatchKMeans(_CentreClusterBase):
    sklearn_model_class = sk_cluster.MiniBatchKMeans


class AffinityPropagation(_CentreClusterBase):
    sklearn_model_class = sk_cluster.AffinityPropagation

    def _centres(self):
        sk = self.sklearn_model_
        if sk.affinity != "euclidean":
            raise ValueError("AffinityPropagation: only affinity='euclidean' has centres to compare with")
        if len(sk.cluster_centers_indices_) == 0:
            raise ValueError("AffinityPropagation did not converge: there are no cluster centres")
        return super()._centres()


class MeanShift(_CentreClusterBase):
    sklearn_model_class = sk_cluster.MeanShift


class Birch(_CentreClusterBase):
    sklearn_model_class = sk_cluster.Birch

    def _centres(self):
        sk = self.sklearn_model_
        C = np.asarray(sk.subcluster_centers_, dtype=np.float64)
        return C, ArgminLabeler(sk.subcluster_labels_), np.arange(len(C))


class BisectingKMeans(_CentreClusterBase):
    sklearn_model_class = sk_cluster.BisectingKMeans

    def _centres(self):
        sk = self.sklearn_model_
        shift = getattr(sk, "_X_mean", 0.0)
        centres, nodes = [], []

        def visit(node):
            i = len(nodes)
            nodes.append(None)
            centres.append(np.asarray(node.center, dtype=np.float64) + shift)
            if node.left is None:
                nodes[i] = (None, None, int(node.label))
            else:
                left = visit(node.left)
                right = visit(node.right)
                nodes[i] = (left, right, -1)
            return i

        visit(sk._bisecting_tree)
        C = np.vstack(centres)
        leaf_of_label = {lab: i for i, (l, r, lab) in enumerate(nodes) if l is None}
        cols = [leaf_of_label[k] for k in range(len(sk.cluster_centers_))]
        return C, TreeLabeler(nodes), cols
