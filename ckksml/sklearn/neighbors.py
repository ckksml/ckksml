"""Neighbour-based classifiers (``sklearn.neighbors``): KNeighborsClassifier and NearestCentroid.

KNeighborsClassifier

Algorithm (all training pairs in SIMD slots, slot = q*n^2 + j*n + i, n = next_pow2(n_train)):

1. pairwise distance comparison - for a query x, d_j - d_i is LINEAR in x:
       d_j - d_i = -2 x.(X_j - X_i) + ||X_j||^2 - ||X_i||^2          (||x||^2 cancels)
   so all n^2 comparisons cost one plaintext-weighted sum (1 level) on the broadcast query.
   Ties are broken by index (i < j counts as closer) with a +-eps offset, i.e. exactly at the
   resolution of the sign approximation.
2. s_ij  = step((d_j - d_i) / R)            composite sign, R = exact bound over the input box
3. rank_j = sum_i s_ij                       log2(n) rotations
4. top_j  = step((k - 1/2 - rank_j) / n)     1 iff j is among the k nearest
5. votes_c = sum_j top_j [y_j = c]           log2(n) rotations
   -> "votes" (default): the vote count of each class (equivalent to the k nearest labels); the client takes
      the majority (ties -> smallest class, like scikit-learn).
   -> "label": the argmax is also computed in FHE (pairwise comparisons of vote counts).

The two composite signs make this the deepest program of the library; on large training sets
it needs a 2^16-2^17 ring, so it is meant for small reference sets.
"""

from types import SimpleNamespace

import numpy as np
from sklearn import neighbors as sk_nb

from ..base import BaseCKKSEstimator, CKKSClassifierMixin, CKKSRegressorMixin
from ..ckks.approx import SignApprox
from ..common.fhe_mode import FheMode
from ..common.utils import next_pow2, to_numpy_2d
from ..programs.core import CKKSProgram, InputBox, Layout
from ..programs.linear import _softmax, build_linear_program
from .linear_model import CLASSIFIER_EXTRA, _LinearClassifierBase


class KNNLayout(Layout):
    kind = "knn"

    def __init__(self, program: "KNNProgram", slots: int, n_samples: int):
        self.program, self.slots = program, slots
        P = program.n_pad * program.n_pad
        if slots >= P:
            self.queries_per_ct = slots // P
            self.n_chunks = 1
        else:
            self.queries_per_ct = 1
            self.n_chunks = P // slots
        self.n_groups = max(1, -(-n_samples // self.queries_per_ct))
        self._consts = None

    @property
    def consts(self):
        """Server-side constants (they contain the training set): computed only where forward runs."""
        if self._consts is None:
            self._consts = self.program.constants(self.slots, self.queries_per_ct, self.n_chunks)
        return self._consts

    def n_inputs(self, group):
        return self.program.n_features

    def pack_group(self, X, g):
        P = self.program.n_pad ** 2
        center = self.program.box.center  # unused slots stay inside the box (bounded comparisons)
        part = X[g * self.queries_per_ct:(g + 1) * self.queries_per_ct]
        vecs = []
        for f in range(self.program.n_features):
            v = np.full(self.slots, center[f])
            for q, row in enumerate(part):
                v[q * P:(q + 1) * P] = row[f]           # query broadcast over its pair region
            vecs.append(v)
        return vecs

    def unpack(self, outs_per_group, n):
        P = self.program.n_pad ** 2
        rows = []
        for outs in outs_per_group:
            rows.append(np.stack([o[: self.queries_per_ct * P: P][: self.queries_per_ct] for o in outs], axis=1))
        return np.concatenate(rows, axis=0)[:n]


class KNNProgram(CKKSProgram):
    def __init__(self, box: InputBox, clip: bool, X: np.ndarray, y_idx: np.ndarray, n_classes: int, k: int,
                 R: float, sign_dist: SignApprox, sign_rank: SignApprox, output: str, sign_vote: SignApprox,
                 task: str = "classification", values: np.ndarray = None, offset: np.ndarray = None):
        super().__init__(box, clip, packing="pairs")
        self.X, self.y, self.n_classes, self.k = X, y_idx, n_classes, k
        self.task = task
        if values is None:                       # classification: one-hot labels -> vote counts
            values = np.zeros((n_classes, len(X)))
            values[np.asarray(y_idx), np.arange(len(X))] = 1.0
        self.values = np.atleast_2d(np.asarray(values, dtype=np.float64))   # (n_out, n_train)
        self.offset = np.zeros(self.values.shape[0]) if offset is None else np.asarray(offset, dtype=np.float64)
        self.n_train, self.n_features = X.shape
        self.n_pad = next_pow2(self.n_train)
        self.R, self.sign_dist, self.sign_rank, self.sign_vote = R, sign_dist, sign_rank, sign_vote
        self.output = output
        self._cache: dict = {}

    def trace_counts(self, slots):
        return [1]

    def layout(self, slots, n_samples):
        return KNNLayout(self, slots, n_samples)

    def constants(self, slots, queries_per_ct, n_chunks):
        key = (slots, queries_per_ct, n_chunks)
        if key in self._cache:
            return self._cache[key]
        n, N_ = self.n_pad, self.n_train
        P = n * n
        Xp = np.zeros((n, self.n_features))
        Xp[:N_] = self.X
        sq = (Xp ** 2).sum(axis=1)
        jj, ii = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")     # slot j*n + i
        valid = (jj < N_) & (ii < N_) & (jj != ii)
        eps = self.sign_dist.eps
        # C_ij = (||X_j||^2 - ||X_i||^2)/R + tie-break; invalid pairs forced to -1 (never "closer")
        C = (sq[jj] - sq[ii]) / self.R + np.where(ii < jj, eps, -eps)
        C = np.where(valid, C, -1.0).ravel()
        Pf = [np.where(valid, -2.0 * (Xp[jj, f] - Xp[ii, f]) / self.R, 0.0).ravel() for f in range(self.n_features)]
        labels = [np.zeros(P) for _ in range(len(self.values))]
        for o in range(len(self.values)):
            labels[o][np.arange(N_) * n] = self.values[o]
        chunks = []
        span = P if n_chunks == 1 else slots
        for c in range(n_chunks):
            sl = slice(c * span, (c + 1) * span)

            def tile(v, sl=sl):
                out = np.zeros(slots)
                for q in range(queries_per_ct):
                    out[q * span:(q + 1) * span] = v[sl]
                return out

            chunks.append({"P": [tile(p) for p in Pf], "C": tile(C), "labels": [tile(lab) for lab in labels]})
        out = {"chunks": chunks, "rank_sum": n, "vote_sum": (n if n_chunks == 1 else slots // n)}
        self._cache[key] = out
        return out

    def forward(self, B, inputs, layout, group):
        consts = layout.consts
        n = self.n_pad
        votes = None
        for ch in consts["chunks"]:
            D = B.add(B.sum([B.mul(inputs[f], ch["P"][f]) for f in range(self.n_features)]), ch["C"])
            s = B.step(D, self.sign_dist)
            rank = B.rot_sum(s, 1, consts["rank_sum"])
            top = B.step(B.sub(B.mul(rank, -1.0 / n), -(self.k - 0.5) / n), self.sign_rank)
            v = [B.rot_sum(B.mul(top, lab), n, consts["vote_sum"]) for lab in ch["labels"]]
            votes = v if votes is None else [B.add(a, b) for a, b in zip(votes, v)]
        if self.output == "votes":
            return votes
        # encrypted argmax with deterministic tie-break towards the smallest class (like scikit-learn)
        C = self.n_classes
        pairs = [(a, b) for a in range(C) for b in range(a + 1, C)]
        steps = {}
        for a, b in pairs:
            diff = B.mul(B.add(B.sub(votes[a], votes[b]), 0.5), 1.0 / (self.k + 1))    # a wins ties
            steps[(a, b)] = B.step(diff, self.sign_vote)
        onehot = []
        for a in range(C):
            fs = [steps[(a, b)] if a < b else B.sub(B.mul(steps[(b, a)], -1.0), -1.0) for b in range(C) if b != a]
            onehot.append(B.product(fs) if fs else votes[a])
        return onehot

    def postprocess_predict(self, raw):
        if self.task == "regression":            # mean target of the k nearest neighbours
            y = raw + self.offset
            return y.ravel() if y.shape[1] == 1 else y
        # votes are integers up to approximation noise: round, then argmax (ties -> smallest class)
        return np.argmax(np.round(raw), axis=1)

    def postprocess_proba(self, raw):
        if self.output != "votes":
            raise ValueError("predict_proba needs fhe_output='votes'")
        v = np.clip(np.round(raw), 0, None)
        return v / np.maximum(v.sum(axis=1, keepdims=True), 1)

    def postprocess_decision(self, raw):
        raise ValueError("KNN has no decision_function")

    def value_bound(self) -> float:
        """Queries (box), normalized differences and their partial sums, ranks (<= n) and votes (<= k)."""
        xmax = np.maximum(np.abs(self.box.lo), np.abs(self.box.hi))
        spread = self.X.max(axis=0) - self.X.min(axis=0)
        partial = float(np.sum(2.0 * spread * xmax) / self.R) + 2.0
        out = float(np.abs(self.values).sum(axis=1).max()) * 1.1     # partial sums of the weighted top-k
        return float(max(super().value_bound(), partial, self.n_pad * 1.1, self.k + 1.0, out))

    def client_view(self) -> "KNNProgram":
        """Copy without the training set (X, y), ranges or approximations."""
        import copy

        view = copy.copy(self)
        view.X, view.y, view.values, view._cache = None, None, None, {}
        view.sign_dist = view.sign_rank = view.sign_vote = None
        view.R = None
        return view

    def describe(self):
        return {"model": "knn", "task": self.task, "n_train": self.n_train, "n_pad": self.n_pad, "k": self.k,
                "fhe_output": self.output, "sign_distance": self.sign_dist.to_dict(),
                "sign_rank": self.sign_rank.to_dict()}


class KNeighborsClassifier(CKKSClassifierMixin, BaseCKKSEstimator):
    sklearn_model_class = sk_nb.KNeighborsClassifier
    _extra_params = {
        "fhe_output": "votes",     # "votes" (vote count per class) | "label"
        "sign_quantile": 1e-3,     # fraction of calibration distance comparisons allowed inside eps
        "sign_eps": None,
        "n_calibration_queries": 64,
    }

    def _make_program(self, X):
        sk = self.sklearn_model
        if sk.weights != "uniform":
            raise ValueError("Only weights='uniform' is supported in FHE")
        if not (sk.metric in ("euclidean",) or (sk.metric == "minkowski" and sk.p == 2)):
            raise ValueError("Only the euclidean metric is supported in FHE")
        if getattr(sk, "outputs_2d_", False):
            raise ValueError("multi-output KNeighborsClassifier is not supported in FHE")
        Xtr = np.asarray(sk._fit_X, dtype=np.float64)
        y_idx = np.asarray(sk._y).reshape(-1)
        box = InputBox(np.vstack([Xtr, X]), self.input_margin, getattr(self, "input_bounds", None))
        Xc = box.clip(X) if self.clip_inputs else X
        n_train = len(Xtr)
        # R: exact bound of |d_j - d_i| over the box (linear in x)
        sq = (Xtr ** 2).sum(axis=1)
        diffs = Xtr[:, None, :] - Xtr[None, :, :]                      # (j, i, f)
        lin = np.where(diffs >= 0, diffs * box.hi, diffs * box.lo).sum(-1)  # max of x.(X_j - X_i)
        lin_min = np.where(diffs >= 0, diffs * box.lo, diffs * box.hi).sum(-1)
        const = sq[:, None] - sq[None, :]
        R = float(max(np.abs(-2 * lin + const).max(), np.abs(-2 * lin_min + const).max(), 1e-12)) * 1.01
        # eps from calibration queries
        rng = np.random.default_rng(0)
        Q = Xc[rng.choice(len(Xc), size=min(self.n_calibration_queries, len(Xc)), replace=False)]
        d = ((Q[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)              # (q, n_train)
        gaps = np.abs(d[:, :, None] - d[:, None, :]) / R
        gaps = gaps[gaps > 0]
        eps = self.sign_eps or float(np.quantile(gaps, self.sign_quantile))
        eps = float(np.clip(eps, 2.0 ** -16, 0.25))
        # tie-break offset h = 0.4 eps; R widened by 1/(1 - h) so that |gap / R| + h <= 1 (every sign argument
        # stays in [-1, 1]) and a gap >= eps (in units of the original R) stays at least h away from 0
        h = 0.4 * eps
        R = R / (1.0 - h)
        n_pad = next_pow2(n_train)
        # rank error budget: n * tol_dist <= 1/4, so a rank is within 1/4 of an integer and the argument of the
        # rank step, (k - 1/2 - rank) / n, is at least 1/(4n) away from 0
        sign_dist = SignApprox.design(h, tol=min(1e-2, 0.25 / n_pad))
        # votes add n_pad step outputs: total error <= 0.2 per vote, so (v_a - v_b + 1/2) is >= 0.1 away from 0
        sign_rank = SignApprox.design(0.25 / n_pad, tol=min(1e-2, 0.2 / n_pad))
        sign_vote = SignApprox.design(0.1 / (self.n_neighbors + 1), tol=1e-2)
        return KNNProgram(box, self.clip_inputs, Xtr, y_idx, len(sk.classes_), int(sk.n_neighbors), R,
                          sign_dist, sign_rank, self.fhe_output, sign_vote)


class _CentroidPost:
    """scikit-learn >= 1.6. The server returns two blocks of class scores: [nearest-centroid scores | discriminant
    scores]. ``predict`` uses the first block when the priors are uniform (scikit-learn then takes the nearest
    centroid) and the second otherwise; ``predict_proba`` is the softmax of the discriminant scores."""

    def __init__(self, n_classes, uniform):
        self.k, self.uniform = int(n_classes), bool(uniform)

    def predict(self, inner, raw):
        return np.argmax(raw[:, :self.k] if self.uniform else raw[:, self.k:], axis=1)

    def proba(self, inner, raw):
        return _softmax(raw[:, self.k:])

    def decision(self, inner, raw):
        d = raw[:, self.k:]
        if self.k == 2:
            return d[:, 1] - d[:, 0]
        raise ValueError("the multiclass decision_function of NearestCentroid adds -||x / s||^2 (s: within-class "
                         "standard deviations) to every class score; it is not computed in FHE. predict and "
                         "predict_proba are exact.")


class NearestCentroid(_LinearClassifierBase):
    """Nearest centroid classifier (euclidean metric).

    argmin_k ||x - c_k||^2 = argmax_k (2 c_k.x - ||c_k||^2), since ||x||^2 is common to every class: the class
    scores are linear forms, computed exactly by the linear program. scikit-learn >= 1.6 adds predict_proba,
    the softmax of the discriminant -||(x - c_k) / s||^2 + 2 log p_k (s: within-class standard deviations, p:
    priors); without the term -||x / s||^2, common to every class, it is also linear. The default output then
    holds both sets of scores, and the client uses each where scikit-learn does. ``fhe_output='label'`` takes
    the argmax in FHE, ``'proba'`` the softmax of the discriminant.
    """

    sklearn_model_class = sk_nb.NearestCentroid
    _extra_params = {k: v for k, v in CLASSIFIER_EXTRA.items() if k not in ("approx_tol", "approx_degree")}

    def _make_program(self, X):
        sk = self.sklearn_model
        if sk.metric not in ("euclidean",):
            raise ValueError("Only metric='euclidean' is supported in FHE")
        if not hasattr(sk, "within_class_std_dev_"):                  # scikit-learn < 1.6: no probabilities
            if self.fhe_output == "proba":
                raise ValueError("NearestCentroid has no predict_proba; use fhe_output='score' or 'label'")
            return super()._make_program(X)
        k = len(sk.classes_)
        uniform = bool(np.isclose(sk.class_prior_, 1.0 / k).all())
        Wr, br = self._linear_params()
        Wd, bd = self._discriminant_params()
        if self.fhe_output == "label":
            W, b = (Wr, br) if uniform else (Wd, bd)
            return build_linear_program(self, X, W, b, task="classification", multinomial=True)
        if self.fhe_output == "proba":
            prog = build_linear_program(self, X, Wd, bd, task="classification", multinomial=True)
            prog.proba_rule = "default"
            return prog
        from .meta import PostProgram

        prog = build_linear_program(self, X, np.vstack([Wr, Wd]), np.concatenate([br, bd]), task="regression",
                                    output="score")
        return PostProgram(prog, _CentroidPost(k, uniform))

    def _linear_params(self):
        c = np.asarray(self.sklearn_model.centroids_, dtype=np.float64)
        return 2.0 * c, -(c ** 2).sum(axis=1)

    def _discriminant_params(self):
        """Linear part of scikit-learn's discriminant -||(x - c_k) / s||^2 + 2 log p_k."""
        sk = self.sklearn_model
        if np.any(np.asarray(sk.class_prior_) <= 0):
            raise ValueError("NearestCentroid with a zero prior is not supported in FHE")
        s = np.asarray(sk.within_class_std_dev_, dtype=np.float64)
        s = np.where(s != 0, s, 1.0)                                   # scikit-learn leaves those features unscaled
        c = np.asarray(sk.centroids_, dtype=np.float64) / s
        return 2.0 * c / s, -(c ** 2).sum(axis=1) + 2.0 * np.log(np.asarray(sk.class_prior_, dtype=np.float64))

    def decision_function(self, X, fhe="disable"):
        """scikit-learn's decision_function (>= 1.6); before 1.6, the class scores 2 c_k.x - ||c_k||^2."""
        if FheMode.validate(fhe) == FheMode.DISABLE and not hasattr(self.sklearn_model, "decision_function"):
            W, b = self._linear_params()
            return to_numpy_2d(X) @ W.T + b
        return super().decision_function(X, fhe=fhe)


class KNeighborsRegressor(CKKSRegressorMixin, BaseCKKSEstimator):
    """k-nearest neighbours regression (uniform weights, euclidean metric).

    Same encrypted program as KNeighborsClassifier: pairwise comparisons, ranks and the top-k indicator;
    the indicator weights the centred targets (y_j - mean) / k instead of one-hot labels, and the
    client adds the mean back. The rank sign is designed so that the error of the prediction is at
    most ``approx_tol`` times the largest centred target.
    """

    sklearn_model_class = sk_nb.KNeighborsRegressor
    _extra_params = {
        "fhe_output": "prediction",
        "approx_tol": 1e-3,        # max error of the prediction, relative to max |y - mean|
        "sign_quantile": 1e-3,
        "sign_eps": None,
        "n_calibration_queries": 64,
    }

    def _make_program(self, X):
        sk = self.sklearn_model
        if sk.weights != "uniform":
            raise ValueError("Only weights='uniform' is supported in FHE")
        if not (sk.metric in ("euclidean",) or (sk.metric == "minkowski" and sk.p == 2)):
            raise ValueError("Only the euclidean metric is supported in FHE")
        Xtr = np.asarray(sk._fit_X, dtype=np.float64)
        y = np.asarray(sk._y, dtype=np.float64).reshape(len(Xtr), -1)
        k = int(sk.n_neighbors)
        offset = y.mean(axis=0)
        values = ((y - offset) / k).T
        box = InputBox(np.vstack([Xtr, X]), self.input_margin, getattr(self, "input_bounds", None))
        Xc = box.clip(X) if self.clip_inputs else X
        sq = (Xtr ** 2).sum(axis=1)
        diffs = Xtr[:, None, :] - Xtr[None, :, :]
        lin = np.where(diffs >= 0, diffs * box.hi, diffs * box.lo).sum(-1)
        lin_min = np.where(diffs >= 0, diffs * box.lo, diffs * box.hi).sum(-1)
        const = sq[:, None] - sq[None, :]
        R = float(max(np.abs(-2 * lin + const).max(), np.abs(-2 * lin_min + const).max(), 1e-12)) * 1.01
        rng = np.random.default_rng(0)
        Q = Xc[rng.choice(len(Xc), size=min(self.n_calibration_queries, len(Xc)), replace=False)]
        d = ((Q[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
        gaps = np.abs(d[:, :, None] - d[:, None, :]) / R
        gaps = gaps[gaps > 0]
        eps = self.sign_eps or float(np.quantile(gaps, self.sign_quantile))
        eps = float(np.clip(eps, 2.0 ** -16, 0.25))
        # tie-break offset h = 0.4 eps; R widened by 1/(1 - h) so that |gap / R| + h <= 1 (every sign argument
        # stays in [-1, 1]) and a gap >= eps (in units of the original R) stays at least h away from 0
        h = 0.4 * eps
        R = R / (1.0 - h)
        n_pad = next_pow2(len(Xtr))
        sign_dist = SignApprox.design(h, tol=min(1e-2, 0.25 / n_pad))
        # n_pad indicator errors of at most tol each, weighted by |y - mean| / k: error <= approx_tol * max|y - mean|
        sign_rank = SignApprox.design(0.25 / n_pad, tol=min(1e-2, self.approx_tol * k / n_pad))
        return KNNProgram(box, self.clip_inputs, Xtr, np.zeros(len(Xtr), dtype=int), 1, k, R, sign_dist, sign_rank,
                          "votes", None, task="regression", values=values, offset=offset)


class _RadiusPost:
    """Votes (classifier) or sums (regressor) of the neighbours inside the radius, combined by the client."""

    def __init__(self, task, n_out, offset=None, outlier_index=None):
        self.task, self.n_out, self.offset, self.outlier_index = task, n_out, offset, outlier_index

    def predict(self, inner, raw):
        if self.task == "regression":
            count = np.round(raw[:, -1])
            with np.errstate(invalid="ignore", divide="ignore"):
                y = raw[:, :-1] / count[:, None] + self.offset
            y[count == 0] = np.nan                      # no neighbour within the radius (scikit-learn: nan)
            return y.ravel() if y.shape[1] == 1 else y
        votes = np.round(raw)
        empty = votes.sum(axis=1) == 0
        if empty.any() and self.outlier_index is None:
            raise ValueError("No neighbors found for some samples within the radius; set outlier_label")
        idx = np.argmax(votes, axis=1)
        idx[empty] = self.outlier_index      # -1: an outlier label that is not one of the classes
        return idx

    def proba(self, inner, raw):
        if self.task == "regression":
            raise ValueError("regressors have no predict_proba")
        v = np.clip(np.round(raw), 0, None)
        empty = v.sum(axis=1) == 0
        if empty.any() and self.outlier_index is None:
            raise ValueError("No neighbors found for some samples within the radius; set outlier_label")
        p = v / np.maximum(v.sum(axis=1, keepdims=True), 1)
        if self.outlier_index is not None and self.outlier_index >= 0:
            p[empty, self.outlier_index] = 1.0     # scikit-learn: probability 1 on the outlier class
        return p

    def decision(self, inner, raw):
        raise ValueError("radius neighbours have no decision_function")


def _radius_program(est, X, task):
    """Indicator [||x - x_i||^2 <= r^2] for every training point (composite sign on the exact squared
    distance, normalized by its exact range over the box), weighted by one-hot labels or targets."""
    from ..programs.kernel import build_kernel_program
    from .meta import PostProgram

    sk = est.sklearn_model
    if sk.weights != "uniform":
        raise ValueError("Only weights='uniform' is supported in FHE")
    if not (sk.metric in ("euclidean",) or (sk.metric == "minkowski" and sk.p == 2)):
        raise ValueError("Only the euclidean metric is supported in FHE")
    Xtr = np.asarray(sk._fit_X, dtype=np.float64)
    n = len(Xtr)
    r2 = float(sk.radius) ** 2
    if task == "classification":
        if getattr(sk, "outputs_2d_", False):
            raise ValueError("multi-output RadiusNeighborsClassifier is not supported in FHE")
        y = np.asarray(sk._y).reshape(-1)
        C = np.zeros((len(sk.classes_), n))
        C[y, np.arange(n)] = 1.0
        offset = None
    else:
        Y = np.asarray(sk._y, dtype=np.float64).reshape(n, -1)
        offset = Y.mean(axis=0)
        C = np.vstack([(Y - offset).T, np.ones((1, n))])          # sums of centred targets, then the count
    tmp = SimpleNamespace(input_margin=est.input_margin, input_bounds=getattr(est, "input_bounds", None),
                          clip_inputs=est.clip_inputs, fhe_output="score",
                          approx_tol=1.0, approx_degree=None, max_approx_degree=7)
    prog = build_kernel_program(tmp, np.vstack([Xtr, X]), Xtr, C, np.zeros(len(C)), kernel="ball", gamma=1.0,
                                degree=1, coef0=0.0, task="regression")
    lo, hi = prog.arg_ranges()
    plo, phi = prog._pad_arg_range()
    umax = float(max(hi.max(), phi))
    R = max(r2, umax - r2, 1e-12) * 1.01
    Xc = prog.box.clip(X) if est.clip_inputs else X
    d = ((Xc[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
    margins = np.abs(r2 - d).ravel() / R
    margins = margins[margins > 0]
    eps = est.sign_eps or (float(np.quantile(margins, est.sign_quantile)) if margins.size else 1e-3)
    eps = float(np.clip(eps, 2.0 ** -16, 0.25))
    n_pad = next_pow2(n)
    tol = 0.2 / n_pad if task == "classification" else min(0.2, est.approx_tol) / n_pad
    prog.approx = {"sign": SignApprox.design(eps, tol=tol), "R": R, "r2": r2}
    outlier = None
    if task == "classification" and getattr(sk, "outlier_label_", None) is not None:
        lab = np.atleast_1d(sk.outlier_label_)[0]
        hits = np.flatnonzero(np.asarray(sk.classes_) == lab)
        outlier = int(hits[0]) if hits.size else -1    # -1: label outside classes_, set by predict
    return PostProgram(prog, _RadiusPost(task, len(C), offset, outlier))


class RadiusNeighborsClassifier(CKKSClassifierMixin, BaseCKKSEstimator):
    """Neighbours within a fixed radius (uniform weights, euclidean metric). The indicator of each
    training point is a composite sign on the exact squared distance; the client takes the majority."""

    sklearn_model_class = sk_nb.RadiusNeighborsClassifier
    _extra_params = {"fhe_output": "votes", "sign_quantile": 1e-3, "sign_eps": None}

    def _make_program(self, X):
        return _radius_program(self, X, "classification")

    def predict(self, X, fhe="disable"):
        if FheMode.validate(fhe) == FheMode.DISABLE:
            return super().predict(X, fhe)
        self.check_model_is_fitted()
        idx = np.asarray(self.program_.postprocess_predict(self._raw_predict(X, fhe)))
        y = np.asarray(self.classes_)[np.maximum(idx, 0)].copy()
        if (idx < 0).any():                      # outlier label outside the classes (scikit-learn returns it)
            y[idx < 0] = np.atleast_1d(self.sklearn_model.outlier_label_)[0]
        return y


class RadiusNeighborsRegressor(CKKSRegressorMixin, BaseCKKSEstimator):
    """Mean target of the training points within the radius; the client divides the encrypted sum by
    the encrypted count (nan when no point is within the radius, as scikit-learn)."""

    sklearn_model_class = sk_nb.RadiusNeighborsRegressor
    _extra_params = {"fhe_output": "prediction", "approx_tol": 1e-3, "sign_quantile": 1e-3, "sign_eps": None}

    def _make_program(self, X):
        return _radius_program(self, X, "regression")
