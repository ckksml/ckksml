"""Outlier detection and density estimation with encrypted inference.

* IsolationForest: tree program whose leaf value is the path length; the sum over trees is the depth used
  by scikit-learn (exact); the client applies -2^(-depth / (n_trees c(max_samples))) and the offset.
* OneClassSVM: kernel decision function (``_kernel``); SGDOneClassSVM: linear decision function.
* EllipticEnvelope: minus the Mahalanobis distance, a sum of squares (``_quadratic``), exact.
* GaussianMixture, BayesianGaussianMixture: the weighted log-probability of each component is a quadratic
  form plus a constant (measured on calibration data); the client takes the argmax, the softmax
  (predict_proba) or the log-sum-exp (score_samples).
* KernelDensity: gaussian kernel = RBF kernel expansion over the training points; tophat kernel = count of
  training points in the ball (composite sign); the client takes the logarithm.

Predictions follow scikit-learn: +1 for inliers, -1 for outliers.
LocalOutlierFactor is not supported: its score needs the k nearest neighbours of the sample and of each of
them (reachability distances, a maximum and ratios of means), which has no practical polynomial form.
"""

from types import SimpleNamespace

import numpy as np
from scipy.special import gammaln, logsumexp
from sklearn import covariance as sk_cov
from sklearn import ensemble as sk_ens
from sklearn import linear_model as sk_lm
from sklearn import mixture as sk_mix
from sklearn import neighbors as sk_nb
from sklearn import svm as sk_svm

from ..base import BaseCKKSEstimator
from ..common.fhe_mode import FheMode
from ..common.utils import to_numpy_2d
from ..programs.core import InputBox
from ..programs.kernel import build_kernel_program
from ..programs.linear import build_linear_program
from ..programs.quadratic import QuadraticProgram
from ..programs.trees import extract_isolation_forest
from .meta import PostProgram, _Post
from .svm import KERNEL_EXTRA
from .tree import TREE_EXTRA, _TreeBase


class _UnsupervisedMixin:
    def fit(self, X, y=None, **fit_params):
        X = to_numpy_2d(X)
        self.sklearn_model_ = self.sklearn_model_class(**self.get_sklearn_params())
        self.sklearn_model_.fit(X, **fit_params)
        self._on_fitted(X)
        return self

    def _run(self, X, fhe, what):
        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return getattr(self.sklearn_model_, what)(to_numpy_2d(X))
        raw = self._raw_predict(X, fhe)
        return getattr(self.program_.post, what)(self.program_.inner, raw)


class _OutlierPost(_Post):
    """decision = score - offset; predict = +1 / -1 (``strict``: outlier iff decision < 0 or <= 0)."""

    def __init__(self, offset, inlier_if_zero=True):
        self.offset, self.inlier_if_zero = float(offset), inlier_if_zero

    def score_samples(self, inner, raw):
        return np.ravel(inner.postprocess_decision(raw)) if hasattr(inner, "postprocess_decision") else raw.ravel()

    def decision_function(self, inner, raw):
        return self.score_samples(inner, raw) - self.offset

    def predict(self, inner, raw):
        d = self.decision_function(inner, raw)
        inlier = d >= 0 if self.inlier_if_zero else d > 0
        return np.where(inlier, 1, -1)

    def decision(self, inner, raw):
        return self.decision_function(inner, raw)


class _Outlier(_UnsupervisedMixin, BaseCKKSEstimator):
    def predict(self, X, fhe="disable"):
        return self._run(X, fhe, "predict")

    def decision_function(self, X, fhe="disable"):
        return self._run(X, fhe, "decision_function")

    def score_samples(self, X, fhe="disable"):
        return self._run(X, fhe, "score_samples")

    def fit_predict(self, X, y=None):
        return self.fit(X).sklearn_model_.predict(to_numpy_2d(X))


# ---------------------------------------------------------------------------------- IsolationForest
class _IsoPost(_OutlierPost):
    def __init__(self, denominator, offset):
        super().__init__(offset)
        self.denominator = denominator

    def score_samples(self, inner, raw):
        depth = np.ravel(inner.postprocess_predict(raw))
        return -(2.0 ** (-depth / self.denominator)) if self.denominator else -0.5 * np.ones_like(depth)


class IsolationForest(_Outlier, _TreeBase):
    """Isolation forest on quantized inputs (``n_bits``): the depths are computed exactly by the tree program."""

    sklearn_model_class = sk_ens.IsolationForest
    _extra_params = {**TREE_EXTRA, "n_estimators": 20}
    _task = "regression"

    def fit(self, X, y=None, **fit_params):
        return _TreeBase.fit(self, X, None, **fit_params)

    def _extract(self, X):
        return extract_isolation_forest(self.sklearn_model_)

    def _make_program(self, X):
        prog = _TreeBase._make_program(self, X)
        args = prog.spec.post_args
        return PostProgram(prog, _IsoPost(args["denominator"], args["offset"]))


# ---------------------------------------------------------------------------------- one-class SVMs
class _ScorePost(_OutlierPost):
    """score_samples = raw + offset (the encrypted program computes the decision function)."""

    def score_samples(self, inner, raw):
        return raw.ravel() + self.offset

    def predict(self, inner, raw):
        d = raw.ravel()
        return np.where(d >= 0 if self.inlier_if_zero else d > 0, 1, -1)

    def decision_function(self, inner, raw):
        return raw.ravel()


class OneClassSVM(_Outlier):
    sklearn_model_class = sk_svm.OneClassSVM
    _extra_params = {k: v for k, v in KERNEL_EXTRA.items() if not k.startswith("sign")}

    def _make_program(self, X):
        sk = self.sklearn_model_
        prog = build_kernel_program(self, X, sk.support_vectors_, sk.dual_coef_, sk.intercept_, kernel=sk.kernel,
                                    gamma=float(sk._gamma), degree=int(sk.degree), coef0=float(sk.coef0),
                                    task="regression")
        return PostProgram(prog, _ScorePost(float(np.ravel(sk.offset_)[0]), inlier_if_zero=False))


class SGDOneClassSVM(_Outlier):
    sklearn_model_class = sk_lm.SGDOneClassSVM
    _extra_params = {"fhe_output": "score"}

    def _make_program(self, X):
        sk = self.sklearn_model_
        off = float(np.ravel(sk.offset_)[0])
        prog = build_linear_program(self, X, np.asarray(sk.coef_)[None, :], [-off], task="regression", output="score")
        return PostProgram(prog, _ScorePost(off, inlier_if_zero=True))


# ---------------------------------------------------------------------------------- EllipticEnvelope
class _QuadScorePost(_OutlierPost):
    def score_samples(self, inner, raw):
        return raw[:, 0]


class EllipticEnvelope(_Outlier):
    """score_samples = -(x - mu)^T P (x - mu), with P = V diag(l) V^T: -sum_r l_r (v_r.x - v_r.mu)^2."""

    sklearn_model_class = sk_cov.EllipticEnvelope
    _extra_params = {"fhe_output": "score"}

    def _make_program(self, X):
        sk = self.sklearn_model_
        lam, V = np.linalg.eigh(sk.precision_)
        lam = np.clip(lam, 0.0, None)
        U = V.T
        box = InputBox(X, self.input_margin, getattr(self, "input_bounds", None))
        prog = QuadraticProgram(box, self.clip_inputs, U, -U @ sk.location_, -lam[None, :],
                                np.zeros((1, X.shape[1])), np.zeros(1))
        return PostProgram(prog, _QuadScorePost(sk.offset_))

    def mahalanobis(self, X, fhe="disable"):
        return -self.score_samples(X, fhe=fhe)


# ---------------------------------------------------------------------------------- Gaussian mixtures
class _MixturePost(_Post):
    def predict(self, inner, raw):
        return np.argmax(raw, axis=1)

    def proba(self, inner, raw):
        return np.exp(raw - logsumexp(raw, axis=1, keepdims=True))

    def predict_proba(self, inner, raw):
        return self.proba(inner, raw)

    def score_samples(self, inner, raw):
        return logsumexp(raw, axis=1)


def _component_forms(sk, d):
    """Rows u, offsets v and owner component of the quadratic forms ||(x - mu_k) P_k||^2."""
    U, V, owner = [], [], []
    P, ct = sk.precisions_cholesky_, sk.covariance_type
    for k, mu in enumerate(sk.means_):
        if ct == "full":
            M = P[k]
        elif ct == "tied":
            M = P
        elif ct == "diag":
            M = np.diag(P[k])
        else:                       # spherical
            M = P[k] * np.eye(d)
        for j in range(M.shape[1]):
            U.append(M[:, j])
            V.append(-float(mu @ M[:, j]))
            owner.append(k)
    return np.array(U), np.array(V), np.array(owner)


class _MixtureBase(_UnsupervisedMixin, BaseCKKSEstimator):
    _extra_params = {"fhe_output": "score"}

    def _make_program(self, X):
        sk = self.sklearn_model_
        d, K = X.shape[1], len(sk.means_)
        U, V, owner = _component_forms(sk, d)
        A = np.zeros((K, len(U)))
        A[owner, np.arange(len(U))] = -0.5
        box = InputBox(X, self.input_margin, getattr(self, "input_bounds", None))
        Xc = box.with_center(box.clip(X) if self.clip_inputs else X)
        quad = ((Xc @ U.T + V) ** 2) @ A.T
        diff = sk._estimate_weighted_log_prob(Xc) - quad          # constant per component
        spread = np.abs(diff - diff.mean(axis=0)).max()
        if spread > 1e-6 * max(1.0, float(np.abs(diff).max())):
            raise RuntimeError("mixture: the log-probabilities are not quadratic forms plus constants")
        c = diff.mean(axis=0)
        prog = QuadraticProgram(box, self.clip_inputs, U, V, A, np.zeros((K, d)), c)
        return PostProgram(prog, _MixturePost())

    def predict(self, X, fhe="disable"):
        return self._run(X, fhe, "predict")

    def predict_proba(self, X, fhe="disable"):
        return self._run(X, fhe, "predict_proba")

    def score_samples(self, X, fhe="disable"):
        return self._run(X, fhe, "score_samples")

    def score(self, X, y=None, fhe="disable"):
        return float(np.mean(self.score_samples(X, fhe=fhe)))


class GaussianMixture(_MixtureBase):
    sklearn_model_class = sk_mix.GaussianMixture


class BayesianGaussianMixture(_MixtureBase):
    sklearn_model_class = sk_mix.BayesianGaussianMixture


# ---------------------------------------------------------------------------------- KernelDensity
class _DensityPost(_Post):
    def __init__(self, log_norm, floor, count=False):
        self.log_norm, self.floor, self.count = log_norm, floor, count

    def score_samples(self, inner, raw):
        if self.count:                       # tophat: integer count in the ball; empty ball -> -inf
            v = np.round(raw[:, 0])
            with np.errstate(divide="ignore"):
                return np.where(v > 0, np.log(np.maximum(v, 1.0)) + self.log_norm, -np.inf)
        return np.log(np.maximum(raw[:, 0], self.floor)) + self.log_norm

    def predict(self, inner, raw):
        return self.score_samples(inner, raw)


class KernelDensity(_UnsupervisedMixin, BaseCKKSEstimator):
    """Kernel density estimate. FHE: the kernel sum (gaussian: RBF expansion; tophat: ball count); the client
    takes the logarithm. With the gaussian kernel the sum is approximated to ``approx_tol`` in absolute value,
    so densities far below approx_tol / n are not resolved."""

    sklearn_model_class = sk_nb.KernelDensity
    _extra_params = {"approx_tol": 1e-6, "approx_degree": None, "max_approx_degree": 1007,
                     "sign_quantile": 1e-3, "sign_eps": None}

    def _make_program(self, X):
        sk = self.sklearn_model_
        if sk.metric not in ("euclidean",):
            raise ValueError("KernelDensity: only metric='euclidean' is supported in FHE")
        data = np.asarray(sk.tree_.data, dtype=np.float64)
        w = np.asarray(sk.tree_.sample_weight, dtype=np.float64) if sk.tree_.sample_weight is not None \
            else np.ones(len(data))
        n, d, h = w.sum(), data.shape[1], float(sk.bandwidth_)
        if sk.kernel == "gaussian":
            log_norm = -0.5 * d * np.log(2 * np.pi) - d * np.log(h) - np.log(n)
            est = SimpleNamespace(input_margin=self.input_margin, input_bounds=getattr(self, "input_bounds", None),
                                  clip_inputs=self.clip_inputs, fhe_output="score",
                                  approx_tol=self.approx_tol, approx_degree=self.approx_degree,
                                  max_approx_degree=self.max_approx_degree)
            prog = build_kernel_program(est, np.vstack([data, X]), data, w[None, :], np.zeros(1), kernel="rbf",
                                        gamma=0.5 / h ** 2, degree=1, coef0=0.0, task="regression")
            return PostProgram(prog, _DensityPost(log_norm, 1e-300))
        if sk.kernel == "tophat":
            from .neighbors import _radius_program

            log_vol = 0.5 * d * np.log(np.pi) - gammaln(0.5 * d + 1) + d * np.log(h)
            stub = SimpleNamespace(sklearn_model_=SimpleNamespace(weights="uniform", metric="euclidean", p=2,
                                                                  _fit_X=data, _y=w, radius=h),
                                   input_margin=self.input_margin, input_bounds=getattr(self, "input_bounds", None),
                                   clip_inputs=self.clip_inputs,
                                   sign_eps=self.sign_eps, sign_quantile=self.sign_quantile, approx_tol=1e-3)
            prog = _radius_program(stub, X, "regression")       # outputs: sum of (w - mean w), count
            inner = prog.inner
            post = _DensityPost(-log_vol - np.log(n), 1e-300, count=True)
            return PostProgram(inner, _TophatSum(post, float(np.mean(w))))
        raise ValueError(f"KernelDensity(kernel={sk.kernel!r}) is not supported in FHE (gaussian or tophat)")

    def score_samples(self, X, fhe="disable"):
        return self._run(X, fhe, "score_samples")

    def score(self, X, y=None, fhe="disable"):
        return float(np.sum(self.score_samples(X, fhe=fhe)))


class _TophatSum(_Post):
    """Ball count weighted by the sample weights: sum (w - mean) + mean * count."""

    def __init__(self, density_post, w_mean):
        self.density_post, self.w_mean = density_post, w_mean

    def score_samples(self, inner, raw):
        s = raw[:, 0] + self.w_mean * np.round(raw[:, -1])
        return self.density_post.score_samples(inner, s[:, None])

    def predict(self, inner, raw):
        return self.score_samples(inner, raw)
