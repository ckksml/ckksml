"""Gaussian process regression (``sklearn.gaussian_process``): the predictive mean, with encrypted inference.

    mean(x) = y_std * sum_i alpha_i k(x, x_i) + y_mean           (x_i: training points)

is a kernel expansion over the training points, evaluated by the kernel program (``_kernel``).
Supported fitted kernels (``kernel_``), built from

  RBF (isotropic or one length scale per feature), DotProduct, ConstantKernel (as a factor or a
  summand) and WhiteKernel (zero between distinct points, so it does not enter the mean).

The predictive standard deviation (``return_std``) and covariance are not computed in FHE.
"""

import numpy as np
from sklearn import gaussian_process as sk_gp
from sklearn.gaussian_process import kernels as K

from ..base import BaseCKKSEstimator, CKKSClassifierMixin, CKKSRegressorMixin
from ..programs.kernel import build_kernel_program
from .svm import KERNEL_EXTRA


def _is_white(k):
    """WhiteKernel or constant * WhiteKernel: zero between distinct points, so absent from the mean."""
    if isinstance(k, K.WhiteKernel):
        return True
    if isinstance(k, K.Product):
        return ((_is_white(k.k1) and isinstance(k.k2, K.ConstantKernel))
                or (_is_white(k.k2) and isinstance(k.k1, K.ConstantKernel)))
    return False


def _decompose(kernel):
    """kernel = scale * base + offset (+ white noise). Returns (scale, offset, base)."""
    if isinstance(kernel, K.Sum):
        parts = [kernel.k1, kernel.k2]
        parts = [p for p in parts if not _is_white(p)]
        if len(parts) == 1:
            return _decompose(parts[0])
        consts = [p for p in parts if isinstance(p, K.ConstantKernel)]
        others = [p for p in parts if not isinstance(p, K.ConstantKernel)]
        if len(consts) == 1 and len(others) == 1:
            scale, offset, base = _decompose(others[0])
            return scale, offset + float(consts[0].constant_value), base
        raise ValueError(f"unsupported kernel {kernel}")
    if isinstance(kernel, K.Product):
        a, b = kernel.k1, kernel.k2
        if isinstance(a, K.ConstantKernel) and not isinstance(b, K.ConstantKernel):
            scale, offset, base = _decompose(b)
            c = float(a.constant_value)
            return c * scale, c * offset, base
        if isinstance(b, K.ConstantKernel) and not isinstance(a, K.ConstantKernel):
            return _decompose(K.Product(b, a))
        raise ValueError(f"unsupported kernel {kernel}")
    if isinstance(kernel, (K.RBF, K.DotProduct)):
        return 1.0, 0.0, kernel
    raise ValueError(f"kernel {kernel} is not supported in FHE (supported: RBF, DotProduct, ConstantKernel, "
                     "WhiteKernel, and their sums and products)")


class GaussianProcessRegressor(CKKSRegressorMixin, BaseCKKSEstimator):
    """Gaussian process regression. FHE: the predictive mean (RBF kernels approximated on guaranteed
    intervals, DotProduct exact)."""

    sklearn_model_class = sk_gp.GaussianProcessRegressor
    _extra_params = {k: v for k, v in KERNEL_EXTRA.items() if not k.startswith("sign")}

    def _make_program(self, X):
        sk = self.sklearn_model_
        scale, offset, base = _decompose(sk.kernel_)
        Xtr = np.asarray(sk.X_train_, dtype=np.float64)
        alpha = np.asarray(sk.alpha_, dtype=np.float64).reshape(len(Xtr), -1).T          # (n_targets, n)
        std = np.atleast_1d(np.asarray(sk._y_train_std, dtype=np.float64)).reshape(-1)
        mean = np.atleast_1d(np.asarray(sk._y_train_mean, dtype=np.float64)).reshape(-1)
        if len(std) == 1 and alpha.shape[0] > 1:
            std, mean = np.repeat(std, alpha.shape[0]), np.repeat(mean, alpha.shape[0])
        C = std[:, None] * scale * alpha
        b = std * offset * alpha.sum(axis=1) + mean
        if isinstance(base, K.DotProduct):          # k = sigma0^2 + x.s : linear, exact
            b = b + std * scale * float(base.sigma_0) ** 2 * alpha.sum(axis=1)
            return build_kernel_program(self, X, Xtr, C, b, kernel="linear", gamma=1.0, degree=1, coef0=0.0,
                                        task="regression")
        ls = np.atleast_1d(np.asarray(base.length_scale, dtype=np.float64))
        if ls.size == 1:                            # exp(-||x - s||^2 / (2 l^2))
            return build_kernel_program(self, X, Xtr, C, b, kernel="rbf", gamma=0.5 / float(ls[0]) ** 2,
                                        degree=1, coef0=0.0, task="regression")
        prog = build_kernel_program(self, X, Xtr, C, b, kernel="rbf", gamma=0.5, degree=1, coef0=0.0,
                                    task="regression", feature_weights=1.0 / ls ** 2)
        if prog.value_bound() > 1e9:
            raise ValueError(f"the fitted length scales (smallest {ls.min():.3g}) make the scaled squared distance "
                             f"reach {prog.value_bound():.3g} over the input box, too large for CKKS; bound them with "
                             "RBF(length_scale_bounds=(lower, upper)) or standardize the inputs")
        return prog

    def predict(self, X, fhe="disable", return_std=False, return_cov=False):
        if fhe == "disable":
            return self.sklearn_model_.predict(X, return_std=return_std, return_cov=return_cov)
        if return_std or return_cov:
            raise ValueError("return_std / return_cov are not available for encrypted inference")
        return super().predict(X, fhe=fhe)


class GaussianProcessClassifier(CKKSClassifierMixin, BaseCKKSEstimator):
    """Binary Gaussian process classification (Laplace approximation). FHE: the latent mean
    f(x) = sum_i (y_i - pi_i) k(x, x_i); the class is the sign of f, as in scikit-learn's predict.
    ``predict_proba`` also needs the latent variance and is computed in the clear only."""

    _own_methods = ("decision_function",)   # the latent mean; scikit-learn has no decision_function here

    sklearn_model_class = sk_gp.GaussianProcessClassifier
    _extra_params = {k: v for k, v in KERNEL_EXTRA.items() if not k.startswith("sign")}

    def _make_program(self, X):
        sk = self.sklearn_model_
        if self.fhe_output != "score":
            raise ValueError("GaussianProcessClassifier supports fhe_output='score' (the latent mean; the class "
                             "is its sign, taken by the client)")
        if len(sk.classes_) != 2:
            raise ValueError("GaussianProcessClassifier: only binary classification is supported in FHE "
                             "(the multiclass prediction combines predicted probabilities, which need the variance)")
        g = sk.base_estimator_
        scale, offset, base = _decompose(g.kernel_)
        Xtr = np.asarray(g.X_train_, dtype=np.float64)
        coef = np.asarray(g.y_train_ - g.pi_, dtype=np.float64)[None, :]
        C, b = scale * coef, np.array([offset * coef.sum()])
        if isinstance(base, K.DotProduct):
            b = b + scale * float(base.sigma_0) ** 2 * coef.sum()
            return build_kernel_program(self, X, Xtr, C, b, kernel="linear", gamma=1.0, degree=1, coef0=0.0,
                                        task="classification")
        ls = np.atleast_1d(np.asarray(base.length_scale, dtype=np.float64))
        if ls.size == 1:
            return build_kernel_program(self, X, Xtr, C, b, kernel="rbf", gamma=0.5 / float(ls[0]) ** 2, degree=1,
                                        coef0=0.0, task="classification")
        return build_kernel_program(self, X, Xtr, C, b, kernel="rbf", gamma=0.5, degree=1, coef0=0.0,
                                    task="classification", feature_weights=1.0 / ls ** 2)

    def decision_function(self, X, fhe="disable"):
        """Latent mean f(x) (scikit-learn has no decision_function for this model; fhe='disable' computes
        it in the clear from the fitted attributes)."""
        if fhe == "disable":
            g = self.sklearn_model_.base_estimator_
            return g.kernel_(g.X_train_, np.asarray(X, dtype=np.float64)).T @ (g.y_train_ - g.pi_)
        return super().decision_function(X, fhe=fhe)

    def predict_proba(self, X, fhe="disable"):
        if fhe != "disable":
            raise ValueError("predict_proba of GaussianProcessClassifier needs the latent variance; it is not "
                             "available for encrypted inference (use predict or decision_function)")
        return super().predict_proba(X, fhe=fhe)
