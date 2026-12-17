"""Isotonic regression (``sklearn.isotonic``) with encrypted inference.

The fitted function is the piecewise-linear interpolation of (X_thresholds_, y_thresholds_) on one
input feature. It is replaced by a Chebyshev interpolant on the calibration interval (inputs are
clipped to it). The function is continuous but has kinks, so the interpolation error decreases only
as 1 / degree: ``describe()`` reports the maximum error of the chosen degree.
"""

import numpy as np
from sklearn import isotonic as sk_iso

from ..base import BaseCKKSEstimator, CKKSRegressorMixin
from ..ckks.approx import ChebyshevApprox
from ..common.fhe_mode import FheMode
from ..programs.core import CKKSProgram, FeatureMajorLayout, InputBox


class _Interp:
    def __init__(self, xp, fp):
        self.xp, self.fp = np.asarray(xp, dtype=np.float64), np.asarray(fp, dtype=np.float64)

    def __call__(self, x):
        return np.interp(x, self.xp, self.fp)


class IsotonicProgram(CKKSProgram):
    def __init__(self, box, clip, approx: ChebyshevApprox):
        super().__init__(box, clip, packing="feature")
        self.approx = approx

    def layout(self, slots, n_samples):
        return FeatureMajorLayout(1, slots, n_samples, fill=self.box.center)

    def forward(self, B, inputs, layout, group):
        return [B.cheb(inputs[0], self.approx)]

    def value_bound(self):
        grid = self.approx(np.linspace(self.approx.lo, self.approx.hi, 4001))
        return float(max(super().value_bound(), np.abs(grid).max() * 1.05))

    def client_view(self):
        import copy

        view = copy.copy(self)
        view.approx = None
        return view

    def postprocess_predict(self, raw):
        return raw.ravel()

    def postprocess_proba(self, raw):
        raise ValueError("regressors have no predict_proba")

    def postprocess_decision(self, raw):
        raise ValueError("regressors have no decision_function")

    def describe(self):
        a = self.approx
        return {"model": "isotonic", "degree": a.degree, "interval": [a.lo, a.hi], "max_error": a.max_error}


class IsotonicRegression(CKKSRegressorMixin, BaseCKKSEstimator):
    """Isotonic regression on one feature. FHE: a Chebyshev interpolant of the fitted piecewise-linear
    function on the calibration interval (error reported by ``fhe_circuit_.describe()``)."""

    sklearn_model_class = sk_iso.IsotonicRegression
    _allow_1d = True   # scikit-learn accepts X of shape (n,) for this model
    _extra_params = {"fhe_output": "prediction", "approx_tol": 1e-2, "approx_degree": None, "max_approx_degree": 1007}

    def _make_program(self, X):
        sk = self.sklearn_model_
        X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
        if X.shape[1] != 1:
            raise ValueError("IsotonicRegression takes one feature")
        box = InputBox(X, self.input_margin, getattr(self, "input_bounds", None))
        lo, hi = float(box.lo[0]), float(box.hi[0])
        if not hi > lo:
            hi = lo + 1e-6
        f = _Interp(sk.X_thresholds_, sk.y_thresholds_)
        span = max(float(np.ptp(sk.y_thresholds_)), 1e-12)
        approx = ChebyshevApprox.fit("isotonic", lo, hi, degree=self.approx_degree, tol=self.approx_tol * span,
                                     max_degree=self.max_approx_degree, func=f)
        return IsotonicProgram(box, self.clip_inputs, approx)

    def predict(self, X, fhe="disable"):
        """``out_of_bounds`` is applied by the client, which holds its own inputs: 'nan' gives nan and
        'raise' raises outside [X_min_, X_max_], as scikit-learn; 'clip' extends the end values."""
        if FheMode.validate(fhe) == FheMode.DISABLE:
            return super().predict(X, fhe)
        sk = self.sklearn_model_
        x = np.asarray(X, dtype=np.float64).reshape(-1)
        outside = (x < sk.X_min_) | (x > sk.X_max_)
        if sk.out_of_bounds == "raise" and outside.any():
            raise ValueError("A value in x_new is outside the interpolation range (out_of_bounds='raise')")
        y = np.asarray(super().predict(np.asarray(X, dtype=np.float64).reshape(-1, 1), fhe), dtype=np.float64)
        if sk.out_of_bounds == "nan":
            y[outside] = np.nan
        return y
