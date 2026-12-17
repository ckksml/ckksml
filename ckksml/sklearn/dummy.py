"""Baseline estimators (``sklearn.dummy``) with encrypted inference.

Their prediction does not depend on the input. The server returns it as a ciphertext derived from the
encrypted input (0 * x + constant), so a request looks the same as for any other model. Random
strategies ("stratified", "uniform") draw at prediction time and are not supported.
"""

import numpy as np
from sklearn import dummy as sk_dummy

from ..base import BaseCKKSEstimator, CKKSClassifierMixin, CKKSRegressorMixin
from ..programs.core import CKKSProgram, FeatureMajorLayout, InputBox


class ConstantProgram(CKKSProgram):
    def __init__(self, box, clip, values, task):
        super().__init__(box, clip, packing="feature")
        self.values, self.task = np.asarray(values, dtype=np.float64).reshape(-1), task

    def layout(self, slots, n_samples):
        return FeatureMajorLayout(len(self.box.lo), slots, n_samples, fill=self.box.center)

    def forward(self, B, inputs, layout, group):
        return [B.add(B.mul(inputs[0], 0.0), float(v)) for v in self.values]

    def value_bound(self):
        return float(max(super().value_bound(), np.abs(self.values).max(initial=0) * 1.05))

    def client_view(self):
        import copy

        view = copy.copy(self)
        view.values = None
        return view

    def postprocess_predict(self, raw):
        if self.task == "regression":
            return raw.ravel() if raw.shape[1] == 1 else raw
        return np.argmax(raw, axis=1)

    def postprocess_proba(self, raw):
        return np.clip(raw, 0, 1)

    def postprocess_decision(self, raw):
        raise ValueError("dummy estimators have no decision_function")

    def describe(self):
        return {"model": "constant", "outputs": len(self.values)}


class DummyRegressor(CKKSRegressorMixin, BaseCKKSEstimator):
    sklearn_model_class = sk_dummy.DummyRegressor
    _extra_params = {"fhe_output": "prediction"}

    def _make_program(self, X):
        sk = self.sklearn_model_
        box = InputBox(X, self.input_margin, getattr(self, "input_bounds", None))
        return ConstantProgram(box, self.clip_inputs, np.ravel(sk.constant_), "regression")


class DummyClassifier(CKKSClassifierMixin, BaseCKKSEstimator):
    """Strategies "prior", "most_frequent" and "constant" (the encrypted output is the constant
    probability vector of scikit-learn's predict_proba)."""

    sklearn_model_class = sk_dummy.DummyClassifier
    _extra_params = {"fhe_output": "score"}

    def _make_program(self, X):
        sk = self.sklearn_model_
        if sk.strategy in ("stratified", "uniform"):
            raise ValueError(f"strategy={sk.strategy!r} is random at prediction time and is not supported")
        if getattr(sk, "n_outputs_", 1) != 1:
            raise ValueError("multi-output DummyClassifier is not supported")
        proba = np.asarray(sk.predict_proba(X[:1]), dtype=np.float64)[0]
        box = InputBox(X, self.input_margin, getattr(self, "input_bounds", None))
        return ConstantProgram(box, self.clip_inputs, proba, "classification")
