"""Runs encrypted predictions on the three CKKS backends of an installed ckksml[all-backends]."""

import numpy as np
from sklearn.datasets import load_breast_cancer

from ckksml import CKKSParams
from ckksml.ckks import available_backends, default_backend
from ckksml.sklearn import LogisticRegression, RandomForestClassifier

print("installed:", available_backends())
assert default_backend() == "openfhe", default_backend()

X, y = load_breast_cancer(return_X_y=True)
for backend in ("openfhe", "lattigo", "seal"):
    params = CKKSParams(backend=backend)
    for model in (LogisticRegression(max_iter=5000, ckks_params=params),
                  RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0, ckks_params=params)):
        model.fit(X, y).compile(X)
        encrypted = model.predict_proba(X[:16], fhe="execute")
        error = float(np.abs(encrypted - model.predict_proba(X[:16], fhe="simulate")).max())
        print(f"{backend:8} {type(model).__name__:24} max |execute - simulate| = {error:.1e}")
        assert error < 1e-3, error
