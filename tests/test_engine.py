"""Linear models on the experimental ckksml-engine backend."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris
from sklearn.preprocessing import StandardScaler

import ckksml.sklearn as cs
from ckksml import CKKSParams
from ckksml.ckks.libraries import PREFERENCE, available_backends
from ckksml.deployment import FHEModelDev

pytest.importorskip("ckksml_engine")
ENGINE = CKKSParams(backend="ckksml-engine")


def _data(load):
    X, y = load(return_X_y=True)
    return StandardScaler().fit_transform(X), y


@pytest.mark.parametrize("model, load", [
    (cs.LogisticRegression, load_breast_cancer), (cs.LogisticRegression, load_iris),
    (cs.LogisticRegression, load_digits), (cs.LinearSVC, load_breast_cancer), (cs.RidgeClassifier, load_iris),
    (cs.LinearRegression, load_diabetes), (cs.Ridge, load_diabetes), (cs.Lasso, load_diabetes),
    (cs.ElasticNet, load_diabetes)])
def test_encrypted_predictions_match_scikit_learn(model, load):
    X, y = _data(load)
    m = model(ckks_params=ENGINE).fit(X, y).compile(X)
    encrypted, clear = m.predict(X, fhe="execute"), m.predict(X)
    assert encrypted.shape == clear.shape
    if hasattr(m, "classes_"):
        np.testing.assert_array_equal(encrypted, clear)
    else:
        np.testing.assert_allclose(encrypted, clear, rtol=0, atol=m.fhe_circuit_.plan.error)
    assert m.last_run_["mode"] == "execute" and m.last_run_["response_bytes"] > 0


def test_probabilities_and_simulation():
    X, y = _data(load_breast_cancer)
    m = cs.LogisticRegression(ckks_params=ENGINE).fit(X, y).compile(X)
    np.testing.assert_allclose(m.predict_proba(X[:9], fhe="execute"), m.predict_proba(X[:9]), atol=1e-9)
    scores = m.decision_function(X, fhe="execute")
    np.testing.assert_allclose(scores, m.decision_function(X), rtol=0, atol=1e-10)   # as precise as SEAL and Lattigo
    np.testing.assert_allclose(m.predict_proba(X[:9], fhe="simulate"), m.predict_proba(X[:9]), atol=1e-9)
    assert m.fhe_circuit_.describe()["backend"] == "ckksml-engine"


def test_it_is_never_chosen_by_default():
    assert "ckksml-engine" not in PREFERENCE and "ckksml-engine" not in available_backends()


def test_unsupported_uses_say_why(tmp_path):
    X, y = _data(load_breast_cancer)
    with pytest.raises(ValueError, match="only linear models"):
        cs.DecisionTreeClassifier(ckks_params=ENGINE).fit(X, y).compile(X)
    with pytest.raises(ValueError, match="fhe_output='score'"):
        cs.LogisticRegression(fhe_output="label", ckks_params=ENGINE).fit(X, y).compile(X)
    with pytest.raises(ValueError, match="cannot be deployed"):
        FHEModelDev(str(tmp_path), cs.LogisticRegression(ckks_params=ENGINE).fit(X, y).compile(X)).save()
