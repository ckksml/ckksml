"""Encrypted execution with the default 128-bit parameters, one model per program family, against the
simulation and the clear model; deployment round trip. Marked slow: run with ``pytest -m slow``."""

import numpy as np
import pytest

import ckksml.sklearn as cs
from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer

pytestmark = pytest.mark.slow
N = 20   # samples per encrypted request


def _check_secure(model):
    d = model.fhe_circuit_.describe()
    assert d["security_level"] == "128_classic"
    assert d["ring_dim"] >= 1 << 13


@pytest.mark.parametrize("output", ["score", "proba"])
def test_logistic_regression(output, binary_data):
    Xtr, Xte, ytr, _ = binary_data
    m = cs.LogisticRegression(fhe_output=output).fit(Xtr, ytr)
    m.compile(Xtr)
    _check_secure(m)
    exe, sim = m.predict_proba(Xte[:N], fhe="execute"), m.predict_proba(Xte[:N], fhe="simulate")
    assert np.abs(exe - sim).max() < 1e-3
    np.testing.assert_array_equal(m.predict(Xte[:N], fhe="execute"), m.predict(Xte[:N]))


def test_ridge(regression_data):
    Xtr, Xte, ytr, _ = regression_data
    m = cs.Ridge(alpha=1.0).fit(Xtr, ytr)
    m.compile(Xtr)
    _check_secure(m)
    exe, clear = m.predict(Xte[:N], fhe="execute"), m.predict(Xte[:N])
    assert np.abs(exe - clear).max() < 1e-4 * np.abs(clear).max()


def test_decision_tree(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    m = cs.DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, ytr)
    m.compile(Xtr)
    _check_secure(m)
    np.testing.assert_array_equal(m.predict(Xte[:N], fhe="execute"), m.predict(Xte[:N], fhe="simulate"))


def test_xgboost(binary_data):
    pytest.importorskip("xgboost")
    from ckksml.xgboost import XGBClassifier

    Xtr, Xte, ytr, _ = binary_data
    m = XGBClassifier(n_estimators=5, max_depth=2, random_state=0).fit(Xtr, ytr)
    m.compile(Xtr)
    _check_secure(m)
    np.testing.assert_array_equal(m.predict(Xte[:N], fhe="execute"), m.predict(Xte[:N], fhe="simulate"))


def test_neural_network(binary_data):
    pytest.importorskip("torch")
    from ckksml.torch import NeuralNetClassifier, Poly2

    Xtr, Xte, ytr, _ = binary_data
    m = NeuralNetClassifier(module__n_layers=2, module__n_hidden_neurons_multiplier=0.3,
                            module__activation_function=Poly2, max_epochs=20, random_state=0).fit(Xtr, ytr)
    m.compile(Xtr)
    _check_secure(m)
    exe, sim = m.predict_proba(Xte[:N], fhe="execute"), m.predict_proba(Xte[:N], fhe="simulate")
    assert np.abs(exe - sim).max() < 1e-3


def test_deployment(binary_data, tmp_path):
    Xtr, Xte, ytr, _ = binary_data
    m = cs.LogisticRegression(fhe_output="proba").fit(Xtr, ytr)
    m.compile(Xtr)
    FHEModelDev(tmp_path / "dep", m).save()
    client = FHEModelClient(tmp_path / "dep", key_dir=tmp_path / "keys")
    server = FHEModelServer(tmp_path / "dep")
    out = server.run(client.encrypt_serialize(Xte[:N]), client.get_serialized_evaluation_keys())
    np.testing.assert_allclose(client.predict_proba(out), m.predict_proba(Xte[:N], fhe="simulate"), atol=1e-3)
