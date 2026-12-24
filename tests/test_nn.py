"""Neural networks: Chebyshev activations (per-neuron calibration) and exact polynomial activations."""

import numpy as np
import pytest
from conftest import FAST
from torch import nn

import ckksml.torch as ct
from ckksml.ckks import default_backend
from ckksml.torch import Poly2, Square

# encrypted labels (sign comparisons after the network) need more levels than the SEAL backend allows
too_deep_for_seal = pytest.mark.skipif(default_backend() == "seal", reason="deeper than the SEAL backend allows")


def _agree(a, b):
    return float(np.mean(np.asarray(a) == np.asarray(b)))


COMMON = dict(module__n_layers=2, module__n_hidden_neurons_multiplier=0.5, max_epochs=40, lr=0.01, random_state=0,
              ckks_params=FAST)


@pytest.mark.parametrize("act", [nn.ReLU, nn.Tanh, nn.Sigmoid, nn.GELU, Square, Poly2])
def test_classifier_activations(act, binary_data):
    Xtr, Xte, ytr, _ = binary_data
    m = ct.NeuralNetClassifier(module__activation_function=act, **COMMON).fit(Xtr, ytr)
    m.compile(Xtr)
    sim = m.predict_proba(Xte, fhe="simulate")
    ref = m.sklearn_model_.predict_proba(m.program_.preprocess(Xte))
    exact = act in (Square, Poly2)
    assert np.abs(sim - ref).max() < (1e-5 if exact else 0.05)
    assert _agree(m.predict(Xte, fhe="simulate"), m.predict(Xte)) >= (1.0 if exact else 0.97)
    exe = m.predict_proba(Xte[:20], fhe="execute")
    assert np.abs(exe - sim[:20]).max() < 1e-3
    d = m.fhe_circuit_.describe()
    if exact:  # polynomial activations: wsum + square = 2 levels per hidden layer, + 1 output layer
        assert d["program_depth"] == 3


def test_poly2_is_cheaper_than_relu(binary_data):
    Xtr, _, ytr, _ = binary_data
    kw = dict(COMMON, module__n_layers=3)
    relu = ct.NeuralNetClassifier(module__activation_function=nn.ReLU, **kw).fit(Xtr, ytr)
    poly = ct.NeuralNetClassifier(module__activation_function=Poly2, **kw).fit(Xtr, ytr)
    d_relu = relu.compile(Xtr).fhe_circuit_.describe()["program_depth"]
    d_poly = poly.compile(Xtr).fhe_circuit_.describe()["program_depth"]
    assert d_poly == 5 and d_relu >= 13


@pytest.mark.parametrize("output", ["proba", pytest.param("label", marks=too_deep_for_seal)])
def test_classifier_encrypted_outputs(output, multiclass_data):
    Xtr, Xte, ytr, _ = multiclass_data
    m = ct.NeuralNetClassifier(module__activation_function=Poly2, fhe_output=output, **COMMON).fit(Xtr, ytr)
    m.compile(Xtr)
    sim = m.predict(Xte, fhe="simulate")
    assert _agree(sim, m.predict(Xte)) >= 0.95
    assert _agree(m.predict(Xte[:15], fhe="execute"), sim[:15]) == 1.0


@too_deep_for_seal
def test_binary_label_and_proba(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    for output in ("proba", "label"):
        m = ct.NeuralNetClassifier(module__activation_function=nn.ReLU, fhe_output=output, **COMMON).fit(Xtr, ytr)
        m.compile(Xtr)
        sim = m.predict(Xte, fhe="simulate")
        assert _agree(sim, m.predict(Xte)) >= 0.96
        assert _agree(m.predict(Xte[:15], fhe="execute"), sim[:15]) == 1.0


def test_regressor(regression_data):
    Xtr, Xte, ytr, _ = regression_data
    y_scale = ytr.std()
    m = ct.NeuralNetRegressor(module__activation_function=nn.ReLU, **dict(COMMON, max_epochs=150)).fit(Xtr, ytr / y_scale)
    m.compile(Xtr)
    sim = m.predict(Xte, fhe="simulate")
    ref = m.sklearn_model_.predict(m.program_.preprocess(Xte))
    assert np.abs(sim - ref).max() < 0.05 * np.abs(ref).max()
    exe = m.predict(Xte[:10], fhe="execute")
    np.testing.assert_allclose(exe, sim[:10], atol=1e-3)


def test_params_api():
    from sklearn.base import clone

    m = ct.NeuralNetClassifier(module__n_layers=4, lr=0.05)
    assert m.get_params()["module__n_layers"] == 4
    c = clone(m)
    assert c.module__n_layers == 4 and c.lr == 0.05
    m.set_params(module__n_layers=2)
    assert m.module__n_layers == 2


def test_unseen_inputs_stay_in_range(binary_data):
    """Regression test: with data-calibrated hidden ranges, a test sample whose pre-activation fell
    outside the training range made a Chebyshev series diverge and decryption fail. With interval
    bound propagation (range_mode='box', the default) every clipped input is inside every interval."""
    Xtr, Xte, ytr, _ = binary_data
    m = ct.NeuralNetClassifier(module__activation_function=nn.ReLU, **COMMON).fit(Xtr, ytr)
    m.compile(Xtr)
    Z = m.program_.preprocess(Xte) @ m.program_.hidden[0]["W"].T + m.program_.hidden[0]["b"]
    for j, a in enumerate(m.program_.hidden[0]["approx"]):
        assert a.lo <= Z[:, j].min() and Z[:, j].max() <= a.hi
    exe = m.predict_proba(Xte, fhe="execute")
    assert np.abs(exe - m.predict_proba(Xte, fhe="simulate")).max() < 1e-3
