"""The experimental ckksml-engine backend: its instruction for linear models and its ciphertext operations."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris
from sklearn.preprocessing import StandardScaler

import ckksml.sklearn as cs
from ckksml import CKKSParams, _show_versions
from ckksml.ckks.backend import NumpyBackend
from ckksml.ckks.context import CKKSContext
from ckksml.ckks.libraries import PREFERENCE, available_backends, default_backend
from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer

pytest.importorskip("ckksml_engine")
ENGINE = CKKSParams(backend="ckksml-engine")
FAST = CKKSParams.insecure_test(ring_dim=1 << 12, backend="ckksml-engine").to_dict()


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


def test_it_is_never_chosen_by_default(monkeypatch):
    monkeypatch.delenv("CKKSML_BACKEND", raising=False)
    assert "ckksml-engine" not in PREFERENCE and "ckksml-engine" in available_backends()
    assert default_backend() != "ckksml-engine" or len(available_backends()) == 1


@pytest.mark.parametrize("model", [cs.LogisticRegression(), cs.DecisionTreeClassifier(max_depth=2, random_state=0)])
def test_client_and_server_exchange_bytes(model, tmp_path):
    """The linear instruction and the ciphertext operations, deployed."""
    X, y = _data(load_iris)
    params = ENGINE if isinstance(model, cs.LogisticRegression) else FAST
    m = model.set_params(ckks_params=params).fit(X, y).compile(X)
    FHEModelDev(str(tmp_path), m).save()
    keys = tmp_path / "keys"
    client, server = FHEModelClient(str(tmp_path), str(keys)), FHEModelServer(str(tmp_path))
    evaluation_keys = client.get_serialized_evaluation_keys()
    result = server.run(client.encrypt_serialize(X[::7]), evaluation_keys)
    np.testing.assert_array_equal(client.predict(result), m.predict(X[::7]))
    again = FHEModelClient(str(tmp_path), str(keys))              # the stored key reads the same result
    np.testing.assert_array_equal(again.predict(result), m.predict(X[::7]))
    stranger = FHEModelClient(str(tmp_path))
    stranger.generate_private_and_evaluation_keys()
    assert (stranger.predict(result) != m.predict(X[::7])).any()


def test_the_plan_and_the_versions_include_it():
    X, y = _data(load_breast_cancer)
    m = cs.LogisticRegression(ckks_params=ENGINE).fit(X, y).compile(X)
    row = m.fhe_plan()["ckksml-engine"]
    assert row["used"] and row["fits"] and row["key_bytes"] == 0 and row["ring_dim"] == m.fhe_circuit_.plan.ring_size
    assert "ckksml-engine (used)" in repr(m.fhe_plan())
    assert "ckksml-engine" in _show_versions._backends()


def test_unsupported_parameters_say_why():
    X, y = _data(load_breast_cancer)
    for wrong in ({"num_large_digits": 3}, {"scaling_mod_size": 55}, {"secret_key_dist": "GAUSSIAN"},
                  {"bootstrapping": True}, {"security_level": "128_quantum"}):
        with pytest.raises(ValueError, match="ckksml-engine backend"):
            cs.LogisticRegression(ckks_params=CKKSParams(backend="ckksml-engine", **wrong)).fit(X, y).compile(X)


def ramp(B):
    return np.linspace(-1, 1, B.slots)


def reused(B, product, x):
    once = B.add(product, x)
    twice = B.sub(once, B.mul(product, x))
    return B.sum([once, twice, product, product])


OPERATIONS = {
    "add": lambda B, x, y: B.add(x, y),
    "sub": lambda B, x, y: B.sub(x, y),
    "constants": lambda B, x, y: B.sub(B.add(B.mul(x, -0.25), 3.0), 1.5),
    "vectors": lambda B, x, y: B.sub(B.add(B.mul(x, ramp(B)), ramp(B)), 2 * ramp(B)),
    "neg": lambda B, x, y: B.neg(x),
    "mul": lambda B, x, y: B.mul(x, y),
    "levels": lambda B, x, y: B.sub(x, B.mul(B.square(x), y)),
    "wsum": lambda B, x, y: B.wsum([x, B.square(y), y], [0.5, -2.0, 0.0], bias=0.125),
    "cheb": lambda B, x, y: B.cheb_unit(x, [0.1, 0.0, -1.0, 2.0, 0.5, 0.0, 0.3]),
    "sum": lambda B, x, y: B.sum([B.square(x), y, B.mul(x, y), B.mul(y, ramp(B)), B.wsum([x, y], [0.5, -1.5], 0.25), x]),
    "sum of levels": lambda B, x, y: B.sum([B.square(B.square(x)), B.mul(x, 0.5), B.sub(y, B.mul(x, y))]),
    "difference": lambda B, x, y: B.sub(B.mul(x, 2.0), B.add(B.mul(x, y), B.mul(y, ramp(B)))),
    "reused": lambda B, x, y: reused(B, B.mul(x, y), x),
    "rotate": lambda B, x, y: B.rotate(x, 5),
    "rot_sum": lambda B, x, y: B.rot_sum(x, 1, 4),
}


@pytest.mark.parametrize("batch_size", [None, 64])
@pytest.mark.parametrize("op", list(OPERATIONS))
def test_operations_match_the_simulation(op, batch_size):
    ctx = CKKSContext(CKKSParams(**dict(FAST, batch_size=batch_size)), 6, rotations=[1, 2, 5])
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-1, 1, (2, ctx.slots))
    backend = ctx.evaluator()
    result, = backend.ready([OPERATIONS[op](backend, ctx.encrypt(x), ctx.encrypt(y))])
    got = ctx.decrypt(result)
    clear = NumpyBackend(ctx.slots)
    np.testing.assert_allclose(got, OPERATIONS[op](clear, x, y), atol=1e-6)


def test_a_sum_is_computed_once():
    ctx = CKKSContext(CKKSParams(**FAST), 3)
    backend = ctx.evaluator()
    calls = []

    class Counting:
        def __getattr__(self, name):
            calls.append(name)
            return getattr(ctx.lib.engine, name)

    backend.engine = Counting()
    values = [ctx.encrypt(np.full(4, v)) for v in (1.0, 2.0, 3.0)]
    total = backend.sum([backend.square(v) for v in values] + [backend.mul(values[0], 0.5), values[1]])
    assert calls == []
    result, = backend.ready([total])
    assert calls == ["sum"] and backend.ready([total])[0] is result
    np.testing.assert_allclose(ctx.decrypt(result, 4), 16.5, atol=1e-6)
    calls.clear()
    product = backend.square(values[1])
    doubled, = backend.ready([backend.sub(backend.add(product, product), 1.0)])
    assert calls == ["sum", "add_number"]
    np.testing.assert_allclose(ctx.decrypt(doubled, 4), 7.0, atol=1e-6)
    before = len(ctx.lib.plaintexts)
    weights = np.arange(4.0)
    for _ in range(2):                   # the constants stay encoded for the next prediction
        ctx.evaluator().mul(values[0], weights)
    assert len(ctx.lib.plaintexts) == before + 1
