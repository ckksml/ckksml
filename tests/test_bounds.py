"""input_bounds: how the calibration box is chosen (ckksml.bounds), and what it puts in the client artifact."""

import pickle
import zipfile

import numpy as np
import pytest
from conftest import FAST
from sklearn.base import clone

import ckksml.sklearn as cs
from ckksml.bounds import DPBounds, QuantileBounds, dp_quantile, per_bound_epsilon, resolve
from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer


def _domain(X, pad=4.0):
    return np.stack([np.full(X.shape[1], -pad), np.full(X.shape[1], pad)], axis=1)


def _client_view(model, path):
    FHEModelDev(path, model).save()
    with zipfile.ZipFile(path / "client.zip") as z:
        return pickle.loads(z.read("client.pkl"))["program"]


def test_resolve_kinds():
    X = np.arange(20.0).reshape(10, 2)
    lo, hi = resolve(None, X)
    np.testing.assert_array_equal(lo, [0, 1]) and np.testing.assert_array_equal(hi, [18, 19])
    lo, hi = resolve(np.array([[-1.0, 1.0], [0.0, 5.0]]), X)
    np.testing.assert_array_equal(lo, [-1, 0]) and np.testing.assert_array_equal(hi, [1, 5])
    lo, hi = resolve(QuantileBounds(0.1), X)
    assert np.all(lo > X.min(axis=0)) and np.all(hi < X.max(axis=0))
    with pytest.raises(ValueError):
        resolve(np.zeros((3, 2)), X)
    with pytest.raises(ValueError):
        resolve(QuantileBounds(0.6), X)


def test_dp_quantile_is_accurate_with_a_large_budget():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    est = [dp_quantile(x, 0.05, 50.0, -10.0, 10.0, np.random.default_rng(s)) for s in range(20)]
    assert abs(np.median(est) - np.quantile(x, 0.05)) < 0.05


def test_dp_bounds_reproducible_cached_and_inside_the_domain(binary_data):
    Xtr = binary_data[0]
    dom = _domain(Xtr)
    a = DPBounds(1.0, dom, random_state=0)
    lo, hi = a(Xtr)
    assert np.all(lo >= dom[:, 0]) and np.all(hi <= dom[:, 1]) and np.all(lo <= hi)
    lo2, hi2 = a(Xtr)                               # same data: the same box, the budget is spent once
    np.testing.assert_array_equal(lo, lo2) and np.testing.assert_array_equal(hi, hi2)
    lo3, _ = DPBounds(1.0, dom, random_state=0)(Xtr)
    np.testing.assert_array_equal(lo, lo3)
    with pytest.raises(ValueError):
        DPBounds(1.0, dom[:3])(Xtr)
    with pytest.raises(ValueError):
        DPBounds(0.0, dom)(Xtr)


@pytest.mark.parametrize("make", [
    lambda b: cs.LogisticRegression(ckks_params=FAST, input_bounds=b),
    lambda b: cs.DecisionTreeClassifier(ckks_params=FAST, max_depth=3, random_state=0, input_bounds=b),
    lambda b: cs.MLPClassifier(ckks_params=FAST, hidden_layer_sizes=(8,), max_iter=300, random_state=0,
                               input_bounds=b),
], ids=["linear", "tree", "mlp"])
def test_client_box_depends_on_the_bounds_only(make, binary_data, tmp_path):
    """With bounds fixed in advance, the client artifact does not change with the calibration data."""
    Xtr, Xte, ytr, _ = binary_data
    bounds = _domain(Xtr)
    views = []
    for i, Xcal in enumerate((Xtr[:150], Xtr[150:])):
        m = make(bounds).fit(Xtr, ytr)
        m.compile(Xcal)
        views.append(_client_view(m, tmp_path / str(i)))
        assert np.mean(m.predict(Xte, fhe="simulate") == m.predict(Xte)) > 0.95
    np.testing.assert_array_equal(views[0].box.lo, views[1].box.lo)
    np.testing.assert_array_equal(views[0].box.hi, views[1].box.hi)


def test_parameter_is_cloned_and_listed():
    m = cs.LogisticRegression(input_bounds=QuantileBounds(0.02))
    assert "input_bounds" in m.get_params()
    c = clone(m)
    assert isinstance(c.input_bounds, QuantileBounds) and c.input_bounds.q == 0.02


def test_dp_bounds_roundtrip_and_network_view(binary_data, tmp_path):
    Xtr, Xte, ytr, _ = binary_data
    m = cs.MLPClassifier(ckks_params=FAST, hidden_layer_sizes=(8,), max_iter=300, random_state=0, packing="feature",
                         input_bounds=DPBounds(10.0, _domain(Xtr), random_state=0)).fit(Xtr, ytr)
    m.compile(Xtr)
    FHEModelDev(tmp_path / "dep", m).save()
    client = FHEModelClient(tmp_path / "dep", key_dir=tmp_path / "keys")
    client.generate_private_and_evaluation_keys()
    out = FHEModelServer(tmp_path / "dep").run(client.encrypt_serialize(Xte[:10]),
                                               client.get_serialized_evaluation_keys())
    np.testing.assert_array_equal(client.predict(out), m.predict(Xte[:10], fhe="simulate"))
    with zipfile.ZipFile(tmp_path / "dep" / "client.zip") as z:
        view = pickle.loads(z.read("client.pkl"))["program"]
    assert view.hidden == [] and view.head.box is None   # no interval observed on the hidden layer


def test_zcdp_accounting():
    import math
    assert per_bound_epsilon(1.0, None, 60) == pytest.approx(1 / 60)
    e0 = per_bound_epsilon(1.0, 1e-6, 60)
    rho = 60 * e0 ** 2 / 8                       # each mechanism is e0^2/8-zCDP; composition adds rho
    assert rho + 2 * math.sqrt(rho * math.log(1e6)) == pytest.approx(1.0)
    assert e0 > 2.5 / 60                          # about three times the basic share on 30 features
    assert per_bound_epsilon(10.0, 1e-6, 8) == pytest.approx(10 / 8)   # few bounds: basic composition is better
    with pytest.raises(ValueError):
        per_bound_epsilon(1.0, 0.0, 4)


def test_dp_bounds_with_delta(binary_data):
    Xtr = binary_data[0]
    lo, hi = DPBounds(3.0, _domain(Xtr), delta=1e-6, random_state=0)(Xtr)
    assert np.all(lo <= hi) and np.all(lo >= -4) and np.all(hi <= 4)
