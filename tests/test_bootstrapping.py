"""Bootstrapping (lattigo backend): placement of the bootstraps, and encrypted runs that bootstrap.

The encrypted tests use a small ring without security (2^13), where Lattigo's circuit takes a fraction of a second
per bootstrap; ``multiplicative_depth`` makes the levels between bootstraps fewer than the network needs.
"""

import numpy as np
import pytest

from ckksml import CKKSParams
from ckksml.ckks import available_backends
from ckksml.ckks.backend import DepthTracker, Refresher, Tracked
from ckksml.ckks.libraries.seal import SEALLibrary
from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer
from ckksml.sklearn import LogisticRegression, MLPClassifier

needs_lattigo = pytest.mark.skipif("lattigo" not in available_backends(), reason="ckksml-lattigo is not installed")


def _boot_params(depth=10):
    return CKKSParams(backend="lattigo", security_level="none", ring_dim=1 << 13, bootstrapping=True,
                      multiplicative_depth=depth)


def _chain(B, x, n):
    for _ in range(n):
        x = B.mul(x, x)
    return x


def test_bootstraps_are_placed_where_levels_run_out():
    tracker = Refresher(DepthTracker(slots=8), budget=5, needs=DepthTracker(slots=8))
    out = _chain(tracker, Tracked(0), 12)
    assert tracker.ops["bootstrap"] == 2            # 12 squarings with 5 levels each time: refreshed twice
    assert out.depth == 2 and tracker.max_depth == 5


def test_an_operand_used_twice_is_bootstrapped_once():
    tracker = Refresher(DepthTracker(slots=8), budget=2, needs=DepthTracker(slots=8))
    x = _chain(tracker, Tracked(0), 2)              # no level left
    tracker.mul(x, x)
    assert tracker.ops["bootstrap"] == 1


def test_an_operation_deeper_than_the_levels_between_bootstraps_is_refused():
    from ckksml.ckks.approx import ChebyshevApprox

    approx = ChebyshevApprox.fit("tanh", -3.0, 3.0, 63)
    tracker = Refresher(DepthTracker(slots=8, generic=True), budget=4, needs=DepthTracker(slots=8, generic=True))
    with pytest.raises(ValueError, match="between two bootstraps"):
        tracker.cheb(Tracked(0), approx)


def test_libraries_without_bootstrapping_say_so():
    with pytest.raises(ValueError, match="needs the lattigo backend"):
        SEALLibrary().check_params(CKKSParams(bootstrapping=True))
    with pytest.raises(ValueError, match="bootstrapping must be"):
        CKKSParams(bootstrapping="yes")


@pytest.mark.filterwarnings("ignore::ckksml.ckks.approx.CKKSApproximationWarning")  # deep ReLU, on purpose
def test_a_model_deeper_than_every_ring_compiles_with_bootstrapping(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    deep = MLPClassifier(hidden_layer_sizes=(8,) * 8, max_iter=300, random_state=0,
                         ckks_params=CKKSParams(backend="simulation")).fit(Xtr, ytr)
    deep.compile(Xtr)
    info = deep.fhe_circuit_.describe()
    assert info["bootstrapping"]["bootstraps_per_group"] > 0
    assert info["program_depth"] <= info["bootstrapping"]["levels_between_bootstraps"]
    assert (deep.predict(Xte, fhe="simulate") == deep.predict(Xte)).mean() > 0.95
    with pytest.raises(ValueError, match="No CKKS parameters"):
        MLPClassifier(hidden_layer_sizes=(8,) * 8, max_iter=300, random_state=0,
                      ckks_params=CKKSParams(backend="simulation", bootstrapping=False)).fit(Xtr, ytr).compile(Xtr)


@needs_lattigo
def test_encrypted_network_with_bootstraps_matches_the_simulation(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    model = MLPClassifier(hidden_layer_sizes=(8, 8), max_iter=300, random_state=0,
                          ckks_params=_boot_params()).fit(Xtr, ytr)
    model.compile(Xtr)
    assert model.fhe_circuit_.describe()["bootstrapping"]["bootstraps_per_group"] > 0
    executed = model.predict_proba(Xte[:32], fhe="execute")
    assert model.last_run_["op_counts"]["bootstrap"] > 0
    simulated = model.predict_proba(Xte[:32], fhe="simulate")
    assert np.abs(executed - simulated).max() < 1e-2
    assert (executed.argmax(1) == simulated.argmax(1)).all()


@needs_lattigo
def test_a_shallow_model_does_not_bootstrap_even_when_allowed(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    model = LogisticRegression(ckks_params=_boot_params()).fit(Xtr, ytr)
    model.compile(Xtr)
    assert model.fhe_circuit_.describe()["bootstrapping"]["bootstraps_per_group"] == 0
    assert (model.predict(Xte[:16], fhe="execute") == model.predict(Xte[:16])).all()


@needs_lattigo
def test_deployment_carries_the_bootstrapping_keys(binary_data, tmp_path):
    Xtr, Xte, ytr, _ = binary_data
    model = MLPClassifier(hidden_layer_sizes=(8, 8), max_iter=300, random_state=0,
                          ckks_params=_boot_params()).fit(Xtr, ytr)
    model.compile(Xtr)
    FHEModelDev(tmp_path / "deploy", model).save()
    client = FHEModelClient(tmp_path / "deploy")
    assert "log2_value_bound" not in client.meta["params"]["bootstrapping"]     # stays on the server
    server = FHEModelServer(tmp_path / "deploy")
    result = server.run(client.encrypt_serialize(Xte[:16]), client.get_serialized_evaluation_keys())
    np.testing.assert_allclose(client.predict_proba(result), model.predict_proba(Xte[:16], fhe="simulate"),
                               atol=1e-2)


def test_each_bootstrap_has_its_own_bound(binary_data):
    """The bound a value is divided by before a bootstrap comes from where it is bootstrapped, not from the largest
    value of the model: an error of 2^(bound - precision) on a value that is small would compound layer after
    layer."""
    from ckksml.ckks.backend import DepthTracker, Refresher, Tracked

    Xtr, _, ytr, _ = binary_data
    m = MLPClassifier(hidden_layer_sizes=(8,) * 6, max_iter=300, random_state=0,
                      ckks_params=CKKSParams(backend="simulation", bootstrapping=True)).fit(Xtr, ytr)
    m.compile(Xtr)
    b = m.fhe_circuit_.describe()["bootstrapping"]
    sites = b["log2_site_bounds"]
    assert len(sites) == b["bootstraps_per_group"] > 0
    assert all(1 <= s <= b["log2_value_bound"] for s in sites) and min(sites) < b["log2_value_bound"]

    class Recorder(DepthTracker):
        def bootstrap(self, a, log_bound=0):
            used.append(log_bound)
            return super().bootstrap(a, log_bound)

    used = []
    t = Recorder(16)
    r = Refresher(t, 3, DepthTracker(16), log_bound=9, site_log_bounds=[4, 5])
    x = Tracked(0, 1.0)
    for _ in range(4):
        x = r.mul(x, x)
        x = r.mul(x, x)
    assert used == [4, 5, 4][:len(used)] and len(used) >= 2


def test_warns_when_activations_change_predictions():
    """A deep ReLU network on guaranteed intervals: the intervals grow with each layer and the interpolants'
    error outweighs the values, which compile reports; a shallow one does not warn."""
    import warnings

    from sklearn.datasets import load_breast_cancer
    from sklearn.preprocessing import StandardScaler

    from ckksml import CKKSParams
    from ckksml.ckks.approx import CKKSApproximationWarning
    from ckksml.sklearn import MLPClassifier

    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    deep = MLPClassifier(hidden_layer_sizes=(16,) * 8, max_iter=500, random_state=0,
                         ckks_params=CKKSParams(backend="simulation", bootstrapping=True)).fit(X, y)
    with pytest.warns(CKKSApproximationWarning, match="range_mode='data'"):
        deep.compile(X)
    shallow = MLPClassifier(hidden_layer_sizes=(16,) * 2, max_iter=500, random_state=0,
                            ckks_params=CKKSParams(backend="simulation")).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CKKSApproximationWarning)
        shallow.compile(X)
