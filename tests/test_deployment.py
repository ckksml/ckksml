"""Client/server deployment: round trip through serialized artifacts, keys and ciphertexts, and the
guarantee that the client artifact contains no model secrets."""

import pickle
import zipfile

import numpy as np
import pytest
from conftest import FAST

import ckksml.sklearn as cs
from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer, _pack, _unpack


def _network():
    pytest.importorskip("torch")
    from torch import nn

    from ckksml.torch import NeuralNetClassifier

    return NeuralNetClassifier(ckks_params=FAST, module__n_layers=2, module__n_hidden_neurons_multiplier=0.5,
                               module__activation_function=nn.Tanh, max_epochs=20, random_state=0)


def _roundtrip(model, X, tmp_path):
    FHEModelDev(tmp_path / "dep", model).save()
    client = FHEModelClient(tmp_path / "dep", key_dir=tmp_path / "keys")
    client.generate_private_and_evaluation_keys()
    server = FHEModelServer(tmp_path / "dep")
    out = server.run(client.encrypt_serialize(X), client.get_serialized_evaluation_keys())
    return client, out


@pytest.mark.parametrize("make", [
    lambda: cs.LogisticRegression(ckks_params=FAST, fhe_output="proba"),
    lambda: cs.RandomForestClassifier(ckks_params=FAST, n_estimators=3, max_depth=3, n_bits=4, random_state=0),
    _network,
])
def test_client_server_roundtrip(make, binary_data, tmp_path):
    Xtr, Xte, ytr, _ = binary_data
    m = make().fit(Xtr, ytr)
    m.compile(Xtr)
    client, out = _roundtrip(m, Xte[:10], tmp_path)
    np.testing.assert_array_equal(client.predict(out), m.predict(Xte[:10], fhe="simulate"))
    np.testing.assert_allclose(client.predict_proba(out), m.predict_proba(Xte[:10], fhe="simulate"), atol=2e-3)


def test_client_artifact_has_no_model_secrets(binary_data, tmp_path):
    Xtr, _, ytr, _ = binary_data
    for m in (cs.LogisticRegression(ckks_params=FAST),
              cs.DecisionTreeClassifier(ckks_params=FAST, max_depth=3, random_state=0)):
        m.fit(Xtr, ytr).compile(Xtr)
        FHEModelDev(tmp_path / type(m).__name__, m).save()
        with zipfile.ZipFile(tmp_path / type(m).__name__ / "client.zip") as z:
            view = pickle.loads(z.read("client.pkl"))["program"]
        if isinstance(m, cs.LogisticRegression):
            assert view.W is None and view.forms == []
        else:
            assert view.spec.trees == [] and all(set(b) == {"tree"} for b in view.blocks)


def test_wire_format_rejects_garbage():
    data = _pack({"kind": "input", "n": 1, "group_sizes": [1]}, [b"abc"])
    header, blobs = _unpack(data)
    assert header["n"] == 1 and blobs == [b"abc"]
    with pytest.raises(ValueError):
        _unpack(b"not a payload")
    with pytest.raises(ValueError):
        _unpack(data[:-1])


@pytest.mark.parametrize("make", [
    lambda: cs.SVC(ckks_params=FAST, kernel="rbf"),
    lambda: cs.GaussianNB(ckks_params=FAST),
    lambda: cs.HistGradientBoostingClassifier(ckks_params=FAST, max_iter=3, random_state=0),
], ids=["SVC-rbf", "GaussianNB", "HistGradientBoosting"])
def test_roundtrip_new_programs(make, binary_data, tmp_path):
    """Kernel, quadratic and boosting programs: the client packs and reads results without model secrets."""
    Xtr, Xte, ytr, _ = binary_data
    m = make().fit(Xtr, ytr)
    m.compile(Xtr)
    client, out = _roundtrip(m, Xte[:10], tmp_path)
    np.testing.assert_array_equal(client.predict(out), m.predict(Xte[:10], fhe="simulate"))
    with zipfile.ZipFile(tmp_path / "dep" / "client.zip") as z:
        view = pickle.loads(z.read("client.pkl"))["program"]
    secrets = {"SVC": ("S", "C", "b"), "GaussianNB": ("U", "A", "W", "c")}.get(type(m).__name__, ())
    assert all(getattr(view, s) is None for s in secrets)
