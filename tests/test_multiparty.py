"""Multiparty CKKS (ckksml.multiparty, lattigo backend): several data owners in one encrypted request."""

import numpy as np
import pytest

from ckksml import CKKSParams
from ckksml.ckks import available_backends
from ckksml.ckks.context import shared_decryption_error
from ckksml.deployment import FHEModelDev, _pack, _unpack
from ckksml.multiparty import MultipartyClient, MultipartyServer
from ckksml.sklearn import LinearRegression, LogisticRegression, MLPClassifier, RandomForestClassifier

pytestmark = pytest.mark.skipif("lattigo" not in available_backends(), reason="any-lattigo is not installed")

PARAMS = CKKSParams.insecure_test(ring_dim=1 << 12, backend="lattigo", multiparty=True)


def _session(model, tmp_path, n_parties=3):
    FHEModelDev(tmp_path / "deploy", model).save()
    server = MultipartyServer(tmp_path / "deploy", n_parties=n_parties)
    parties = [MultipartyClient(tmp_path / "deploy", party=i, n_parties=n_parties) for i in range(n_parties)]
    answer = server.combine_key_shares([p.key_shares(server.setup()) for p in parties])
    server.combine_relinearization_shares([p.relinearization_share(answer) for p in parties])
    return server, parties


def _request(server, parties, Xs):
    batch = server.batch([len(X) for X in Xs])
    output = server.run([p.encrypt_serialize(X, batch) for p, X in zip(parties, Xs)])
    return output, server.combine_decryption_shares(output, [p.decryption_shares(output) for p in parties])


@pytest.mark.parametrize("make", [
    lambda: LogisticRegression(ckks_params=PARAMS),
    lambda: RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0, ckks_params=PARAMS),
    lambda: MLPClassifier(hidden_layer_sizes=(8,), max_iter=300, random_state=0, ckks_params=PARAMS),
], ids=["linear", "forest", "network"])
def test_each_party_gets_the_predictions_of_its_own_samples(make, binary_data, tmp_path):
    Xtr, Xte, ytr, _ = binary_data
    model = make().fit(Xtr, ytr).compile(Xtr)
    server, parties = _session(model, tmp_path)
    Xs = [Xte[:5], Xte[5:16], Xte[16:19]]
    _, results = _request(server, parties, Xs)
    for party, X, result in zip(parties, Xs, results):
        np.testing.assert_allclose(party.predict_proba(result), model.predict_proba(X, fhe="simulate"), atol=2e-2)
        assert (party.predict(result) == model.predict(X, fhe="simulate")).all()


def test_a_result_holds_nothing_of_the_other_parties(binary_data, tmp_path):
    Xtr, Xte, ytr, _ = binary_data
    model = LogisticRegression(ckks_params=PARAMS).fit(Xtr, ytr).compile(Xtr)
    server, parties = _session(model, tmp_path)
    _, results = _request(server, parties, [Xte[:4], Xte[4:8], Xte[8:12]])
    _, blobs = _unpack(results[0])
    others = parties[0].lib.decrypt(parties[0].lib.load_ciphertext(blobs[0]), parties[0].slots)
    layout = model.program_.layout(parties[0].slots, n_samples=12)
    owner = layout.output_owner(0)
    assert np.abs(others[(owner >= 4) & (owner < 12)]).max() < 2e-2       # noise only, no scores of parties 1, 2
    assert np.abs(others[owner == -1]).max() < 2e-2


def test_a_party_without_samples_still_takes_part(binary_data, tmp_path):
    Xtr, Xte, ytr, _ = binary_data
    model = LogisticRegression(ckks_params=PARAMS).fit(Xtr, ytr).compile(Xtr)
    server, parties = _session(model, tmp_path)
    _, results = _request(server, parties, [Xte[:3], Xte[:0], Xte[3:6]])
    assert parties[1].predict(results[1]).shape == (0,)
    assert (parties[2].predict(results[2]) == model.predict(Xte[3:6], fhe="simulate")).all()


def test_the_protocol_checks_its_messages(binary_data, tmp_path):
    Xtr, Xte, ytr, _ = binary_data
    single = LogisticRegression(ckks_params=CKKSParams.insecure_test(ring_dim=1 << 12, backend="lattigo"))
    FHEModelDev(tmp_path / "single", single.fit(Xtr, ytr).compile(Xtr)).save()
    with pytest.raises(ValueError, match="multiparty=True"):
        MultipartyServer(tmp_path / "single", n_parties=2)

    model = LogisticRegression(ckks_params=PARAMS).fit(Xtr, ytr).compile(Xtr)
    FHEModelDev(tmp_path / "deploy", model).save()
    server = MultipartyServer(tmp_path / "deploy", n_parties=2)
    parties = [MultipartyClient(tmp_path / "deploy", party=i, n_parties=2) for i in range(2)]
    shares = [p.key_shares(server.setup()) for p in parties]
    with pytest.raises(ValueError, match="each once"):
        server.combine_key_shares([shares[0], shares[0]])
    with pytest.raises(ValueError, match="Expected a multiparty_keys_answer"):
        parties[0].relinearization_share(shares[0])
    with pytest.raises(RuntimeError, match="from the parties' shares"):
        parties[0].get_serialized_evaluation_keys()
    with pytest.raises(ValueError, match="has 2 parties, this client expects 3"):
        MultipartyClient(tmp_path / "deploy", party=0, n_parties=3).key_shares(server.setup())
    answer = server.combine_key_shares(shares)
    server.combine_relinearization_shares([p.relinearization_share(answer) for p in parties])
    batch = server.batch([2, 2])
    with pytest.raises(ValueError, match="2 samples of party 0"):
        parties[0].encrypt_serialize(Xte[:3], batch)
    wrong = _pack({"kind": "multiparty_batch", "backend": "lattigo", "counts": [2, 3]}, [])
    requests = [parties[0].encrypt_serialize(Xte[:2], batch), parties[1].encrypt_serialize(Xte[2:5], wrong)]
    with pytest.raises(ValueError, match="same batch"):
        server.run(requests)


def test_only_libraries_with_multiparty_keys_compile_for_several_owners(binary_data):
    Xtr, _, ytr, _ = binary_data
    if "seal" in available_backends():
        with pytest.raises(ValueError, match="needs the lattigo backend"):
            LogisticRegression(ckks_params=CKKSParams(backend="seal", multiparty=True)).fit(Xtr, ytr).compile(Xtr)
    with pytest.raises(ValueError, match="cannot bootstrap"):
        CKKSParams(multiparty=True, bootstrapping=True)
    model = LogisticRegression(ckks_params=PARAMS).fit(Xtr, ytr).compile(Xtr)
    plain = LogisticRegression(ckks_params=CKKSParams.insecure_test(ring_dim=1 << 12, backend="lattigo"))
    plain.fit(Xtr, ytr).compile(Xtr)
    assert model.fhe_circuit_.describe()["multiplicative_depth"] == plain.fhe_circuit_.describe()[
        "multiplicative_depth"] + 1                                             # the level of the masks


def test_requests_from_several_threads_keep_their_keys(binary_data, tmp_path):
    """A server shared by threads runs one request at a time, each with its own client's keys."""
    from concurrent.futures import ThreadPoolExecutor

    from ckksml.deployment import FHEModelClient, FHEModelServer

    Xtr, Xte, ytr, _ = binary_data
    model = LogisticRegression(ckks_params=CKKSParams.insecure_test(ring_dim=1 << 12, backend="lattigo"))
    model.fit(Xtr, ytr).compile(Xtr)
    FHEModelDev(str(tmp_path), model).save()
    server = FHEModelServer(str(tmp_path))
    clients = []
    for i in range(3):
        c = FHEModelClient(str(tmp_path), key_dir=str(tmp_path / f"keys{i}"))
        c.generate_private_and_evaluation_keys()
        clients.append(c)

    def request(i):
        c = clients[i % 3]
        out = server.run(c.encrypt_serialize(Xte[:8]), c.get_serialized_evaluation_keys())
        return i, c.predict_proba(out)

    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(request, range(12)))
    expected = model.predict_proba(Xte[:8], fhe="simulate")
    for _, p in results:
        np.testing.assert_allclose(p, expected, atol=1e-3)


def test_the_scale_leaves_room_for_the_noise_of_the_shares(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (300, 4))
    model = LinearRegression(ckks_params=CKKSParams(backend="lattigo", multiparty=True))  # the secure defaults
    model.fit(X, X @ [1, -2, 3, 0.5]).compile(X)
    server, parties = _session(model, tmp_path, n_parties=2)
    Xs = [rng.uniform(-1, 1, (200, 4)) for _ in parties]
    _, results = _request(server, parties, Xs)
    for party, X, result in zip(parties, Xs, results):
        np.testing.assert_allclose(party.predict(result), model.predict(X), rtol=0, atol=2e-3)


def test_the_expected_error_is_the_measured_one_and_a_bad_scale_warns(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (300, 4))
    params = CKKSParams.insecure_test(ring_dim=1 << 12, backend="lattigo", multiparty=True, scaling_mod_size=40)
    model = LinearRegression(ckks_params=params).fit(X, X @ [1, -2, 3, 0.5])
    with pytest.warns(UserWarning, match="larger scaling_mod_size"):
        model.compile(X)
    server, parties = _session(model, tmp_path, n_parties=2)
    Xs = [rng.uniform(-1, 1, (400, 4)) for _ in parties]
    _, results = _request(server, parties, Xs)
    errors = np.concatenate([p.predict(r) - model.predict(X) for p, X, r in zip(parties, Xs, results)])
    assert 0.5 < np.std(errors) / shared_decryption_error(40, 1 << 12) < 2
