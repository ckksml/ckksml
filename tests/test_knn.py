"""k-NN: pairwise comparisons, ranks and votes in FHE (iris: 112 training points)."""

import numpy as np
import pytest
from conftest import too_deep_for_seal

import ckksml.sklearn as cs
from ckksml import CKKSParams

pytestmark = too_deep_for_seal

# KNN is the deepest program: needs a larger (still insecure, for speed) test ring
PARAMS = CKKSParams.insecure_test(ring_dim=1 << 15).to_dict()


def _agree(a, b):
    return float(np.mean(np.asarray(a) == np.asarray(b)))


@pytest.mark.parametrize("output", ["votes", "label"])
def test_knn(output, iris_data):
    Xtr, Xte, ytr, _ = iris_data
    m = cs.KNeighborsClassifier(n_neighbors=3, ckks_params=PARAMS, fhe_output=output).fit(Xtr, ytr)
    c = m.compile(Xtr).fhe_circuit_
    sim = m.predict(Xte, fhe="simulate")
    assert _agree(sim, m.predict(Xte)) >= 0.97
    if output == "votes":
        raw = m._raw_predict(Xte, "simulate")
        assert np.abs(raw - np.round(raw)).max() < 0.2          # votes are (almost) integers
        np.testing.assert_allclose(np.round(raw).sum(axis=1), 3)
    exe = m.predict(Xte[:3], fhe="execute")
    assert _agree(exe, sim[:3]) == 1.0
    assert c.describe()["program_depth"] > 0
