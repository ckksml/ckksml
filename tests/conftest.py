"""Shared fixtures: small datasets and fast INSECURE CKKS parameters for unit tests.

Unit tests use ``CKKSParams.insecure_test`` (tiny ring, no security) so the whole suite runs in
minutes; tests marked ``slow`` use the real 128-bit parameters.
"""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ckksml import CKKSParams
from ckksml.ckks import default_backend

FAST = CKKSParams.insecure_test(ring_dim=1 << 12).to_dict()

# Programs that end in encrypted comparisons (labels after a network or an ensemble) need 25 to 31 levels, more
# than the SEAL backend allows; with SEAL as the default backend they fail at compile, with a message that says so.
SEAL_DEFAULT = default_backend() == "seal"
too_deep_for_seal = pytest.mark.skipif(SEAL_DEFAULT, reason="deeper than the SEAL backend allows")


#: base model parameter of ClassifierChain / RegressorChain
CHAIN_BASE = "estimator"


def _split(X, y, stratify=True, scale=True):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y if stratify else None)
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    return Xtr, Xte, ytr, yte


@pytest.fixture(scope="session")
def binary_data():
    return _split(*load_breast_cancer(return_X_y=True))


@pytest.fixture(scope="session")
def multiclass_data():
    return _split(*load_wine(return_X_y=True))


@pytest.fixture(scope="session")
def iris_data():
    return _split(*load_iris(return_X_y=True))


def diabetes_split():
    """Diabetes regression, split 75/25 and standardized (plain function, for module-level data)."""
    return _split(*load_diabetes(return_X_y=True), stratify=False)


@pytest.fixture(scope="session")
def regression_data():
    return diabetes_split()


@pytest.fixture(scope="session")
def count_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 8))
    w = rng.normal(scale=0.3, size=8)
    y = rng.poisson(np.exp(X @ w + 0.5))
    return _split(X, y, stratify=False)


@pytest.fixture(scope="session")
def positive_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 6))
    w = rng.normal(scale=0.3, size=6)
    y = rng.gamma(2.0, np.exp(X @ w + 1.0) / 2.0)
    return _split(X, y, stratify=False)
