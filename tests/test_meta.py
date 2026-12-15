"""Meta-estimators: compositions of linear models (exact) and client-side combinations of encrypted
base outputs. The simulation must reproduce scikit-learn; one encrypted execution and one
client/server round trip check the wrapped program."""

import numpy as np
import pytest
from conftest import CHAIN_BASE, FAST, diabetes_split
from sklearn import linear_model as lm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import ckksml.sklearn as cs


def fc(cls, kw, Xtr, Xte, ytr):
    m = cls(**kw, ckks_params=FAST).fit(Xtr, ytr)
    m.compile(np.vstack([Xtr, Xte]))
    return m


@pytest.fixture(scope="module")
def reg():
    return diabetes_split()


REGRESSORS = [
    (cs.VotingRegressor, {"estimators": [("r", lm.Ridge()), ("l", lm.Lasso(alpha=0.5)), ("o", lm.LinearRegression())],
                          "weights": [1, 2, 3]}),
    (cs.StackingRegressor, {"estimators": [("r", lm.Ridge()), ("h", lm.HuberRegressor(max_iter=500))],
                            "final_estimator": lm.LinearRegression()}),
    (cs.StackingRegressor, {"estimators": [("r", lm.Ridge()), ("b", lm.BayesianRidge())],
                            "final_estimator": lm.Ridge(), "passthrough": True}),
    (cs.TransformedTargetRegressor, {"regressor": lm.Ridge(), "transformer": StandardScaler()}),
    (cs.TransformedTargetRegressor, {"regressor": lm.Ridge(), "func": np.log1p, "inverse_func": np.expm1}),
]


@pytest.mark.parametrize("cls,kw", REGRESSORS, ids=lambda v: getattr(v, "__name__", ""))
def test_meta_regressors(cls, kw, reg):
    Xtr, Xte, ytr, _ = reg
    m = fc(cls, kw, Xtr, Xte, ytr)
    np.testing.assert_allclose(m.predict(Xte, fhe="simulate"), m.sklearn_model.predict(Xte), rtol=1e-9, atol=1e-7)


def test_multioutput_and_chain(reg):
    Xtr, Xte, ytr, _ = reg
    Y = np.stack([ytr, 0.5 * ytr + 10 * Xtr[:, 0], -ytr + 3 * Xtr[:, 2]], axis=1)
    for cls, kw in ((cs.MultiOutputRegressor, {"estimator": lm.Ridge()}),
                    (cs.RegressorChain, {CHAIN_BASE: lm.Ridge(), "order": [2, 0, 1]})):
        m = fc(cls, kw, Xtr, Xte, Y)
        np.testing.assert_allclose(m.predict(Xte, fhe="simulate"), m.sklearn_model.predict(Xte), rtol=1e-9, atol=1e-6)


CLASSIFIERS = [
    (cs.VotingClassifier, {"estimators": [("a", lm.LogisticRegression(max_iter=500)), ("b", LinearDiscriminantAnalysis())],
                           "voting": "soft", "weights": [2, 1]}, "multiclass"),
    (cs.VotingClassifier, {"estimators": [("a", lm.LogisticRegression(max_iter=500)), ("b", LinearSVC()),
                                          ("c", lm.RidgeClassifier())], "voting": "hard"}, "multiclass"),
    (cs.OneVsRestClassifier, {"estimator": lm.LogisticRegression(max_iter=500)}, "multiclass"),
    (cs.OneVsRestClassifier, {"estimator": LinearSVC()}, "iris"),
    (cs.OneVsOneClassifier, {"estimator": LinearSVC()}, "multiclass"),
    (cs.OneVsOneClassifier, {"estimator": lm.LogisticRegression()}, "binary"),
    (cs.CalibratedClassifierCV, {"estimator": LinearSVC(), "method": "sigmoid", "cv": 3}, "binary"),
    (cs.CalibratedClassifierCV, {"estimator": LinearSVC(), "method": "isotonic", "cv": 3}, "multiclass"),
    (cs.StackingClassifier, {"estimators": [("a", lm.LogisticRegression(max_iter=500)), ("b", LinearSVC())],
                             "final_estimator": lm.LogisticRegression(), "stack_method": "decision_function"},
     "multiclass"),
    (cs.StackingClassifier, {"estimators": [("a", lm.RidgeClassifier()), ("b", LinearSVC())],
                             "final_estimator": lm.LogisticRegression(), "stack_method": "decision_function",
                             "passthrough": True}, "binary"),
    (cs.FixedThresholdClassifier, {"estimator": lm.LogisticRegression(), "threshold": 0.3}, "binary"),
    (cs.FixedThresholdClassifier, {"estimator": LinearSVC(), "threshold": -0.2}, "binary"),
    (cs.TunedThresholdClassifierCV, {"estimator": lm.LogisticRegression(), "cv": 3}, "binary"),
]


@pytest.mark.parametrize("cls,kw,kind", CLASSIFIERS, ids=lambda v: getattr(v, "__name__", str(v)))
def test_meta_classifiers(cls, kw, kind, binary_data, multiclass_data, iris_data):
    Xtr, Xte, ytr, _ = {"binary": binary_data, "multiclass": multiclass_data, "iris": iris_data}[kind]
    m = fc(cls, kw, Xtr, Xte, ytr)
    sk = m.sklearn_model
    assert np.array_equal(m.predict(Xte, fhe="simulate"), sk.predict(Xte))
    soft = not (cls is cs.VotingClassifier and kw["voting"] == "hard")
    if soft and hasattr(sk, "predict_proba"):
        try:
            p = m.predict_proba(Xte, fhe="simulate")
        except ValueError:
            p = None
        if p is not None:
            np.testing.assert_allclose(p, sk.predict_proba(Xte), rtol=1e-6, atol=1e-9)
    if hasattr(sk, "decision_function") and cls is not cs.FixedThresholdClassifier:
        np.testing.assert_allclose(m.decision_function(Xte, fhe="simulate"), sk.decision_function(Xte),
                                   rtol=1e-8, atol=1e-7)


def test_meta_execute_and_deploy(multiclass_data, tmp_path):
    from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer

    Xtr, Xte, ytr, _ = multiclass_data
    m = fc(cs.OneVsOneClassifier, {"estimator": LinearSVC()}, Xtr, Xte, ytr)
    X = Xte[:8]
    assert np.array_equal(m.predict(X, fhe="execute"), m.predict(X, fhe="simulate"))
    FHEModelDev(tmp_path / "dep", m).save()
    client = FHEModelClient(tmp_path / "dep", key_dir=tmp_path / "keys")
    client.generate_private_and_evaluation_keys()
    out = FHEModelServer(tmp_path / "dep").run(client.encrypt_serialize(X), client.get_serialized_evaluation_keys())
    assert np.array_equal(client.predict(out), m.sklearn_model.predict(X))


# ---------------------------------------------------------------------------------- tree meta-estimators
import sklearn  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402

#: AdaBoostClassifier's algorithm parameter: SAMME.R was removed in scikit-learn 1.6, the parameter in 1.8
_ADA_PARAM = "algorithm" in AdaBoostClassifier().get_params()
_SAMME_R = tuple(int(v) for v in sklearn.__version__.split(".")[:2]) < (1, 6)


def _ada(algorithm, **kw):
    return {**kw, "algorithm": algorithm} if _ADA_PARAM else kw


TREE_META = [
    (cs.BaggingClassifier, {"random_state": 0, "max_features": 0.7}, "binary"),
    (cs.BaggingClassifier, {"estimator": DecisionTreeClassifier(max_depth=3), "random_state": 0}, "multiclass"),
    (cs.BaggingRegressor, {"estimator": DecisionTreeRegressor(max_depth=3), "random_state": 0, "max_features": 0.6},
     "reg"),
    (cs.AdaBoostClassifier, _ada("SAMME", n_estimators=20, random_state=0), "binary"),
    *([(cs.AdaBoostClassifier, _ada("SAMME.R", n_estimators=15, random_state=0), "multiclass")] if _SAMME_R else []),
    (cs.AdaBoostClassifier, _ada("SAMME", n_estimators=15, random_state=0), "multiclass"),
    (cs.AdaBoostRegressor, {"n_estimators": 15, "random_state": 0}, "reg"),
]


@pytest.mark.parametrize("cls,kw,kind", TREE_META, ids=lambda v: getattr(v, "__name__", str(v)))
def test_tree_meta_exact(cls, kw, kind, binary_data, multiclass_data, reg):
    Xtr, Xte, ytr, _ = {"binary": binary_data, "multiclass": multiclass_data, "reg": reg}[kind]
    m = fc(cls, kw, Xtr, Xte, ytr)
    q = m.quantizer_
    Xq = q.dequant(q.quant(Xte))
    sk = m.sklearn_model
    sim = m.predict(Xte, fhe="simulate")
    if kind == "reg":
        np.testing.assert_allclose(sim, sk.predict(Xq), rtol=1e-6, atol=1e-6)
        return
    assert np.array_equal(sim, sk.predict(Xq))
    np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), sk.predict_proba(Xq), atol=1e-6)
    if hasattr(sk, "decision_function"):
        np.testing.assert_allclose(m.decision_function(Xte, fhe="simulate"), sk.decision_function(Xq), atol=1e-6)


def test_bagging_linear_regressor(reg):
    Xtr, Xte, ytr, _ = reg
    m = fc(cs.BaggingRegressor, {"estimator": lm.Ridge(), "random_state": 0, "max_features": 0.7}, Xtr, Xte, ytr)
    np.testing.assert_allclose(m.predict(Xte, fhe="simulate"), m.sklearn_model.predict(Xte), rtol=1e-9, atol=1e-7)


def test_adaboost_execute(binary_data, reg):
    Xtr, Xte, ytr, _ = binary_data
    m = fc(cs.AdaBoostClassifier, _ada("SAMME", n_estimators=8, random_state=0), Xtr, Xte, ytr)
    assert np.array_equal(m.predict(Xte[:8], fhe="execute"), m.predict(Xte[:8], fhe="simulate"))
    Xtr, Xte, ytr, _ = reg
    m = fc(cs.AdaBoostRegressor, {"n_estimators": 6, "random_state": 0}, Xtr, Xte, ytr)
    np.testing.assert_allclose(m.predict(Xte[:8], fhe="execute"), m.predict(Xte[:8], fhe="simulate"), rtol=1e-4)


# ---------------------------------------------------------------------------------- remaining meta-estimators
def _multilabel(X, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(X.shape[1], 3))
    return (X @ W + rng.normal(scale=0.5, size=(len(X), 3)) > 0).astype(int)


def test_output_code(multiclass_data):
    Xtr, Xte, ytr, _ = multiclass_data
    m = fc(cs.OutputCodeClassifier, {"estimator": LinearSVC(), "code_size": 2.0, "random_state": 0}, Xtr, Xte, ytr)
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.sklearn_model.predict(Xte))


def test_multioutput_classifier_and_chain(binary_data, tmp_path):
    from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer

    Xtr, Xte, _, _ = binary_data
    Ytr, _Yte = _multilabel(Xtr), _multilabel(Xte)
    m = fc(cs.MultiOutputClassifier, {"estimator": lm.LogisticRegression(max_iter=500)}, Xtr, Xte, Ytr)
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.sklearn_model.predict(Xte))
    for a, b in zip(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model.predict_proba(Xte)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)
    c = fc(cs.ClassifierChain, {CHAIN_BASE: lm.LogisticRegression(max_iter=500), "order": [1, 2, 0]},
           Xtr, Xte, Ytr)
    assert (c.predict(Xte, fhe="simulate") == c.sklearn_model.predict(Xte)).mean() >= 0.98
    X = Xte[:6]
    assert np.array_equal(c.predict(X, fhe="execute"), c.predict(X, fhe="simulate"))
    FHEModelDev(tmp_path / "dep", m).save()
    client = FHEModelClient(tmp_path / "dep", key_dir=tmp_path / "keys")
    client.generate_private_and_evaluation_keys()
    out = FHEModelServer(tmp_path / "dep").run(client.encrypt_serialize(X), client.get_serialized_evaluation_keys())
    assert np.array_equal(client.predict(out), m.sklearn_model.predict(X))


@pytest.mark.parametrize("strategy", ["prior", "most_frequent", "constant"])
def test_dummy_classifier(strategy, iris_data):
    Xtr, Xte, ytr, _ = iris_data
    kw = {"strategy": strategy, **({"constant": 2} if strategy == "constant" else {})}
    m = fc(cs.DummyClassifier, kw, Xtr, Xte, ytr)
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.sklearn_model.predict(Xte))
    np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model.predict_proba(Xte), atol=1e-9)


def test_dummy_regressor(reg):
    Xtr, Xte, ytr, _ = reg
    m = fc(cs.DummyRegressor, {"strategy": "median"}, Xtr, Xte, ytr)
    np.testing.assert_allclose(m.predict(Xte, fhe="simulate"), m.sklearn_model.predict(Xte))
    np.testing.assert_allclose(m.predict(Xte[:4], fhe="execute"), m.sklearn_model.predict(Xte[:4]), rtol=1e-6)
