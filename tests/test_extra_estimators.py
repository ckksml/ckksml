"""Estimators beyond the core linear, tree, neural network and nearest-neighbour models: linear variants, naive Bayes, discriminant analysis,
nearest centroid, kernel SVMs and kernel ridge, scikit-learn MLPs, extra trees and gradient boosting,
Gaussian processes, radius neighbours, label propagation and isotonic regression.

For every model the simulation of the encrypted program is compared with scikit-learn itself:
* exact programs (linear, quadratic, polynomial kernel, trees on the quantization grid) must
  reproduce scikit-learn's predictions;
* approximated programs (RBF / sigmoid kernels, MLP activations) must agree on the labels and stay
  within the approximation tolerance on the decision values.
One encrypted execution per program family checks that execution equals simulation.
"""

import importlib.util

import numpy as np
import pytest
from conftest import FAST, diabetes_split, too_deep_for_seal
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import ckksml.sklearn as cs


# ---------------------------------------------------------------------------------- data
def _multitask():
    Xtr, Xte, ytr, yte = diabetes_split()
    return Xtr, Xte, np.stack([ytr, 0.5 * ytr + 10 * Xtr[:, 0]], 1), np.stack([yte, 0.5 * yte + 10 * Xte[:, 0]], 1)


def _counts(n_classes=3):
    rng = np.random.default_rng(0)
    y = rng.integers(0, n_classes, 300)
    rates = rng.uniform(0.5, 4.0, size=(n_classes, 12))
    X = rng.poisson(rates[y]).astype(np.float64)
    return train_test_split(X, y, test_size=0.25, random_state=0)


def _small_binary():
    X, y = make_classification(n_samples=240, n_features=6, n_informative=4, random_state=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte


@pytest.fixture(scope="module")
def data(binary_data, multiclass_data, iris_data):
    return {"binary": binary_data, "multiclass": multiclass_data, "iris": iris_data, "reg": diabetes_split(),
            "multitask": _multitask(), "counts": _counts(), "counts2": _counts(2), "small": _small_binary()}


def _fit_compile(cls, kw, d):
    Xtr, Xte, ytr, yte = d
    m = cls(**kw, ckks_params=FAST).fit(Xtr, ytr)
    m.compile(np.vstack([Xtr, Xte]))       # calibration box covers the test set: no clipping in the comparison
    return m, Xte


# ---------------------------------------------------------------------------------- exact linear programs
LINEAR_REGRESSORS = [
    (cs.PLSRegression, {"n_components": 3}),
    (cs.RidgeCV, {}), (cs.LassoCV, {"cv": 3}), (cs.ElasticNetCV, {"cv": 3}), (cs.Lars, {}), (cs.LarsCV, {"cv": 3}),
    (cs.LassoLars, {"alpha": 0.1}), (cs.LassoLarsCV, {"cv": 3}), (cs.LassoLarsIC, {}),
    (cs.OrthogonalMatchingPursuit, {}), (cs.OrthogonalMatchingPursuitCV, {"cv": 3}), (cs.BayesianRidge, {}),
    (cs.ARDRegression, {}), (cs.HuberRegressor, {"max_iter": 500}), (cs.QuantileRegressor, {"alpha": 0.0}),
    (cs.TheilSenRegressor, {"random_state": 0}), (cs.RANSACRegressor, {"random_state": 0}),
]
if hasattr(cs, "PassiveAggressiveRegressor"):  # removed in scikit-learn 1.10
    LINEAR_REGRESSORS.append((cs.PassiveAggressiveRegressor, {"random_state": 0}))
MULTITASK = [(cs.PLSRegression, {"n_components": 3}), (cs.PLSCanonical, {"n_components": 2}),
             (cs.CCA, {"n_components": 2}), (cs.MultiTaskLasso, {"alpha": 0.1}), (cs.MultiTaskElasticNet, {"alpha": 0.1}),
             (cs.MultiTaskLassoCV, {"cv": 3}), (cs.MultiTaskElasticNetCV, {"cv": 3})]
LINEAR_CLASSIFIERS = [
    (cs.RidgeClassifier, {}, "binary"), (cs.RidgeClassifier, {}, "multiclass"), (cs.RidgeClassifierCV, {}, "multiclass"),
    (cs.Perceptron, {"random_state": 0}, "multiclass"),
    (cs.LogisticRegressionCV, {"cv": 3, "max_iter": 500}, "multiclass"),
    (cs.LinearDiscriminantAnalysis, {}, "binary"), (cs.LinearDiscriminantAnalysis, {}, "multiclass"),
    (cs.NearestCentroid, {}, "multiclass"), (cs.MultinomialNB, {}, "counts"), (cs.ComplementNB, {}, "counts"),
    (cs.MultinomialNB, {}, "counts2"), (cs.BernoulliNB, {"binarize": 2.0}, "counts"),
]
if hasattr(cs, "PassiveAggressiveClassifier"):  # removed in scikit-learn 1.10
    LINEAR_CLASSIFIERS.append((cs.PassiveAggressiveClassifier, {"random_state": 0}, "binary"))


@pytest.mark.parametrize("cls,kw", LINEAR_REGRESSORS, ids=lambda v: getattr(v, "__name__", ""))
def test_linear_regressors_exact(cls, kw, data):
    m, Xte = _fit_compile(cls, kw, data["reg"])
    ref = m.sklearn_model_.predict(Xte)
    np.testing.assert_allclose(m.predict(Xte, fhe="simulate"), ref, rtol=1e-9, atol=1e-7)


@pytest.mark.parametrize("cls,kw", MULTITASK, ids=lambda v: getattr(v, "__name__", ""))
def test_multitask_exact(cls, kw, data):
    m, Xte = _fit_compile(cls, kw, data["multitask"])
    np.testing.assert_allclose(m.predict(Xte, fhe="simulate"), m.sklearn_model_.predict(Xte), rtol=1e-9, atol=1e-7)


@pytest.mark.parametrize("cls,kw,kind", LINEAR_CLASSIFIERS, ids=lambda v: getattr(v, "__name__", str(v)))
def test_linear_classifiers_exact(cls, kw, kind, data):
    m, Xte = _fit_compile(cls, kw, data[kind])
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.sklearn_model_.predict(Xte))
    if hasattr(m.sklearn_model_, "predict_proba"):
        np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model_.predict_proba(Xte),
                                   rtol=1e-6, atol=1e-9)
    if hasattr(m.sklearn_model_, "decision_function"):
        if cls is cs.NearestCentroid and len(m.sklearn_model_.classes_) > 2:
            # scikit-learn adds -||x / s||^2 to every class score: refused in FHE, not approximated
            with pytest.raises(ValueError, match="decision_function"):
                m.decision_function(Xte, fhe="simulate")
            return
        np.testing.assert_allclose(m.decision_function(Xte, fhe="simulate"), m.sklearn_model_.decision_function(Xte),
                                   rtol=1e-9, atol=1e-7)


def test_nearest_centroid_priors_and_binary(data):
    """Non-uniform priors change predict, and the binary decision_function is exact."""
    Xtr, Xte, ytr, _ = data["multiclass"]
    m, _ = _fit_compile(cs.NearestCentroid, {"priors": [0.6, 0.3, 0.1]}, data["multiclass"])
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.sklearn_model_.predict(Xte))
    np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model_.predict_proba(Xte), atol=1e-9)
    m, Xte = _fit_compile(cs.NearestCentroid, {}, data["binary"])
    np.testing.assert_allclose(m.decision_function(Xte, fhe="simulate"), m.sklearn_model_.decision_function(Xte),
                               rtol=1e-9, atol=1e-7)


def test_nearest_centroid_label(data):
    m, Xte = _fit_compile(cs.NearestCentroid, {"fhe_output": "label"}, data["iris"])
    assert (m.predict(Xte, fhe="simulate") == m.sklearn_model_.predict(Xte)).mean() >= 0.97


def test_lda_proba_in_fhe(data):
    m, Xte = _fit_compile(cs.LinearDiscriminantAnalysis, {"fhe_output": "proba"}, data["binary"])
    np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model_.predict_proba(Xte), atol=5e-3)


# ---------------------------------------------------------------------------------- exact quadratic programs
@pytest.mark.parametrize("cls,kind", [(cs.GaussianNB, "binary"), (cs.GaussianNB, "multiclass"),
                                      (cs.QuadraticDiscriminantAnalysis, "iris"),
                                      (cs.QuadraticDiscriminantAnalysis, "small")],
                         ids=lambda v: getattr(v, "__name__", str(v)))
def test_quadratic_exact(cls, kind, data):
    kw = {"reg_param": 0.1} if cls is cs.QuadraticDiscriminantAnalysis else {}
    m, Xte = _fit_compile(cls, kw, data[kind])
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.sklearn_model_.predict(Xte))
    np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model_.predict_proba(Xte),
                               rtol=1e-6, atol=1e-9)
    if hasattr(m.sklearn_model_, "decision_function"):
        np.testing.assert_allclose(m.decision_function(Xte, fhe="simulate"), m.sklearn_model_.decision_function(Xte),
                                   rtol=1e-8, atol=1e-6)


def test_quadratic_label(data):
    m, Xte = _fit_compile(cs.GaussianNB, {"fhe_output": "label"}, data["iris"])
    assert (m.predict(Xte, fhe="simulate") == m.sklearn_model_.predict(Xte)).mean() >= 0.97


# ---------------------------------------------------------------------------------- kernels
KERNEL_CASES = [
    (cs.SVC, {"kernel": "rbf"}, "small"), (cs.SVC, {"kernel": "poly", "degree": 3}, "small"),
    (cs.SVC, {"kernel": "linear"}, "small"), (cs.SVC, {"kernel": "sigmoid", "gamma": 0.05}, "small"),
    (cs.SVC, {"kernel": "rbf"}, "iris"), (cs.NuSVC, {"kernel": "rbf"}, "iris"),
    (cs.SVC, {"kernel": "rbf", "decision_function_shape": "ovo"}, "iris"),
]


@pytest.mark.parametrize("cls,kw,kind", KERNEL_CASES, ids=lambda v: getattr(v, "__name__", str(v)))
def test_kernel_classifiers(cls, kw, kind, data):
    m, Xte = _fit_compile(cls, kw, data[kind])
    dec, ref = m.decision_function(Xte, fhe="simulate"), m.sklearn_model_.decision_function(Xte)
    exact = kw["kernel"] in ("linear", "poly")
    np.testing.assert_allclose(dec, ref, atol=1e-7 if exact else 2e-3, rtol=1e-7 if exact else 0)
    agree = (m.predict(Xte, fhe="simulate") == m.sklearn_model_.predict(Xte)).mean()
    assert agree == 1.0 if exact else agree >= 0.97


@pytest.mark.parametrize("cls,kw", [(cs.SVR, {"kernel": "rbf", "C": 50.0}), (cs.NuSVR, {"kernel": "poly", "degree": 2}),
                                    (cs.KernelRidge, {"kernel": "rbf", "alpha": 1.0, "gamma": 0.1}),
                                    (cs.KernelRidge, {}), (cs.KernelRidge, {"kernel": "polynomial", "degree": 2})],
                         ids=lambda v: getattr(v, "__name__", str(v)))
def test_kernel_regressors(cls, kw, data):
    Xtr, Xte, ytr, yte = data["reg"]
    if cls is cs.KernelRidge:  # one kernel evaluation per training point: keep the training set small
        Xtr, ytr = Xtr[:120], ytr[:120]
    m, Xte = _fit_compile(cls, kw, (Xtr, Xte, ytr, yte))
    exact = kw.get("kernel", "linear") in ("linear", "poly", "polynomial")
    np.testing.assert_allclose(m.predict(Xte, fhe="simulate"), m.sklearn_model_.predict(Xte),
                               rtol=1e-7 if exact else 0, atol=1e-6 if exact else 2e-3)


@too_deep_for_seal
def test_kernel_label(data):
    m, Xte = _fit_compile(cs.SVC, {"kernel": "rbf", "fhe_output": "label"}, data["small"])
    assert (m.predict(Xte, fhe="simulate") == m.sklearn_model_.predict(Xte)).mean() >= 0.97


# ---------------------------------------------------------------------------------- scikit-learn MLP
@pytest.mark.parametrize("activation", ["relu", "tanh", "logistic", "identity"])
def test_mlp_classifier(activation, data):
    kw = {"hidden_layer_sizes": (8,), "activation": activation, "max_iter": 400, "random_state": 0}
    m, Xte = _fit_compile(cs.MLPClassifier, kw, data["binary"])
    agree = (m.predict(Xte, fhe="simulate") == m.sklearn_model_.predict(Xte)).mean()
    assert agree >= (1.0 if activation == "identity" else 0.97)
    np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model_.predict_proba(Xte), atol=0.05)


def test_mlp_multiclass_and_regressor(data):
    m, Xte = _fit_compile(cs.MLPClassifier, {"hidden_layer_sizes": (6,), "activation": "tanh", "max_iter": 500,
                                             "random_state": 0}, data["iris"])
    assert (m.predict(Xte, fhe="simulate") == m.sklearn_model_.predict(Xte)).mean() >= 0.97
    m, Xte = _fit_compile(cs.MLPRegressor, {"hidden_layer_sizes": (8,), "activation": "tanh", "max_iter": 800,
                                            "random_state": 0}, data["reg"])
    ref = m.sklearn_model_.predict(Xte)
    assert np.abs(m.predict(Xte, fhe="simulate") - ref).max() <= 0.02 * np.abs(ref).max()


# ---------------------------------------------------------------------------------- trees
TREE_CASES = [
    (cs.ExtraTreeClassifier, {"random_state": 0, "max_depth": 4}, "binary"),
    (cs.ExtraTreeRegressor, {"random_state": 0, "max_depth": 4}, "reg"),
    (cs.ExtraTreesClassifier, {"random_state": 0}, "binary"), (cs.ExtraTreesRegressor, {"random_state": 0}, "reg"),
    (cs.GradientBoostingClassifier, {"random_state": 0}, "binary"),
    (cs.GradientBoostingClassifier, {"random_state": 0, "n_estimators": 10}, "multiclass"),
    (cs.GradientBoostingRegressor, {"random_state": 0}, "reg"),
    (cs.HistGradientBoostingClassifier, {"random_state": 0}, "binary"),
    (cs.HistGradientBoostingClassifier, {"random_state": 0, "max_iter": 10}, "iris"),
    (cs.HistGradientBoostingRegressor, {"random_state": 0}, "reg"),
]


@pytest.mark.parametrize("cls,kw,kind", TREE_CASES, ids=lambda v: getattr(v, "__name__", str(v)))
def test_tree_ensembles_exact(cls, kw, kind, data):
    m, Xte = _fit_compile(cls, kw, data[kind])
    q = m.quantizer_
    Xq = q.dequant(q.quant(Xte))                       # what the encrypted program sees
    sim, ref = m.predict(Xte, fhe="simulate"), m.sklearn_model_.predict(Xq)
    if kind == "reg":
        np.testing.assert_allclose(sim, ref, rtol=1e-6, atol=1e-6)
    else:
        assert np.array_equal(sim, ref)
        np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model_.predict_proba(Xq),
                                   atol=1e-6)


# ---------------------------------------------------------------------------------- encrypted execution
EXEC_CASES = [
    (cs.BayesianRidge, {}, "reg"), (cs.RidgeClassifier, {}, "multiclass"), (cs.MultinomialNB, {}, "counts"),
    (cs.BernoulliNB, {"binarize": 2.0}, "counts"), (cs.GaussianNB, {}, "multiclass"),
    (cs.QuadraticDiscriminantAnalysis, {"reg_param": 0.1}, "iris"), (cs.SVC, {"kernel": "rbf"}, "iris"),
    (cs.SVR, {"kernel": "poly", "degree": 2}, "reg"), (cs.MLPClassifier, {"hidden_layer_sizes": (6,),
                                                                           "max_iter": 300, "random_state": 0}, "iris"),
    (cs.HistGradientBoostingClassifier, {"random_state": 0, "max_iter": 5}, "iris"),
]


@pytest.mark.parametrize("cls,kw,kind", EXEC_CASES, ids=lambda v: getattr(v, "__name__", str(v)))
def test_execute_matches_simulate(cls, kw, kind, data):
    m, Xte = _fit_compile(cls, kw, data[kind])
    X = Xte[:8]
    if kind == "reg":
        sim, exe = m.predict(X, fhe="simulate"), m.predict(X, fhe="execute")
        np.testing.assert_allclose(exe, sim, rtol=1e-3, atol=1e-3 * np.abs(sim).max())
    else:
        assert np.array_equal(m.predict(X, fhe="execute"), m.predict(X, fhe="simulate"))


def test_sklearn_api(data):
    from sklearn.base import clone

    m = cs.SVC(C=2.0, kernel="poly", degree=2)
    assert clone(m).get_params()["degree"] == 2
    assert "approx_tol" in cs.SVC().get_params()
    # scikit-learn 1.10 removed the two PassiveAggressive models
    removed = sum(not hasattr(cs, name) for name in ("PassiveAggressiveClassifier", "PassiveAggressiveRegressor"))
    # the two neural networks are listed where PyTorch is installed
    missing = 0 if importlib.util.find_spec("torch") else 2
    assert len(cs.all_models()) == 168 - removed - missing


def test_every_class_is_a_scikit_learn_estimator():
    """ckksml supports models with the scikit-learn estimator interface only: every public class, in every
    library module, is a scikit-learn estimator that can be built with its defaults, cloned, and inspected."""
    import inspect

    from sklearn.base import BaseEstimator, clone

    n_built = 0
    for cls in cs.all_models():
        assert issubclass(cls, BaseEstimator), cls.__name__
        assert cls.__module__.split(".")[1] in ("sklearn", "xgboost", "torch"), cls.__module__
        assert callable(getattr(cls, "from_sklearn_model", None)), cls.__name__
        if any(p.default is p.empty and p.kind is not p.VAR_KEYWORD
               for p in inspect.signature(cls).parameters.values()):
            continue      # meta-estimators and composites need their sub-estimators, as in scikit-learn
        est = cls()
        n_built += 1
        params = est.get_params(deep=False)
        assert "fhe_output" in params or "ckks_params" in params, cls.__name__
        assert type(clone(est)) is cls
        for method in ("fit", "compile"):
            assert callable(getattr(est, method, None)), (cls.__name__, method)
    assert n_built >= 140


# ---------------------------------------------------------------------------------- neuron-packed MLP
@pytest.mark.parametrize("activation", ["relu", "tanh", "logistic"])
def test_packed_mlp_two_layers(activation, data):
    """Neuron packing (default for fhe_output='score') against scikit-learn and against the per-neuron program."""
    kw = {"hidden_layer_sizes": (10, 6), "activation": activation, "max_iter": 600, "random_state": 0}
    m, Xte = _fit_compile(cs.MLPClassifier, kw, data["iris"])
    assert m.program_.describe()["model"] == "mlp:neuron-packed"
    p_packed = m.predict_proba(Xte, fhe="simulate")
    assert (m.predict(Xte, fhe="simulate") == m.sklearn_model_.predict(Xte)).mean() >= 0.97
    np.testing.assert_allclose(p_packed, m.sklearn_model_.predict_proba(Xte), atol=0.05)
    f, _ = _fit_compile(cs.MLPClassifier, {**kw, "packing": "feature"}, data["iris"])
    np.testing.assert_allclose(p_packed, f.predict_proba(Xte, fhe="simulate"), atol=0.05)


def test_packed_mlp_regressor_and_execute(data):
    m, Xte = _fit_compile(cs.MLPRegressor, {"hidden_layer_sizes": (12,), "max_iter": 800, "random_state": 0},
                          data["reg"])
    ref = m.sklearn_model_.predict(Xte)
    sim = m.predict(Xte, fhe="simulate")
    assert np.abs(sim - ref).max() <= 0.02 * np.abs(ref).max()
    exe = m.predict(Xte[:8], fhe="execute")
    np.testing.assert_allclose(exe, sim[:8], rtol=1e-3, atol=1e-3 * np.abs(sim).max())


def test_packed_torch_network_poly2(data):
    pytest.importorskip("torch")
    from ckksml.nn import Poly2
    from ckksml.torch import NeuralNetClassifier

    Xtr, Xte, ytr, _ = data["binary"]
    m = NeuralNetClassifier(module__n_layers=3, module__n_hidden_neurons_multiplier=0.5,
                            module__activation_function=Poly2, max_epochs=30, random_state=0,
                            packing="neuron", ckks_params=FAST).fit(Xtr, ytr)
    m.compile(np.vstack([Xtr, Xte]))
    ref = m.sklearn_model_.decision_function(Xte)
    np.testing.assert_allclose(m.decision_function(Xte, fhe="simulate"), ref, rtol=1e-6, atol=1e-6 * np.abs(ref).max())
    assert np.array_equal(m.predict(Xte[:6], fhe="execute"), m.predict(Xte[:6], fhe="simulate"))



# ---------------------------------------------------------------------------------- remaining families
def test_categorical_nb_exact():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 3, 300)
    X = np.stack([(y + rng.integers(0, 3, 300)) % 4, rng.integers(0, 5, 300), (2 * y + rng.integers(0, 2, 300)) % 6], 1)
    Xtr, Xte, ytr, _yte = X[:220], X[220:], y[:220], y[220:]
    m = cs.CategoricalNB(ckks_params=FAST).fit(Xtr, ytr)
    m.compile(Xtr)
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.sklearn_model_.predict(Xte))
    np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model_.predict_proba(Xte), rtol=1e-6)
    assert np.array_equal(m.predict(Xte[:8], fhe="execute"), m.sklearn_model_.predict(Xte[:8]))


@pytest.mark.parametrize("kernel", ["rbf", "rbf_ard", "dot", "rbf_white"])
def test_gaussian_process_mean(kernel, data):
    from sklearn.gaussian_process import kernels as K

    Xtr, Xte, ytr, yte = data["reg"]
    Xtr, ytr = Xtr[:100], ytr[:100]
    kern = {"rbf": K.ConstantKernel(1.0) * K.RBF(3.0), "rbf_ard": K.ConstantKernel(1.0) * K.RBF(np.full(10, 3.0), length_scale_bounds=(0.5, 1e3)),
            "dot": K.DotProduct(1.0) + K.WhiteKernel(1.0),
            "rbf_white": K.ConstantKernel(1.0) * K.RBF(3.0) + K.WhiteKernel(0.5)}[kernel]
    m, Xte = _fit_compile(cs.GaussianProcessRegressor, {"kernel": kern, "normalize_y": True, "random_state": 0},
                          (Xtr, Xte, ytr, yte))
    ref = m.sklearn_model_.predict(Xte)
    tol = 1e-7 * np.abs(ref).max() if kernel == "dot" else 2e-3 * np.abs(ref).max()
    np.testing.assert_allclose(m.predict(Xte, fhe="simulate"), ref, atol=tol)
    if kernel == "rbf_ard":
        exe = m.predict(Xte[:8], fhe="execute")
        np.testing.assert_allclose(exe, m.predict(Xte[:8], fhe="simulate"), rtol=1e-3, atol=1e-3 * np.abs(ref).max())


@too_deep_for_seal
def test_kneighbors_regressor(data):
    Xtr, Xte, ytr, yte = data["reg"]
    Xtr, ytr = Xtr[:40], ytr[:40]
    m, Xte = _fit_compile(cs.KNeighborsRegressor, {"n_neighbors": 5}, (Xtr, Xte[:20], ytr, yte[:20]))
    ref = m.sklearn_model_.predict(Xte)
    sim = m.predict(Xte, fhe="simulate")
    assert np.abs(sim - ref).max() <= 2e-3 * np.abs(ytr - ytr.mean()).max()


def test_gaussian_process_classifier(data):
    from sklearn.gaussian_process import kernels as K

    Xtr, Xte, ytr, yte = data["small"]
    m, Xte = _fit_compile(cs.GaussianProcessClassifier, {"kernel": K.ConstantKernel(1.0) * K.RBF(2.0), "random_state": 0},
                          (Xtr[:120], Xte, ytr[:120], yte))
    dec = m.decision_function(Xte, fhe="simulate")
    np.testing.assert_allclose(dec, m.decision_function(Xte), atol=2e-3)
    assert (m.predict(Xte, fhe="simulate") == m.sklearn_model_.predict(Xte)).mean() >= 0.97


# ---------------------------------------------------------------- radius neighbours, label propagation, isotonic
def _fit_compile_xy(cls, kw, Xtr, Xte, ytr, calib=None):
    m = cls(**kw, ckks_params=FAST).fit(Xtr, ytr)
    m.compile(np.vstack([Xtr, Xte]) if calib is None else calib)
    return m


@too_deep_for_seal
def test_radius_neighbors_classifier(iris_data):
    Xtr, Xte, ytr, _ = iris_data
    m = _fit_compile_xy(cs.RadiusNeighborsClassifier, {"radius": 1.5, "outlier_label": "most_frequent"}, Xtr, Xte, ytr)
    sim = m.predict(Xte, fhe="simulate")
    ref = m.sklearn_model_.predict(Xte)
    assert (sim == ref).mean() >= 0.97
    np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model_.predict_proba(Xte), atol=0.05)
    assert np.array_equal(m.predict(Xte[:6], fhe="execute"), sim[:6])


@too_deep_for_seal
def test_radius_neighbors_regressor():
    Xtr, Xte, ytr, _ = diabetes_split()
    Xtr, ytr, Xte = Xtr[:60], ytr[:60], Xte[:30]
    m = _fit_compile_xy(cs.RadiusNeighborsRegressor, {"radius": 3.0}, Xtr, Xte, ytr)
    sim, ref = m.predict(Xte, fhe="simulate"), m.sklearn_model_.predict(Xte)
    ok = ~np.isnan(ref)
    assert np.array_equal(np.isnan(sim), np.isnan(ref))
    close = np.abs(sim[ok] - ref[ok]) <= 2e-3 * np.abs(ytr - ytr.mean()).max()
    assert close.mean() >= 0.95       # samples at the radius boundary (inside the sign's eps band) may differ


@pytest.mark.parametrize("cls", [cs.LabelPropagation, cs.LabelSpreading])
def test_label_propagation(cls, iris_data):
    Xtr, Xte, ytr, _ = iris_data
    y = ytr.copy()
    y[::3] = -1                                      # unlabeled points
    m = _fit_compile_xy(cls, {"gamma": 1.0}, Xtr, Xte, y)
    assert (m.predict(Xte, fhe="simulate") == m.sklearn_model_.predict(Xte)).mean() >= 0.97
    np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model_.predict_proba(Xte), atol=0.02)


def test_isotonic_regression():
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, 300)
    y = np.tanh(x) + 0.2 * rng.normal(size=300)
    Xtr, Xte = x[:240, None], x[240:, None]
    m = _fit_compile_xy(cs.IsotonicRegression, {"out_of_bounds": "clip"}, Xtr, Xte, y[:240], calib=Xtr)
    err = m.fhe_circuit_.describe()["max_error"]
    sim, ref = m.predict(Xte, fhe="simulate"), m.sklearn_model_.predict(Xte)
    assert np.abs(sim - ref).max() <= err * 1.01 + 1e-9
    np.testing.assert_allclose(m.predict(Xte[:8], fhe="execute"), sim[:8], atol=1e-3)
