"""Behaviour scikit-learn users rely on: positional parameters, pickling, fitted state, clear errors,
the thread defaults of other libraries, and the protection of the client's secret key."""

import io
import os
import stat
import sys

import joblib
import numpy as np
import pytest
from conftest import FAST
from sklearn.datasets import load_breast_cancer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler as SkStandardScaler
from sklearn.utils.validation import check_is_fitted

import ckksml
import ckksml.sklearn as cs
from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer


@pytest.fixture(scope="module")
def data():
    X, y = load_breast_cancer(return_X_y=True)
    return SkStandardScaler().fit_transform(X[:, :8]), y


def test_positional_parameters_as_in_sklearn():
    assert cs.KMeans(3).n_clusters == 3
    pipe = cs.Pipeline([("scale", cs.StandardScaler()), ("lr", cs.LogisticRegression())])
    assert [name for name, _ in pipe.steps] == ["scale", "lr"]
    with pytest.raises(TypeError):
        cs.StandardScaler(False)     # keyword-only in scikit-learn too


def test_every_class_and_method_has_a_docstring():
    import inspect

    from ckksml.base import all_models
    missing = [cls.__name__ for cls in all_models() if "Documentation: https://ckksml.org" not in (cls.__doc__ or "")]
    assert not missing
    methods = ("fit", "compile", "keygen", "predict", "predict_proba", "decision_function", "transform",
               "score_samples")
    missing = [f"{cls.__name__}.{name}" for cls in all_models() for name in methods
               if hasattr(cls, name) and not inspect.getdoc(getattr(cls, name))]
    assert not missing
    assert "fhe :" in inspect.getdoc(cs.LogisticRegression.predict)


def test_fitted_state_for_sklearn(data):
    X, y = data
    model = cs.LogisticRegression(ckks_params=FAST)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    make_pipeline(SkStandardScaler(), model).fit(X, y)
    check_is_fitted(model)


def test_not_compiled_error(data):
    X, y = data
    model = cs.LogisticRegression(ckks_params=FAST).fit(X, y)
    for fhe in ("simulate", "execute"):
        with pytest.raises(ckksml.NotCompiledError, match="call compile"):
            model.predict(X[:2], fhe=fhe)
    assert issubclass(ckksml.NotCompiledError, AttributeError)


def test_compile_chains_like_fit(data):
    X, y = data
    model = cs.LogisticRegression(ckks_params=FAST)
    assert model.fit(X, y).compile(X) is model
    assert model.fit(X, y).compile(X).predict(X[:4], fhe="simulate").shape == (4,)
    with pytest.raises(ValueError, match="at least one sample"):
        model.compile(X[:0])
    with pytest.warns(UserWarning, match="calibrates the input range on 3 sample"):
        model.compile(X[:3])


def test_single_sample_hint(data):
    X, y = data
    model = cs.LogisticRegression(ckks_params=FAST).fit(X, y)
    model.compile(X)
    with pytest.raises(ValueError, match="reshape"):
        model.predict(X[0], fhe="simulate")
    with pytest.raises(ValueError, match="X has 3 features, but LogisticRegression is expecting 8 features"):
        model.predict(X[:2, :3], fhe="simulate")


@pytest.mark.parametrize("make", [
    lambda: cs.LogisticRegression(ckks_params=FAST),
    lambda: cs.RandomForestClassifier(ckks_params=FAST, n_estimators=3, max_depth=3, n_bits=4, random_state=0),
])
def test_pickle_compiled_model(make, data):
    X, y = data
    model = make().fit(X, y)
    model.compile(X)
    expected = model.predict(X[:16], fhe="execute")
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)
    loaded = joblib.load(buffer)
    np.testing.assert_array_equal(loaded.predict(X[:16], fhe="simulate"), expected)
    np.testing.assert_array_equal(loaded.predict(X[:16], fhe="execute"), expected)


@pytest.mark.skipif(sys.platform != "linux" or "OMP_NUM_THREADS" in os.environ,
                    reason="OpenMP runtime of the Linux build, with ckksml's default thread policy")
def test_openmp_default_is_restored_for_other_libraries():
    import ctypes

    from ckksml._threads import _available_cpus, current_threads
    from ckksml.ckks import available_backends, get_library

    if "openfhe" not in available_backends():
        pytest.skip("OpenFHE is not installed")
    get_library("openfhe")                          # the thread policy applies while OpenFHE loads
    assert "OMP_NUM_THREADS" not in os.environ      # set only while OpenFHE loads
    assert current_threads() == int(os.environ.get("CKKSML_NUM_THREADS", "1"))
    gomp = ctypes.CDLL("libgomp.so.1")
    if _available_cpus() > 1:        # PyTorch, when loaded, sets it to the number of physical cores
        assert gomp.omp_get_max_threads() > 1


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions")
def test_secret_key_is_private(data, tmp_path):
    X, y = data
    model = cs.LogisticRegression(ckks_params=FAST).fit(X, y)
    model.compile(X)
    FHEModelDev(tmp_path / "dep", model).save()
    client = FHEModelClient(tmp_path / "dep", key_dir=tmp_path / "keys")
    client.generate_private_and_evaluation_keys()
    mode = stat.S_IMODE(os.stat(tmp_path / "keys" / "secret_key.bin").st_mode)
    assert mode == 0o600


def test_malformed_payloads_are_rejected(data, tmp_path):
    X, y = data
    model = cs.LogisticRegression(ckks_params=FAST).fit(X, y)
    model.compile(X)
    FHEModelDev(tmp_path / "dep", model).save()
    client = FHEModelClient(tmp_path / "dep")
    request, keys = client.encrypt_serialize(X[:4]), client.get_serialized_evaluation_keys()
    server = FHEModelServer(tmp_path / "dep")
    for bad in (b"junk", request[:40], request[:-10], request + b"x"):
        with pytest.raises(ValueError):
            server.run(bad, keys)
    np.testing.assert_array_equal(client.predict(server.run(request, keys)), model.predict(X[:4]))


def test_optional_methods_follow_the_wrapped_model(data):
    X, y = data
    assert not hasattr(cs.RandomForestClassifier(), "decision_function")
    assert not hasattr(cs.SVC(), "predict_proba")
    assert hasattr(cs.SVC(probability=True), "predict_proba")
    assert hasattr(cs.GaussianProcessClassifier(), "decision_function")   # ckksml's own addition
    assert not hasattr(cs.LogisticRegression(), "transform")


def test_added_methods(data):
    X, y = data
    model = cs.LogisticRegression(ckks_params=FAST).fit(X, y)
    model.compile(X)
    np.testing.assert_allclose(model.predict_log_proba(X[:4], fhe="simulate"),
                               model.sklearn_model_.predict_log_proba(X[:4]), atol=1e-3)
    assert cs.KMeans(3, n_init=1, random_state=0).fit_transform(X).shape == (len(X), 3)
    forest = cs.RandomForestClassifier(n_estimators=2, max_depth=2, random_state=0).fit(X, y)
    assert forest.apply(X[:3]).shape == (3, 2)


def test_input_errors(data):
    from scipy import sparse

    X, y = data
    model = cs.LogisticRegression(ckks_params=FAST)
    with pytest.raises(TypeError, match="Sparse"):
        model.fit(sparse.csr_matrix(X), y)
    with pytest.raises(ValueError, match="Reshape"):
        model.fit(X[:, 0], y)
    with pytest.raises(ValueError, match="Complex"):
        model.fit(X.astype(complex), y)


@pytest.mark.parametrize("make", [
    lambda: cs.LogisticRegression(),
    lambda: cs.RandomForestClassifier(n_estimators=3),
    lambda: cs.StandardScaler(),
    lambda: cs.KMeans(n_clusters=3, n_init=1),
])
def test_sklearn_estimator_checks(make):
    from sklearn.utils.estimator_checks import check_estimator

    check_estimator(make(), on_skip=None)


def test_feature_names_as_in_sklearn(data):
    import pandas as pd

    X, y = data
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    model = cs.LogisticRegression(ckks_params=FAST).fit(df, y)
    assert list(model.feature_names_in_) == list(df.columns)
    model.compile(df)
    np.testing.assert_array_equal(model.predict(df[:8], fhe="simulate"), model.predict(df[:8]))
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        model.predict(X[:2])
    with pytest.raises(ValueError, match="feature names should match"):
        model.predict(df[df.columns[::-1]][:2])
    for cls in (cs.StandardScaler, cs.PCA, cs.KMeans):     # transformers inherit fit from a mixin
        assert list(cls(ckks_params=FAST).fit(df).feature_names_in_) == list(df.columns)
    plain = cs.LogisticRegression(ckks_params=FAST).fit(X, y)
    assert not hasattr(plain, "feature_names_in_")
    with pytest.warns(UserWarning, match="fitted without feature names"):
        plain.predict(df[:2])


def test_feature_names_out_and_pandas_output_as_in_sklearn(data):
    import pandas as pd
    import sklearn.decomposition
    import sklearn.feature_selection
    import sklearn.preprocessing

    X, y = data
    df = pd.DataFrame(X[:, :5], columns=[f"f{i}" for i in range(5)])
    cases = [("StandardScaler", sklearn.preprocessing, {}), ("MinMaxScaler", sklearn.preprocessing, {}),
             ("PolynomialFeatures", sklearn.preprocessing, {"degree": 2}),
             ("PCA", sklearn.decomposition, {"n_components": 2}),
             ("SelectKBest", sklearn.feature_selection, {"k": 2})]
    for name, module, kwargs in cases:
        ours = getattr(cs, name)(**kwargs, ckks_params=FAST).fit(df, y)
        ref = getattr(module, name)(**kwargs).fit(df, y)
        assert list(ours.get_feature_names_out()) == list(ref.get_feature_names_out()), name
    scaler = cs.StandardScaler(ckks_params=FAST).set_output(transform="pandas").fit(df).compile(df)
    for fhe in ("disable", "simulate"):
        out = scaler.transform(df[:4], fhe=fhe)
        assert isinstance(out, pd.DataFrame) and list(out.columns) == list(df.columns), fhe


def test_show_versions_reports_the_system_and_the_backends(capsys):
    import ckksml
    from ckksml.ckks.libraries import PREFERENCE, available_backends

    ckksml.show_versions()
    out = capsys.readouterr().out
    for section in ("System:", "Python dependencies:", "CKKS backends:"):
        assert section in out
    assert f"ckksml: {ckksml.__version__}" in out.replace("  ", " ")
    for name in PREFERENCE:
        line = next(line for line in out.splitlines() if line.strip().startswith(f"{name}:"))
        assert ("not installed" in line) == (name not in available_backends())
    assert "default:" in out


def test_show_versions_without_a_ckks_library(capsys, monkeypatch):
    import ckksml.ckks.libraries as libraries

    monkeypatch.delenv("CKKSML_BACKEND", raising=False)
    monkeypatch.setattr(libraries, "_installed", lambda name: False)
    ckksml.show_versions()
    out = capsys.readouterr().out
    assert "default: none: models compile for fhe='simulate' only" in out
    for name in libraries.PREFERENCE:
        assert f"{name}: not installed" in out


def test_python_m_ckksml_prints_the_report():
    import subprocess
    import sys

    run = subprocess.run([sys.executable, "-m", "ckksml"], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert "CKKS backends:" in run.stdout
