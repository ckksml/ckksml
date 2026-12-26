"""Correctness of tree models (DT / RF / XGB), bit-exact comparisons and every fhe_output mode."""

import numpy as np
import pytest
from conftest import FAST, SEAL_DEFAULT, too_deep_for_seal

import ckksml.sklearn as cs
import ckksml.xgboost as cx
from ckksml.programs.trees import extract_sklearn, extract_xgboost

N_EXEC = 12


def _agree(a, b):
    return float(np.mean(np.asarray(a) == np.asarray(b)))


@pytest.mark.parametrize("cls,kw", [
    (cs.DecisionTreeClassifier, {"max_depth": 4, "random_state": 0}),
    (cs.RandomForestClassifier, {"n_estimators": 5, "max_depth": 3, "random_state": 0}),
    (cx.XGBClassifier, {"n_estimators": 5, "max_depth": 3}),
])
def test_extraction_reproduces_model(cls, kw, binary_data):
    """The flattened leaf/path representation reproduces the original model exactly."""
    Xtr, Xte, ytr, _ = binary_data
    m = cls(n_bits=None, **kw).fit(Xtr, ytr)
    sk = m.sklearn_model_
    if cls is cx.XGBClassifier:
        spec = extract_xgboost(sk, "classification", Xtr)
        ref = sk.predict(Xte, output_margin=True).reshape(len(Xte), -1)
    else:
        spec = extract_sklearn(sk, "dt" if cls is cs.DecisionTreeClassifier else "rf", "classification")
        ref = sk.predict_proba(Xte)
    np.testing.assert_allclose(spec.evaluate(Xte), ref, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("cls,kw", [
    (cs.DecisionTreeClassifier, {"max_depth": 3, "random_state": 0}),
    (cs.RandomForestClassifier, {"n_estimators": 4, "max_depth": 3, "random_state": 0}),
    (cx.XGBClassifier, {"n_estimators": 4, "max_depth": 2}),
])
@pytest.mark.parametrize("output", ["per_tree", "score", "proba", "label"])
def test_tree_classifiers_bits(cls, kw, output, binary_data):
    if SEAL_DEFAULT and output == "label" and cls is not cs.DecisionTreeClassifier:
        pytest.skip("deeper than the SEAL backend allows")
    Xtr, Xte, ytr, _ = binary_data
    m = cls(ckks_params=FAST, n_bits=5, fhe_output=output, **kw).fit(Xtr, ytr)
    m.compile(Xtr)
    sim = m.predict(Xte, fhe="simulate")
    # quantized model == sklearn on the dequantized inputs, exactly (bit comparisons are exact)
    q = m.quantizer_
    Xq = q.dequant(q.quant(m.program_.preprocess(Xte)))
    assert _agree(sim, m.sklearn_model_.predict(Xq)) >= (0.98 if output == "label" else 1.0)
    exe = m.predict(Xte[:N_EXEC], fhe="execute")
    assert _agree(exe, sim[:N_EXEC]) == 1.0
    if output != "label":
        p_sim = m.predict_proba(Xte[:N_EXEC], fhe="simulate")
        p_exe = m.predict_proba(Xte[:N_EXEC], fhe="execute")
        assert np.abs(p_exe - p_sim).max() < 2e-3
        if output != "proba":
            np.testing.assert_allclose(p_sim, m.sklearn_model_.predict_proba(Xq[:N_EXEC]), atol=1e-6)


@pytest.mark.parametrize("cls,kw", [
    (cs.DecisionTreeRegressor, {"max_depth": 3, "random_state": 0}),
    (cs.RandomForestRegressor, {"n_estimators": 3, "max_depth": 3, "random_state": 0}),
    (cx.XGBRegressor, {"n_estimators": 4, "max_depth": 2}),
])
@pytest.mark.parametrize("output", ["per_tree", "score"])
def test_tree_regressors_bits(cls, kw, output, regression_data):
    Xtr, Xte, ytr, _ = regression_data
    m = cls(ckks_params=FAST, n_bits=5, fhe_output=output, **kw).fit(Xtr, ytr)
    m.compile(Xtr)
    q = m.quantizer_
    Xq = q.dequant(q.quant(m.program_.preprocess(Xte)))
    sim = m.predict(Xte, fhe="simulate")
    np.testing.assert_allclose(sim, m.sklearn_model_.predict(Xq), rtol=1e-5, atol=1e-4)
    exe = m.predict(Xte[:N_EXEC], fhe="execute")
    np.testing.assert_allclose(exe, sim[:N_EXEC], rtol=1e-3, atol=1e-2 * np.abs(ytr).max())


@too_deep_for_seal
def test_multiclass_trees(multiclass_data):
    Xtr, Xte, ytr, _ = multiclass_data
    for cls, kw in [(cs.RandomForestClassifier, {"n_estimators": 3, "random_state": 0}),
                    (cx.XGBClassifier, {"n_estimators": 3, "max_depth": 2})]:
        for output in ("score", "label"):
            m = cls(ckks_params=FAST, n_bits=4, fhe_output=output, **kw).fit(Xtr, ytr)
            m.compile(Xtr)
            sim = m.predict(Xte, fhe="simulate")
            assert _agree(sim, m.predict(Xte)) >= 0.85
            assert _agree(m.predict(Xte[:8], fhe="execute"), sim[:8]) == 1.0


@too_deep_for_seal
def test_float_mode_sign(binary_data):
    """n_bits=None: float thresholds with the composite-sign comparison."""
    Xtr, Xte, ytr, _ = binary_data
    m = cs.DecisionTreeClassifier(ckks_params=FAST, n_bits=None, max_depth=3, fhe_output="score",
                                  random_state=0).fit(Xtr, ytr)
    m.compile(Xtr)
    sim = m.predict(Xte, fhe="simulate")
    assert _agree(sim, m.sklearn_model_.predict(m.program_.preprocess(Xte))) >= 0.97
    assert _agree(m.predict(Xte[:6], fhe="execute"), sim[:6]) == 1.0

def test_clipping_never_changes_a_tree(binary_data):
    """Thresholds lie inside the calibration range, so a value beyond it takes the branch of the range's
    end: clipping is exact and does not warn."""
    import warnings

    from ckksml import CKKSInputRangeWarning

    Xtr, Xte, ytr, _ = binary_data
    m = cs.DecisionTreeClassifier(ckks_params=FAST, max_depth=3, random_state=0).fit(Xtr, ytr)
    m.compile(Xtr)
    assert m.program_.clip_is_exact
    X = np.vstack([Xte[:4], Xtr.max(0) + 10.0, Xtr.min(0) - 10.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", CKKSInputRangeWarning)
        sim = m.predict(X, fhe="simulate")
    sk = m.sklearn_model_
    np.testing.assert_array_equal(sk.predict(X), sk.predict(np.clip(X, m.program_.box.lo, m.program_.box.hi)))
    np.testing.assert_array_equal(sim[4:], sk.predict(X[4:]))


@pytest.mark.parametrize("name", ["DecisionTreeClassifier", "RandomForestClassifier", "HistGradientBoostingClassifier"])
def test_categorical_splits_are_refused(name):
    """A categorical split is a set of categories, not a threshold: compiling it would give wrong labels."""
    cls = getattr(cs, name)
    if "categorical_features" not in cls().get_params():
        pytest.skip("trees take categorical_features from scikit-learn 1.10 on")
    rng = np.random.default_rng(0)
    X = np.c_[rng.integers(0, 8, 300), rng.normal(size=300)].astype(float)
    y = np.isin(X[:, 0], [1, 4, 6]).astype(int)
    model = cls(max_depth=3, categorical_features=[0]).fit(X, y)
    assert (model.predict(X) == y).mean() > 0.95        # the model in the clear works
    with pytest.raises(ValueError, match="OneHotEncoder"):
        model.compile(X)
