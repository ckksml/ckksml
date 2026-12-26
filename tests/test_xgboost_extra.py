"""XGBoost random forests (XGBRFClassifier / XGBRFRegressor) and XGBRanker: extraction, every fhe_output mode."""

import numpy as np
import pytest
import xgboost
from conftest import FAST, SEAL_DEFAULT, too_deep_for_seal
from sklearn.base import clone

import ckksml.xgboost as cx
from ckksml.programs.trees import extract_xgboost

N_EXEC = 6


def _agree(a, b):
    return float(np.mean(np.asarray(a) == np.asarray(b)))


def _dequant(m, X):
    q = m.quantizer_
    return q.dequant(q.quant(m.program_.preprocess(X)))


def _rank_data(regression_data):
    """Diabetes rows in queries of 20 (sorted qid), relevance labels 0..4."""
    Xtr, Xte, ytr, _ = regression_data
    rel = np.digitize(ytr, np.quantile(ytr, [0.2, 0.4, 0.6, 0.8]))
    return Xtr, Xte, rel, np.arange(len(Xtr)) // 20


@pytest.mark.parametrize("sk_cls,task,kw,data", [
    (xgboost.XGBRFClassifier, "classification", {}, "binary_data"),
    (xgboost.XGBRFClassifier, "classification", {}, "multiclass_data"),
    (xgboost.XGBRFRegressor, "regression", {}, "regression_data"),
    (xgboost.XGBClassifier, "classification", {"num_parallel_tree": 3}, "multiclass_data"),  # boosted forests
])
def test_extraction_reproduces_margins(sk_cls, task, kw, data, request):
    """Parallel trees are grouped by class within a round: the flattened trees reproduce the margins."""
    Xtr, Xte, ytr, _ = request.getfixturevalue(data)
    sk = sk_cls(n_estimators=4, max_depth=3, **kw).fit(Xtr, ytr)
    spec = extract_xgboost(sk, task, Xtr)
    # XGBoost adds the leaves in float32, ckksml in float64
    np.testing.assert_allclose(spec.evaluate(Xte), sk.predict(Xte, output_margin=True).reshape(len(Xte), -1),
                               rtol=1e-6, atol=1e-5)


def test_extraction_ranker(regression_data):
    Xtr, Xte, rel, qid = _rank_data(regression_data)
    sk = xgboost.XGBRanker(n_estimators=4, max_depth=3).fit(Xtr, rel, qid=qid)
    spec = extract_xgboost(sk, "regression", Xtr)
    np.testing.assert_allclose(spec.evaluate(Xte)[:, 0], sk.predict(Xte), rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("cls,sk_cls,data,fit_kw", [
    (cx.XGBRFClassifier, xgboost.XGBRFClassifier, "binary_data", {}),
    (cx.XGBRFRegressor, xgboost.XGBRFRegressor, "regression_data", {}),
    (cx.XGBRanker, xgboost.XGBRanker, "rank", {}),
])
def test_disable_equals_xgboost(cls, sk_cls, data, fit_kw, request, regression_data):
    """fhe='disable' is the XGBoost model trained on the quantized inputs, with the same parameters."""
    if data == "rank":
        Xtr, Xte, ytr, qid = _rank_data(regression_data)
        fit_kw = {"qid": qid}
    else:
        Xtr, Xte, ytr, _ = request.getfixturevalue(data)
    m = cls(n_estimators=4, max_depth=3, random_state=0).fit(Xtr, ytr, **fit_kw)
    q = m.quantizer_
    ref = sk_cls(**m.get_sklearn_params()).fit(q.dequant(q.quant(Xtr)), ytr, **fit_kw)
    np.testing.assert_allclose(m.predict(Xte), ref.predict(Xte), rtol=1e-6)


@pytest.mark.parametrize("output", ["per_tree", "score", "proba", "label"])
def test_rf_classifier_binary(output, binary_data):
    if output == "label" and SEAL_DEFAULT:
        pytest.skip("deeper than the SEAL backend allows on some platforms (24 or 25 levels)")
    Xtr, Xte, ytr, _ = binary_data
    m = cx.XGBRFClassifier(ckks_params=FAST, n_bits=5, fhe_output=output, n_estimators=4, max_depth=3).fit(Xtr, ytr)
    m.compile(Xtr)
    sim = m.predict(Xte, fhe="simulate")
    Xq = _dequant(m, Xte)
    assert _agree(sim, m.sklearn_model_.predict(Xq)) >= (0.98 if output == "label" else 1.0)
    assert _agree(m.predict(Xte[:N_EXEC], fhe="execute"), sim[:N_EXEC]) == 1.0
    if output != "label":
        p_sim = m.predict_proba(Xte[:N_EXEC], fhe="simulate")
        p_exe = m.predict_proba(Xte[:N_EXEC], fhe="execute")
        assert np.abs(p_exe - p_sim).max() < 2e-3
        tol = 1e-6 if output != "proba" else 2e-3
        np.testing.assert_allclose(p_sim, m.sklearn_model_.predict_proba(Xq[:N_EXEC]), atol=tol)


@pytest.mark.parametrize("output", ["per_tree", "score", "proba", "label"])
def test_rf_classifier_multiclass(output, multiclass_data):
    if output == "label" and SEAL_DEFAULT:
        pytest.skip("deeper than the SEAL backend allows")
    Xtr, Xte, ytr, _ = multiclass_data
    m = cx.XGBRFClassifier(ckks_params=FAST, n_bits=4, fhe_output=output, n_estimators=3, max_depth=2).fit(Xtr, ytr)
    m.compile(Xtr)
    sim = m.predict(Xte, fhe="simulate")
    Xq = _dequant(m, Xte)
    assert _agree(sim, m.sklearn_model_.predict(Xq)) >= (0.95 if output == "label" else 1.0)
    assert _agree(m.predict(Xte[:N_EXEC], fhe="execute"), sim[:N_EXEC]) == 1.0
    if output in ("per_tree", "score"):
        np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.sklearn_model_.predict_proba(Xq), atol=1e-6)


@pytest.mark.parametrize("output", ["per_tree", "score"])
def test_rf_regressor(output, regression_data):
    Xtr, Xte, ytr, _ = regression_data
    m = cx.XGBRFRegressor(ckks_params=FAST, n_bits=5, fhe_output=output, n_estimators=4, max_depth=3).fit(Xtr, ytr)
    m.compile(Xtr)
    sim = m.predict(Xte, fhe="simulate")
    np.testing.assert_allclose(sim, m.sklearn_model_.predict(_dequant(m, Xte)), rtol=1e-5, atol=1e-4)
    exe = m.predict(Xte[:N_EXEC], fhe="execute")
    np.testing.assert_allclose(exe, sim[:N_EXEC], rtol=1e-3, atol=1e-2 * np.abs(ytr).max())
    assert m.score(Xte, m.predict(Xte)) == pytest.approx(1.0)


@pytest.mark.parametrize("output", ["per_tree", "score"])
@pytest.mark.parametrize("groups", ["qid", "group"])
def test_ranker(output, groups, regression_data):
    Xtr, Xte, rel, qid = _rank_data(regression_data)
    fit_kw = {"qid": qid} if groups == "qid" else {"group": np.bincount(qid)}
    m = cx.XGBRanker(ckks_params=FAST, n_bits=5, fhe_output=output, n_estimators=4, max_depth=3).fit(Xtr, rel, **fit_kw)
    m.compile(Xtr)
    sim = m.predict(Xte, fhe="simulate")
    np.testing.assert_allclose(sim, m.sklearn_model_.predict(_dequant(m, Xte)), rtol=1e-5, atol=1e-5)
    exe = m.predict(Xte[:N_EXEC], fhe="execute")
    np.testing.assert_allclose(exe, sim[:N_EXEC], rtol=1e-3, atol=1e-2 * np.abs(sim).max())
    # the encrypted scores rank the documents of a query as XGBoost does on the quantized inputs
    ref = m.sklearn_model_.predict(_dequant(m, Xte[:20]))
    assert np.array_equal(np.argsort(-sim[:20], kind="stable"), np.argsort(-ref, kind="stable"))


def test_ranker_api(regression_data):
    Xtr, _, rel, _ = _rank_data(regression_data)
    m = cx.XGBRanker(n_estimators=2)
    import xgboost

    assert m.get_params()["objective"] == xgboost.XGBRanker().get_params()["objective"]   # XGBoost's default
    assert hasattr(m, "score") == hasattr(xgboost.XGBRanker(), "score")   # as the installed XGBoost
    with pytest.raises(ValueError, match=r"group.{1,4}or.{1,4}qid"):   # wording differs across XGBoost versions
        m.fit(Xtr, rel)
    for output in ("proba", "label"):
        r = cx.XGBRanker(n_estimators=2, fhe_output=output, ckks_params=FAST).fit(Xtr, rel, group=[len(Xtr)])
        with pytest.raises(ValueError, match="fhe_output"):
            r.compile(Xtr)


@too_deep_for_seal
def test_rf_api(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    p = cx.XGBRFClassifier().get_params()
    assert (p["n_estimators"], p["max_depth"], p["learning_rate"], p["subsample"]) == (20, 4, 1.0, 0.8)
    assert "objective" in p and "fhe_output" in p
    assert clone(cx.XGBRFRegressor(max_depth=2)).get_params()["max_depth"] == 2
    sk = xgboost.XGBRFClassifier(n_estimators=3, max_depth=2).fit(Xtr, ytr)
    m = cx.XGBRFClassifier.from_sklearn_model(sk, Xtr, n_bits=None, ckks_params=FAST, fhe_output="score")
    assert m.get_params()["n_estimators"] == 3
    assert _agree(m.predict(Xte, fhe="simulate"), sk.predict(m.program_.preprocess(Xte))) >= 0.97
