"""Correctness of all linear models in every fhe_output mode.

For each model we check three things:
  1. simulate  ~ scikit-learn   (the polynomial program is a faithful model)
  2. execute   ~ simulate       (the encrypted run equals the simulation up to CKKS noise)
  3. the estimator API (fit / compile / predict(fhe=...) / predict_proba / decision_function)
"""

import numpy as np
import pytest
from conftest import FAST

import ckksml.sklearn as cs

N_EXEC = 40  # samples run under real encryption per test (insecure ring: fast)


def _agree(a, b):
    return float(np.mean(np.asarray(a) == np.asarray(b)))


REGRESSORS = [cs.LinearRegression, cs.Ridge, cs.Lasso, cs.ElasticNet, cs.SGDRegressor, cs.LinearSVR]


@pytest.mark.parametrize("cls", REGRESSORS)
@pytest.mark.parametrize("packing", ["feature", "sample"])
def test_linear_regressors(cls, packing, regression_data):
    Xtr, Xte, ytr, _ = regression_data
    kw = {"alpha": 0.01} if cls in (cs.Lasso, cs.ElasticNet) else {}
    m = cls(ckks_params=FAST, packing=packing, **kw).fit(Xtr, ytr)
    m.compile(Xtr)
    ref = m.predict(Xte)
    sim = m.predict(Xte, fhe="simulate")
    exe = m.predict(Xte[:N_EXEC], fhe="execute")
    # clipping to the training box is the only difference from sklearn in score mode
    inside = np.all((Xte >= Xtr.min(0)) & (Xte <= Xtr.max(0)), axis=1)
    np.testing.assert_allclose(sim[inside], ref[inside], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(exe, sim[:N_EXEC], rtol=1e-4, atol=1e-3 * np.abs(sim).max())


def test_multi_output_regression(regression_data):
    Xtr, Xte, ytr, _ = regression_data
    Y = np.stack([ytr, -2 * ytr + 3], axis=1)
    m = cs.LinearRegression(ckks_params=FAST).fit(Xtr, Y)
    m.compile(Xtr)
    exe = m.predict(Xte[:10], fhe="execute")
    np.testing.assert_allclose(exe, m.predict(Xte[:10], fhe="simulate"), rtol=1e-4, atol=1e-2)
    assert exe.shape == (10, 2)


@pytest.mark.parametrize("cls,kw", [(cs.LogisticRegression, {}), (cs.LinearSVC, {}),
                                    (cs.SGDClassifier, {"loss": "log_loss", "random_state": 0})])
def test_binary_classifiers_score(cls, kw, binary_data):
    Xtr, Xte, ytr, yte = binary_data
    m = cls(ckks_params=FAST, **kw).fit(Xtr, ytr)
    m.compile(Xtr)
    assert _agree(m.predict(Xte, fhe="simulate"), m.predict(Xte)) >= 0.98
    exe = m.decision_function(Xte[:N_EXEC], fhe="execute")
    np.testing.assert_allclose(exe, m.decision_function(Xte[:N_EXEC], fhe="simulate"), atol=1e-3)
    assert _agree(m.predict(Xte[:N_EXEC], fhe="execute"), m.predict(Xte[:N_EXEC], fhe="simulate")) == 1.0


def test_logreg_proba_encrypted(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    m = cs.LogisticRegression(ckks_params=FAST, fhe_output="proba").fit(Xtr, ytr)
    m.compile(Xtr)
    # approximation error alone: compare with sklearn on the *clipped* inputs the program sees
    p_ref = m.sklearn_model_.predict_proba(m.program_.preprocess(Xte))
    p_sim = m.predict_proba(Xte, fhe="simulate")
    assert np.abs(p_sim - p_ref).max() < 1e-3          # approx_tol=1e-3 on the guaranteed (box) range
    p_exe = m.predict_proba(Xte[:N_EXEC], fhe="execute")
    assert np.abs(p_exe - p_sim[:N_EXEC]).max() < 1e-3
    assert _agree(m.predict(Xte, fhe="simulate"), m.predict(Xte)) >= 0.98
    with pytest.raises(ValueError):
        m.decision_function(Xte, fhe="simulate")


@pytest.mark.parametrize("cls", [cs.LogisticRegression, cs.LinearSVC])
def test_binary_label_encrypted(cls, binary_data):
    Xtr, Xte, ytr, _ = binary_data
    m = cls(ckks_params=FAST, fhe_output="label").fit(Xtr, ytr)
    m.compile(Xtr)
    sim = m.predict(Xte, fhe="simulate")
    assert _agree(sim, m.predict(Xte)) >= 0.98
    raw = m._raw_predict(Xte[:N_EXEC], "execute")[:, 0]
    # decrypted values are (almost) exactly 0/1
    assert np.mean(np.minimum(np.abs(raw), np.abs(raw - 1)) < 0.05) >= 0.95
    assert _agree(m.predict(Xte[:N_EXEC], fhe="execute"), sim[:N_EXEC]) == 1.0


def test_multiclass_score_and_proba(multiclass_data):
    Xtr, Xte, ytr, _ = multiclass_data
    m = cs.LogisticRegression(ckks_params=FAST).fit(Xtr, ytr)
    m.compile(Xtr)
    np.testing.assert_allclose(m.predict_proba(Xte[:20], fhe="execute"), m.predict_proba(Xte[:20], fhe="simulate"),
                               atol=1e-4)
    mp = cs.LogisticRegression(ckks_params=FAST, fhe_output="proba", approx_tol=1e-3).fit(Xtr, ytr)
    mp.compile(Xtr)
    p_sim = mp.predict_proba(Xte, fhe="simulate")
    assert np.abs(p_sim - mp.predict_proba(Xte)).max() < 0.05
    assert _agree(mp.predict(Xte, fhe="simulate"), mp.predict(Xte)) >= 0.97
    p_exe = mp.predict_proba(Xte[:10], fhe="execute")
    assert np.abs(p_exe - p_sim[:10]).max() < 5e-3


@pytest.mark.parametrize("packing", ["auto", "sample"])
def test_multiclass_proba_garbage_slots(packing, multiclass_data):
    """A multiclass softmax decrypts with padding slots: auto packing uses feature-major, forced sample-major
    masks the unused slots, and padding takes the box centre, so every slot stays inside the exp and 1/x
    ranges. The ring is large enough to leave padding slots."""
    from ckksml import CKKSParams

    Xtr, Xte, ytr, _ = multiclass_data
    m = cs.LogisticRegression(ckks_params=CKKSParams.insecure_test(ring_dim=1 << 13).to_dict(), fhe_output="proba",
                              packing=packing).fit(Xtr, ytr)
    m.compile(Xtr)
    p_exe = m.predict_proba(Xte[:5], fhe="execute")
    np.testing.assert_allclose(p_exe, m.predict_proba(Xte[:5], fhe="simulate"), atol=5e-3)
    assert np.allclose(p_exe.sum(axis=1), 1.0, atol=1e-2)


def test_large_values_fit_in_modulus_headroom(regression_data):
    """Values must stay below 2^(first_mod - scale - 1) to decrypt; with targets ~1e5 the compiler must
    pick a smaller scale (with the old fixed 50-bit choice decryption failed)."""
    from ckksml import CKKSParams

    Xtr, Xte, ytr, _ = regression_data
    m = cs.LinearRegression(ckks_params=CKKSParams.insecure_test(ring_dim=1 << 13).to_dict()).fit(Xtr, ytr * 1000)
    c = m.compile(Xtr).fhe_circuit_
    d = c.describe()
    assert d["scaling_mod_size"] <= 60 - int(np.ceil(np.log2(d["max_abs_value_bound"] * 4))) - 1
    exe = m.predict(Xte[:10], fhe="execute")
    np.testing.assert_allclose(exe, m.predict(Xte[:10], fhe="simulate"), rtol=1e-4)


def test_regressor_accepts_fhe_output(regression_data):
    Xtr, _, ytr, _ = regression_data
    m = cs.Ridge(fhe_output="score", ckks_params=FAST).fit(Xtr, ytr)
    m.compile(Xtr)
    with pytest.raises(ValueError):
        cs.Ridge(fhe_output="label", ckks_params=FAST).fit(Xtr, ytr).compile(Xtr)


def test_multiclass_label(iris_data):
    Xtr, Xte, ytr, _ = iris_data
    m = cs.LogisticRegression(ckks_params=FAST, fhe_output="label").fit(Xtr, ytr)
    m.compile(Xtr)
    sim = m.predict(Xte, fhe="simulate")
    assert _agree(sim, m.predict(Xte)) >= 0.97
    assert _agree(m.predict(Xte[:15], fhe="execute"), sim[:15]) == 1.0


@pytest.mark.parametrize("cls,data", [(cs.PoissonRegressor, "count_data"), (cs.GammaRegressor, "positive_data"),
                                      (cs.TweedieRegressor, "positive_data")])
@pytest.mark.parametrize("output", ["score", "prediction"])
def test_glm(cls, data, output, request):
    Xtr, Xte, ytr, _ = request.getfixturevalue(data)
    kw = {"power": 1.5} if cls is cs.TweedieRegressor else {}
    m = cls(ckks_params=FAST, fhe_output=output, **kw).fit(Xtr, ytr)
    m.compile(Xtr)
    ref = m.predict(Xte)
    sim = m.predict(Xte, fhe="simulate")
    inside = np.all((Xte >= Xtr.min(0)) & (Xte <= Xtr.max(0)), axis=1)
    np.testing.assert_allclose(sim[inside], ref[inside], rtol=5e-4)
    exe = m.predict(Xte[:N_EXEC], fhe="execute")
    np.testing.assert_allclose(exe, sim[:N_EXEC], rtol=2e-3)


def test_from_sklearn_and_params(binary_data):
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression as SkLR

    Xtr, Xte, ytr, _ = binary_data
    sk = SkLR(C=0.5, max_iter=500).fit(Xtr, ytr)
    m = cs.LogisticRegression.from_sklearn_model(sk, Xtr, ckks_params=FAST)
    assert m.C == 0.5 and m.max_iter == 500
    np.testing.assert_allclose(m.coef_, sk.coef_)
    assert _agree(m.predict(Xte, fhe="simulate"), sk.predict(Xte)) >= 0.98
    c = clone(m)
    assert c.get_params()["C"] == 0.5 and c.ckks_params == FAST


def test_depth_and_rotations_are_minimal(binary_data):
    Xtr, _, ytr, _ = binary_data
    m = cs.LogisticRegression(ckks_params=FAST, packing="feature").fit(Xtr, ytr)
    c = m.compile(Xtr).fhe_circuit_
    assert c.context.rotations == []                      # feature-major: no rotation keys at all
    assert c.describe()["program_depth"] == 1             # one weighted sum
    m2 = cs.LogisticRegression(ckks_params=FAST, packing="sample").fit(Xtr, ytr)
    c2 = m2.compile(Xtr).fhe_circuit_
    assert c2.context.rotations == [1, 2, 4, 8, 16]       # log2(32) rotations for 30 features

# ---------------------------------------------------------------------------------------- input range
def test_score_mode_is_exact_outside_the_calibration_range(regression_data, binary_data):
    """fhe_output="score" approximates nothing, so inputs beyond the calibration range are not clipped
    (up to SCORE_RANGE_SLACK widths) and match scikit-learn."""
    import warnings

    from ckksml import CKKSInputRangeWarning

    for (Xtr, Xte, ytr, _), cls in ((regression_data, cs.Ridge), (binary_data, cs.LogisticRegression)):
        m = cls(ckks_params=FAST).fit(Xtr, ytr)
        m.compile(Xtr)
        width = Xtr.max(0) - Xtr.min(0)
        X = np.vstack([Xte[:5], Xtr.max(0) + 0.5 * width, Xtr.min(0) - 0.9 * width])
        with warnings.catch_warnings():
            warnings.simplefilter("error", CKKSInputRangeWarning)
            sim = m.predict(X, fhe="simulate") if cls is cs.Ridge else m.decision_function(X, fhe="simulate")
            exe = m.predict(X, fhe="execute") if cls is cs.Ridge else m.decision_function(X, fhe="execute")
        ref = m.predict(X) if cls is cs.Ridge else m.decision_function(X)
        np.testing.assert_allclose(sim, ref, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(exe, sim, rtol=1e-4, atol=1e-3 * np.abs(sim).max())


def test_clipping_is_reported(regression_data, binary_data):
    """Inputs clipped to the calibration range raise a CKKSInputRangeWarning (never silently)."""
    from ckksml import CKKSInputRangeWarning

    Xtr, Xte, ytr, _ = regression_data
    m = cs.Ridge(ckks_params=FAST).fit(Xtr, ytr)
    m.compile(Xtr)
    far = Xtr.max(0) + 5 * (Xtr.max(0) - Xtr.min(0))      # beyond the widened range of score mode
    with pytest.warns(CKKSInputRangeWarning, match="1 of 3 samples"):
        m.predict(np.vstack([Xte[:2], far]), fhe="simulate")

    Xtr, Xte, ytr, _ = binary_data
    m = cs.LogisticRegression(ckks_params=FAST, fhe_output="proba").fit(Xtr, ytr)   # sigmoid: range needed
    m.compile(Xtr)
    with pytest.warns(CKKSInputRangeWarning):
        m.predict_proba(np.vstack([Xte[:2], Xtr.max(0) + 0.1]), fhe="simulate")
