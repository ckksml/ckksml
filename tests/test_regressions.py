"""Edge cases, one test per case, in simulation."""

import json
import warnings
import zipfile

import numpy as np
import pytest
from conftest import CHAIN_BASE, FAST, too_deep_for_seal
from sklearn import linear_model as lm
from sklearn import preprocessing as pre
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.naive_bayes import BernoulliNB

import ckksml.sklearn as cs
import ckksml.xgboost as cx
from ckksml import CKKSParams
from ckksml.ckks.approx import CKKSApproximationWarning
from ckksml.ckks.backend import NumpyBackend


def fc(cls, kw, X, y=None):
    m = cls(**kw, ckks_params=FAST).fit(X, y)
    m.compile(X)
    return m


# ------------------------------------------------------------------------------------ neighbours
@too_deep_for_seal
def test_knn_sign_argument_stays_in_range():
    """Small, well-separated training sets give a large eps: the tie offset keeps the comparison argument
    inside [-1, 1], so the votes stay finite and the labels match scikit-learn."""
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    m = fc(cs.KNeighborsClassifier, {"n_neighbors": 1}, X, y)
    np.testing.assert_array_equal(m.predict(X, fhe="simulate"), m.sklearn_model_.predict(X))
    assert np.all(np.isfinite(m.predict_proba(X, fhe="simulate")))


@too_deep_for_seal
def test_knn_vote_ties_go_to_smallest_class():
    X = np.array([[0.0], [1.0], [3.0], [4.0]])
    y = np.array([1, 1, 0, 0])
    m = fc(cs.KNeighborsClassifier, {"n_neighbors": 4, "fhe_output": "label"}, X, y)
    Q = np.array([[2.0], [0.5], [3.5]])
    np.testing.assert_array_equal(m.predict(Q, fhe="simulate"), m.sklearn_model_.predict(Q))


def test_radius_outlier_label_outside_classes():
    X = np.array([[0.0], [0.2], [1.0], [1.2]])
    y = np.array([0, 0, 1, 1])
    m = fc(cs.RadiusNeighborsClassifier, {"radius": 0.3, "outlier_label": -1}, X, y)
    Q = np.array([[0.1], [1.1], [0.6]])
    np.testing.assert_array_equal(m.predict(Q, fhe="simulate"), m.sklearn_model_.predict(Q))


def test_radius_outlier_class_probability():
    X = np.array([[0.0], [0.2], [1.0], [1.2]])
    y = np.array([0, 0, 1, 1])
    m = fc(cs.RadiusNeighborsClassifier, {"radius": 0.3, "outlier_label": 1}, X, y)
    Q = np.array([[0.1], [0.6]])
    np.testing.assert_allclose(m.predict_proba(Q, fhe="simulate"), m.sklearn_model_.predict_proba(Q), atol=1e-9)


# ------------------------------------------------------------------------------------ GP, isotonic, density
def test_gp_white_noise_scaled_and_classifier_label(binary_data):
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    from sklearn.gaussian_process.kernels import ConstantKernel as C

    Xtr, Xte, ytr, _ = binary_data
    Xtr, ytr = Xtr[:60, :4], ytr[:60]
    Xte = Xtr[:10]
    k = C(1.0) * RBF(2.0) + C(0.1) * WhiteKernel(0.5)
    g = fc(cs.GaussianProcessRegressor, {"kernel": k, "optimizer": None}, Xtr, ytr.astype(float))
    np.testing.assert_allclose(g.predict(Xte, fhe="simulate"), g.sklearn_model_.predict(Xte), atol=5e-3)
    with pytest.raises(ValueError, match="fhe_output='score'"):
        fc(cs.GaussianProcessClassifier, {"fhe_output": "label"}, Xtr, ytr)


def test_isotonic_out_of_bounds_nan():
    X = np.linspace(0, 1, 30)
    y = X ** 2
    m = cs.IsotonicRegression(ckks_params=FAST, input_margin=0.5).fit(X, y)
    m.compile(X.reshape(-1, 1))
    out = m.predict(np.array([-0.2, 0.5, 1.2]), fhe="simulate")
    assert np.isnan(out[0]) and np.isnan(out[2]) and abs(out[1] - 0.25) < 0.05


def test_kde_tophat_empty_ball_is_minus_inf():
    X = np.array([[0.0], [0.1], [2.0]])
    m = fc(cs.KernelDensity, {"kernel": "tophat", "bandwidth": 0.3, "input_margin": 1.0}, X)
    s = m.score_samples(np.array([[0.05], [1.0]]), fhe="simulate")
    ref = m.sklearn_model_.score_samples(np.array([[0.05], [1.0]]))
    assert np.isneginf(s[1]) and np.isneginf(ref[1]) and abs(s[0] - ref[0]) < 1e-6


# ------------------------------------------------------------------------------------ trees
def test_xgb_regressor_rejects_log_link():
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = rng.poisson(np.exp(0.5 * X[:, 0]))
    m = cx.XGBRegressor(objective="count:poisson", n_estimators=5, ckks_params=FAST).fit(X, y)
    with pytest.raises(ValueError, match="non-identity link"):
        m.compile(X)


def test_bagging_linear_repeated_features(regression_data):
    Xtr, Xte, ytr, _ = regression_data
    # Ridge: duplicated columns get a well-posed solution (least squares gives huge cancelling coefficients)
    m = fc(cs.BaggingRegressor, {"estimator": lm.Ridge(alpha=1e-3), "n_estimators": 6, "bootstrap_features": True,
                                 "random_state": 0}, Xtr, ytr)
    Q = Xtr[:40]                                   # inside the calibration box (no clipping)
    np.testing.assert_allclose(m.predict(Q, fhe="simulate"), m.sklearn_model_.predict(Q), rtol=1e-7, atol=1e-6)


def test_per_tree_output_shows_only_tree_starts(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    m = fc(cs.RandomForestClassifier, {"n_estimators": 3, "max_depth": 2, "fhe_output": "per_tree",
                                       "random_state": 0}, Xtr, ytr)
    prog, ctx = m.program_, m.fhe_circuit_.context
    X = prog.preprocess(Xte[:5])
    layout = prog.layout(ctx.slots, n_samples=len(X))
    B = NumpyBackend(ctx.slots)
    S = layout.S
    for g, vectors in enumerate(layout.pack(X)):
        outs = prog.forward(B, vectors, layout, g)
        k = 0
        for starts in layout.placement["tree_starts"]:
            allowed = np.zeros(ctx.slots, dtype=bool)
            for s0 in starts:
                allowed[s0 * S: s0 * S + S] = True
            for _ in range(prog.n_out):
                assert np.abs(np.asarray(outs[k])[~allowed]).max() < 1e-9
                k += 1


def test_single_leaf_trees_compile_and_predict():
    X = np.random.default_rng(0).normal(size=(50, 3))
    m = fc(cs.DecisionTreeRegressor, {}, X, np.full(50, 2.5))
    np.testing.assert_allclose(m.predict(X[:5], fhe="simulate"), 2.5, atol=1e-6)


def test_tree_label_ties_follow_sklearn(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    kw = {"n_estimators": 2, "max_depth": 1, "random_state": 3}
    lab = fc(cs.RandomForestClassifier, dict(kw, fhe_output="label"), Xtr, ytr)
    ref = fc(cs.RandomForestClassifier, dict(kw, fhe_output="score"), Xtr, ytr)
    np.testing.assert_array_equal(lab.predict(Xte, fhe="simulate"), ref.predict(Xte, fhe="simulate"))


# ------------------------------------------------------------------------------------ linear models
def test_binary_multinomial_logistic_probabilities(binary_data):
    if "multi_class" not in lm.LogisticRegression().get_params():
        pytest.skip("scikit-learn >= 1.8 has no multi_class: a binary logistic regression is always a sigmoid")
    Xtr, Xte, ytr, _ = binary_data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        m = fc(cs.LogisticRegression, {"multi_class": "multinomial", "max_iter": 500}, Xtr, ytr)
        p = fc(cs.LogisticRegression, {"multi_class": "multinomial", "max_iter": 500, "fhe_output": "proba"}, Xtr, ytr)
    Q = Xtr[:60]                                   # inside the calibration box (no clipping)
    ref = m.sklearn_model_.predict_proba(Q)
    np.testing.assert_allclose(m.predict_proba(Q, fhe="simulate"), ref, atol=1e-9)
    assert np.abs(p.predict_proba(Q, fhe="simulate") - ref).max() < 5e-3


def test_predict_proba_only_where_sklearn_has_it(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    m = fc(cs.RidgeClassifier, {}, Xtr, ytr)
    with pytest.raises(AttributeError):
        m.predict_proba(Xte, fhe="simulate")


def test_regression_output_shape_matches_sklearn(regression_data):
    Xtr, Xte, ytr, _ = regression_data
    m = fc(cs.LinearRegression, {}, Xtr, ytr.reshape(-1, 1))
    assert m.predict(Xte, fhe="simulate").shape == m.sklearn_model_.predict(Xte).shape == (len(Xte), 1)


def test_bernoulli_nb_unseen_active_feature():
    rng = np.random.default_rng(0)
    X = (rng.random((120, 5)) > 0.5).astype(float)
    X[:, 2] = 0.0                                  # never active in training
    y = rng.integers(0, 2, 120)
    m = fc(cs.BernoulliNB, {}, X, y)
    Q = X[:10].copy()
    Q[:, 2] = 1.0
    np.testing.assert_allclose(m.predict_proba(Q, fhe="simulate"), m.sklearn_model_.predict_proba(Q), atol=1e-9)


def test_multiclass_softmax_is_guaranteed_or_warns(multiclass_data):
    Xtr, Xte, ytr, _ = multiclass_data
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m = fc(cs.LogisticRegression, {"fhe_output": "proba", "max_iter": 500, "C": 0.05}, Xtr, ytr)
    warned = any(issubclass(w.category, CKKSApproximationWarning) and "softmax" in str(w.message) for w in rec)
    box = m.program_.box
    corners = np.where(np.random.default_rng(0).random((40, Xtr.shape[1])) < 0.5, box.lo, box.hi)
    p = m.predict_proba(corners, fhe="simulate")
    if not warned:          # guaranteed intervals: correct on every input of the box
        assert np.abs(p - m.sklearn_model_.predict_proba(corners)).max() < 2e-2


def test_fixedmanual_is_refused():
    with pytest.raises(ValueError):
        CKKSParams(scaling_technique="FIXEDMANUAL")


def test_client_meta_has_no_value_bound(binary_data, tmp_path):
    from ckksml.deployment import FHEModelDev

    Xtr, _, ytr, _ = binary_data
    m = fc(cs.LogisticRegression, {}, Xtr, ytr)
    FHEModelDev(tmp_path / "d", m).save()
    with zipfile.ZipFile(tmp_path / "d" / "client.zip") as z:
        meta = json.loads(z.read("meta.json"))
    assert "max_abs_value_bound" not in meta["params"]


# ------------------------------------------------------------------------------------ pipelines and transformers
def test_pipeline_applies_final_input_transform():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    X[rng.random(X.shape) < 0.05] = np.nan
    y = (np.nan_to_num(X[:, 0]) > 0).astype(int)
    m = cs.Pipeline(steps=[("imp", SimpleImputer()), ("nb", BernoulliNB(binarize=0.3))], ckks_params=FAST).fit(X, y)
    m.compile(X)
    np.testing.assert_allclose(m.predict_proba(X[:20], fhe="simulate"), m.sklearn_model_.predict_proba(X[:20]),
                               atol=1e-9)
    bad = cs.Pipeline(steps=[("sc", pre.StandardScaler()), ("nb", BernoulliNB())], ckks_params=FAST).fit(
        np.nan_to_num(X), y)
    with pytest.raises(ValueError, match="client-side steps only"):
        bad.compile(np.nan_to_num(X))


@pytest.mark.parametrize("cls,kw", [(cs.Binarizer, {"threshold": 0.0}),
                                    (cs.KBinsDiscretizer, {"n_bins": 4, "strategy": "quantile", "encode": "ordinal"})])
def test_step_maps_on_integer_data(cls, kw):
    X = np.random.default_rng(0).poisson(1.5, size=(200, 3)).astype(float)
    m = fc(cls, kw, X)
    ref = m.transform(X[:60])
    assert np.abs(m.transform(X[:60], fhe="simulate") - ref).max() < 0.05


def test_normalizer_warns_when_box_contains_zero():
    X = np.random.default_rng(0).normal(size=(100, 3))
    with pytest.warns(CKKSApproximationWarning, match="no positive lower bound"):
        fc(cs.Normalizer, {}, X)


def test_classifier_chain_method_checked(multiclass_data):
    Xtr, _, ytr, _ = multiclass_data
    Y = np.stack([ytr == 0, ytr == 1], 1).astype(int)
    with pytest.raises(ValueError, match="chain_method"):
        fc(cs.ClassifierChain, {CHAIN_BASE: lm.LogisticRegression(max_iter=300),
                                "chain_method": "decision_function"}, Xtr, Y)


def test_linear_kernel_range_ignores_gamma():
    from ckksml.programs.featuremap import KernelMap

    S = np.array([[1.0, -2.0], [0.5, 3.0]])
    lo, hi = np.array([-1.0, -1.0]), np.array([2.0, 1.0])
    alo, ahi = KernelMap.arg_range(S, "linear", 0.25, 1.0, lo, hi)
    P = np.array([[a, b] for a in (lo[0], hi[0]) for b in (lo[1], hi[1])])
    np.testing.assert_allclose(alo, (P @ S.T).min(0))
    np.testing.assert_allclose(ahi, (P @ S.T).max(0))


def test_kernel_pca_keeps_zero_components(multiclass_data):
    Xtr = multiclass_data[0][:, :3]
    m = fc(cs.KernelPCA, {"kernel": "linear", "n_components": 5}, Xtr)
    ref = m.transform(Xtr[:10])
    out = m.transform(Xtr[:10], fhe="simulate")
    assert out.shape == ref.shape == (10, 5)
    np.testing.assert_allclose(out, ref, atol=1e-6 * max(1.0, np.abs(ref).max()))


def test_spline_sources_with_many_knots():
    from ckksml.sklearn.transformers import _elementwise_sources

    X = np.random.default_rng(0).uniform(-1, 1, size=(300, 2))
    t = pre.SplineTransformer(n_knots=150).fit(X)
    src = _elementwise_sources(t, np.zeros(2), X.min(0), X.max(0))
    n = t.n_features_out_ // 2
    np.testing.assert_array_equal(src, np.repeat([0, 1], n))


def test_dictionary_learning_uses_alpha(multiclass_data):
    Xtr = multiclass_data[0]
    m = fc(cs.DictionaryLearning, {"n_components": 4, "alpha": 0.1, "transform_algorithm": "threshold",
                                   "random_state": 0, "max_iter": 50}, Xtr)
    ref = m.transform(Xtr[:20])
    assert np.abs(m.transform(Xtr[:20], fhe="simulate") - ref).max() < 0.05 * max(1.0, np.abs(ref).max())


def test_activation_parameters_are_kept():
    pytest.importorskip("torch")
    import torch.nn as nn

    from ckksml.ckks.approx import get_function
    from ckksml.nn import describe_activation

    x = np.linspace(-3, 3, 13)
    for mod in (nn.ELU(alpha=3.0), nn.CELU(alpha=0.5), nn.Softplus(beta=2.0, threshold=5.0), nn.GELU(approximate="tanh")):
        kind, name, _ = describe_activation(mod)
        import torch

        ref = mod(torch.tensor(x)).numpy()
        np.testing.assert_allclose(get_function(name)(x), ref, atol=1e-6)


def test_affine_check_on_the_input_box():
    from sklearn.pipeline import make_pipeline

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(80, 2))
    y = X.sum(1)
    sk = make_pipeline(pre.PolynomialFeatures(2), pre.MinMaxScaler(clip=True), lm.LinearRegression())
    m = cs.Pipeline(steps=sk.steps, ckks_params=FAST, input_margin=0.5).fit(X, y)
    with pytest.raises(ValueError, match="not affine"):
        m.compile(X)


def test_knn_imputer_not_shipped_to_client():
    X = np.random.default_rng(0).normal(size=(60, 3))
    X[::7, 1] = np.nan
    y = (np.nan_to_num(X[:, 0]) > 0).astype(int)
    m = cs.Pipeline(steps=[("imp", KNNImputer()), ("lr", lm.LogisticRegression())], ckks_params=FAST).fit(X, y)
    with pytest.raises(ValueError, match="training rows"):
        m.compile(X)


def test_soft_voting_with_modified_huber(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    est = [("a", lm.LogisticRegression(max_iter=500)), ("b", lm.SGDClassifier(loss="modified_huber", random_state=0))]
    m = fc(cs.VotingClassifier, {"estimators": est, "voting": "soft"}, Xtr, ytr)
    Q = Xtr[:60]
    np.testing.assert_allclose(m.predict_proba(Q, fhe="simulate"), m.sklearn_model_.predict_proba(Q), atol=1e-9)


# ------------------------------------------------------------------ one module per library
def test_libraries_are_separate_modules():
    pytest.importorskip("torch")
    import ckksml.torch as ct
    import ckksml.xgboost as cx

    assert cx.XGBClassifier.__module__ == "ckksml.xgboost"
    assert ct.NeuralNetClassifier.__module__ == "ckksml.torch._neural_net"
    # each library only in its own module
    for name in ("XGBClassifier", "XGBRegressor", "NeuralNetClassifier", "NeuralNetRegressor"):
        assert not hasattr(cs, name) and name not in cs.__all__


def test_sklearn_module_needs_neither_xgboost_nor_torch():
    import subprocess
    import sys

    code = ("import sys\n"
            "class Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('torch', 'xgboost'):\n"
            "            raise ImportError('blocked: ' + name)\n"
            "sys.meta_path.insert(0, Block())\n"
            "import ckksml.sklearn as cs\n"
            "assert 'torch' not in sys.modules and 'xgboost' not in sys.modules\n"
            "names = {c.__name__ for c in cs.all_models()}\n"
            "assert 'LogisticRegression' in names and 'XGBClassifier' not in names\n"
            "m = cs.LogisticRegression().fit([[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1])\n"
            "print('ok')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr


# ------------------------------------------------------------------------------------ CKKS precision
def test_sign_stages_in_chebyshev_basis():
    """Sign stages run as Chebyshev series on [-1, 1] (much smaller CKKS error than the power basis, whose
    coefficients cancel); same values and same depth as the power-basis polynomial."""
    from numpy.polynomial import chebyshev as C

    from ckksml.ckks.approx import SignApprox, cheb_unit_depth, poly_depth, power_to_cheb
    from ckksml.ckks.backend import DepthTracker, Tracked

    s = SignApprox.design(1e-3, tol=1e-2)
    x = np.linspace(-1, 1, 1001)
    for c in s.stages:
        oc = power_to_cheb(c)
        assert max(abs(v) for v in oc) < 3                    # the power basis reaches ~110
        np.testing.assert_allclose(C.chebval(x, [oc[0] / 2] + oc[1:]), np.polynomial.polynomial.polyval(x, c),
                                   atol=1e-12)
        assert cheb_unit_depth(len(c) - 1) <= poly_depth(len(c) - 1)
    B = NumpyBackend(len(x))
    np.testing.assert_array_equal(B.sign(x, s), s(x))
    T = DepthTracker(slots=8)
    assert T.sign(Tracked(0), s).depth == s.depth()
    assert B.ops and all(k.startswith("cheb_unit") for k in B.ops)


def test_polynomial_count_sketch_bound_holds_and_is_tight():
    """The value bound of PolynomialCountSketch holds and is tight enough for 128-bit parameters."""
    from ckksml.programs.featuremap import SketchMap

    rng = np.random.default_rng(0)
    d, m, deg = 13, 50, 2
    L = np.zeros((deg, m, d))
    for k in range(deg):
        L[k, rng.integers(0, m, d), np.arange(d)] = rng.choice([-1.0, 1.0], d)
    sk = SketchMap(L, d)
    lo, hi = -np.ones(d) * 3, np.ones(d) * 3
    X = np.vstack([np.where(rng.random((2000, d)) < 0.5, lo, hi), lo + (hi - lo) * rng.random((2000, d))])
    B = NumpyBackend(len(X))
    out = sk.apply(B, [X[:, j] for j in range(d)])
    observed = max(float(np.abs(o).max()) for o in out)
    assert observed <= sk.bound(lo, hi) <= 2 * (3 * d) ** deg


@pytest.mark.parametrize("cls", [cs.StandardScaler, cs.MinMaxScaler, cs.PolynomialFeatures])
def test_exact_transformers_do_not_clip_nearby_inputs(cls):
    """Exact transformers widen their range like linear scores: a sample just outside the calibration range is
    transformed exactly, not clipped."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    m = fc(cls, {}, X)
    Z = X.max(axis=0, keepdims=True) + 0.5 * (X.max(axis=0) - X.min(axis=0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # no CKKSInputRangeWarning
        np.testing.assert_allclose(m.transform(Z, fhe="simulate"), m.sklearn_model_.transform(Z), atol=1e-9)


def test_clip_only_affine_transformer_keeps_calibration_range():
    """MinMaxScaler(clip=True) is affine on the calibration range only: it keeps that range and clips."""
    X = np.random.default_rng(1).normal(size=(60, 3))
    m = fc(cs.MinMaxScaler, {"clip": True}, X)
    np.testing.assert_allclose(m.program_.box.lo, X.min(axis=0))
    Z = X.max(axis=0, keepdims=True) + 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(m.transform(Z, fhe="simulate"), m.sklearn_model_.transform(Z), atol=1e-9)


def test_pipeline_with_unfitted_ckksml_steps():
    """make_pipeline(StandardScaler(), ckksml LogisticRegression()) compiles: an unfitted ckksml step is replaced
    by the scikit-learn estimator it wraps."""
    from sklearn.datasets import load_breast_cancer

    X, y = load_breast_cancer(return_X_y=True)
    for steps in ((pre.StandardScaler(), cs.LogisticRegression(C=0.5, max_iter=1000)),
                  (cs.StandardScaler(), cs.LogisticRegression(C=0.5, max_iter=1000))):
        m = cs.make_pipeline(*steps, ckks_params=FAST).fit(X, y)
        assert type(m.sklearn_model_.steps[-1][1]).__module__.startswith("sklearn.")
        assert m.sklearn_model_.steps[-1][1].C == 0.5
        m.compile(X)
        np.testing.assert_array_equal(m.predict(X[:20], fhe="simulate"), m.predict(X[:20]))
        m2 = cs.Pipeline(steps=[("sc", steps[0]), ("lr", steps[1])], ckks_params=FAST).fit(X, y)
        m2.compile(X)
        np.testing.assert_array_equal(m2.predict(X[:20], fhe="simulate"), m2.predict(X[:20]))



def test_sklearn_pipeline_does_not_import_torch_or_xgboost():
    """A pipeline of scikit-learn steps imports neither ckksml.torch nor ckksml.xgboost (PyTorch and XGBoost take
    about 190 MB and seconds to load)."""
    import subprocess
    import sys

    code = ("import sys, numpy as np\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "import ckksml.sklearn as cs\n"
            "from ckksml import CKKSParams\n"
            "X = np.random.default_rng(0).normal(size=(60, 4)); y = (X[:, 0] > 0).astype(int)\n"
            "m = cs.make_pipeline(StandardScaler(), LogisticRegression(),\n"
            "                     ckks_params=CKKSParams.insecure_test(ring_dim=1 << 12)).fit(X, y)\n"
            "m.compile(X)\n"
            "print(sorted(k for k in ('torch', 'xgboost') if k in sys.modules))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "[]"
