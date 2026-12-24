"""Transformers, pipelines, clustering, outlier detection and density estimation.

Exact programs must reproduce scikit-learn (transform, predict, scores); approximated ones must stay
within their approximation error. Encrypted execution is checked on one model per family."""

import numpy as np
import pytest
from conftest import FAST, too_deep_for_seal
from sklearn import decomposition
from sklearn import feature_selection as fs
from sklearn import preprocessing as pre
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.svm import SVC

import ckksml.sklearn as cs


def compiled(m, X, Xte):
    m.compile(np.vstack([X, Xte]))
    return m


# ---------------------------------------------------------------------------------- transformers
EXACT = [
    (cs.StandardScaler, {}), (cs.MinMaxScaler, {}), (cs.MaxAbsScaler, {}), (cs.RobustScaler, {}),
    (cs.PCA, {"n_components": 5}), (cs.PCA, {"n_components": 4, "whiten": True}), (cs.IncrementalPCA, {"n_components": 4}),
    (cs.TruncatedSVD, {"n_components": 4, "random_state": 0}), (cs.FactorAnalysis, {"n_components": 3, "random_state": 0}),
    (cs.FastICA, {"n_components": 4, "random_state": 0, "max_iter": 500}),
    (cs.SparsePCA, {"n_components": 3, "random_state": 0}),
    (cs.GaussianRandomProjection, {"n_components": 5, "random_state": 0}),
    (cs.SparseRandomProjection, {"n_components": 5, "random_state": 0}),
    (cs.SelectKBest, {"k": 5}), (cs.SelectPercentile, {}), (cs.VarianceThreshold, {"threshold": 0.5}),
    (cs.SelectFromModel, {"estimator": LogisticRegression(max_iter=500)}),
    (cs.RFE, {"estimator": LogisticRegression(max_iter=500), "n_features_to_select": 4}),
    (cs.NeighborhoodComponentsAnalysis, {"n_components": 3, "random_state": 0, "max_iter": 20}),
    (cs.FeatureAgglomeration, {"n_clusters": 4}),
    (cs.PolynomialFeatures, {"degree": 2}),
]
APPROX = [
    (cs.PowerTransformer, {}, 2e-2), (cs.QuantileTransformer, {"n_quantiles": 50}, 5e-2),
    (cs.SplineTransformer, {"n_knots": 4}, 2e-2), (cs.RBFSampler, {"n_components": 10, "random_state": 0}, 2e-2),
    (cs.Nystroem, {"n_components": 10, "random_state": 0}, 2e-2),
    (cs.KernelPCA, {"n_components": 3, "kernel": "rbf", "gamma": 0.1}, 2e-2),
    (cs.KernelPCA, {"n_components": 3, "kernel": "poly", "degree": 2}, 1e-6),
    (cs.Normalizer, {}, 2e-2), (cs.PolynomialCountSketch, {"n_components": 8, "degree": 2, "random_state": 0}, 1e-6),
]


@pytest.mark.parametrize("cls,kw", EXACT, ids=lambda v: getattr(v, "__name__", ""))
def test_transformers_exact(cls, kw, multiclass_data):
    Xtr, Xte, ytr, _ = multiclass_data
    m = compiled(cls(**kw, ckks_params=FAST).fit(Xtr, ytr), Xtr, Xte)
    ref = m.transform(Xte)
    np.testing.assert_allclose(m.transform(Xte, fhe="simulate"), ref, rtol=1e-8, atol=1e-8 * max(1, np.abs(ref).max()))


@pytest.mark.parametrize("cls,kw,tol", APPROX, ids=lambda v: getattr(v, "__name__", str(v)))
def test_transformers_approx(cls, kw, tol, multiclass_data):
    Xtr, Xte, ytr, _ = multiclass_data
    m = compiled(cls(**kw, ckks_params=FAST).fit(Xtr, ytr), Xtr, Xte)
    ref, sim = m.transform(Xte), m.transform(Xte, fhe="simulate")
    assert np.abs(sim - ref).max() <= tol * max(1.0, np.abs(ref).max())


@too_deep_for_seal
def test_steps_and_rbm():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(200, 4))
    for cls, kw in ((cs.Binarizer, {"threshold": 0.5}), (cs.KBinsDiscretizer, {"n_bins": 3, "encode": "ordinal"}),
                    (cs.KBinsDiscretizer, {"n_bins": 3, "encode": "onehot-dense"})):
        m = compiled(cls(**kw, ckks_params=FAST).fit(X), X, X[:20])
        assert (np.abs(m.transform(X[:60], fhe="simulate") - m.transform(X[:60])) < 0.05).mean() >= 0.97
    m = compiled(cs.BernoulliRBM(n_components=5, random_state=0, ckks_params=FAST).fit(X), X, X[:20])
    assert np.abs(m.transform(X[:40], fhe="simulate") - m.transform(X[:40])).max() <= 1e-2


def test_transformer_execute(multiclass_data):
    Xtr, Xte, ytr, _ = multiclass_data
    m = compiled(cs.PCA(n_components=3, ckks_params=FAST).fit(Xtr), Xtr, Xte)
    np.testing.assert_allclose(m.transform(Xte[:8], fhe="execute"), m.transform(Xte[:8]), atol=1e-3)


# ---------------------------------------------------------------------------------- pipelines
PIPES = [
    [pre.StandardScaler(), decomposition.PCA(n_components=3), LogisticRegression(max_iter=500)],
    [pre.PolynomialFeatures(2), pre.StandardScaler(), LogisticRegression(max_iter=1000)],
    [pre.StandardScaler(), SVC(kernel="rbf")],
    [pre.MinMaxScaler(), MLPClassifier(hidden_layer_sizes=(6,), max_iter=500, random_state=0)],
    [FeatureUnion([("pca", decomposition.PCA(n_components=2)), ("sel", fs.SelectKBest(k=2))]),
     LogisticRegression(max_iter=500)],
]


@pytest.mark.parametrize("steps", PIPES, ids=["scaler-pca-logreg", "poly-logreg", "scaler-svc", "minmax-mlp", "union"])
def test_pipelines(steps, iris_data):
    Xtr, Xte, ytr, _ = iris_data
    p = cs.make_pipeline(*steps, ckks_params=FAST).fit(Xtr, ytr)
    p.compile(np.vstack([Xtr, Xte]))
    assert (p.predict(Xte, fhe="simulate") == p.predict(Xte)).mean() >= 0.97


def test_pipeline_execute_and_client_steps(iris_data):
    Xtr, Xte, ytr, _ = iris_data
    p = cs.make_pipeline(pre.StandardScaler(), decomposition.PCA(n_components=3), LogisticRegression(max_iter=500),
                         ckks_params=FAST).fit(Xtr, ytr)
    p.compile(Xtr)
    assert np.array_equal(p.predict(Xte[:8], fhe="execute"), p.predict(Xte[:8], fhe="simulate"))
    # categorical column one-hot encoded on the client, numeric columns scaled in FHE is not allowed in one step:
    # a ColumnTransformer with an encoder runs entirely on the client, the model in FHE
    Xc = np.hstack([Xtr, (Xtr[:, :1] > 0).astype(float)])
    ct = ColumnTransformer([("num", pre.StandardScaler(), [0, 1, 2, 3]),
                            ("cat", pre.OneHotEncoder(), [4])])
    q = cs.make_pipeline(ct, LogisticRegression(max_iter=500), ckks_params=FAST).fit(Xc, ytr)
    q.compile(Xc)
    assert (q.predict(Xc[:20], fhe="simulate") == q.predict(Xc[:20])).mean() >= 0.95
    r = cs.make_pipeline(pre.StandardScaler(), RandomForestClassifier(n_estimators=3, max_depth=3, random_state=0),
                         ckks_params=FAST).fit(Xtr, ytr)
    with pytest.raises(ValueError):
        r.compile(Xtr)


# ---------------------------------------------------------------------------------- clustering
CLUSTERS = [(cs.KMeans, {"n_clusters": 3, "random_state": 0, "n_init": 3}),
            (cs.MiniBatchKMeans, {"n_clusters": 3, "random_state": 0, "n_init": 3}),
            (cs.BisectingKMeans, {"n_clusters": 4, "random_state": 0}),
            (cs.Birch, {"n_clusters": 3}), (cs.AffinityPropagation, {"random_state": 0}),
            (cs.MeanShift, {"bandwidth": 2.0})]


@pytest.mark.parametrize("cls,kw", CLUSTERS, ids=lambda v: getattr(v, "__name__", ""))
def test_clustering(cls, kw, iris_data):
    Xtr, Xte, _, _ = iris_data
    m = compiled(cls(**kw, ckks_params=FAST).fit(Xtr), Xtr, Xte)
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.predict(Xte))
    if hasattr(m.sklearn_model_, "transform"):
        np.testing.assert_allclose(m.transform(Xte, fhe="simulate"), m.transform(Xte), rtol=1e-7, atol=1e-7)


def test_clustering_execute(iris_data):
    Xtr, Xte, _, _ = iris_data
    m = compiled(cs.KMeans(n_clusters=3, random_state=0, n_init=3, ckks_params=FAST).fit(Xtr), Xtr, Xte)
    assert np.array_equal(m.predict(Xte[:8], fhe="execute"), m.predict(Xte[:8]))


# ---------------------------------------------------------------------------------- outliers and densities
@pytest.mark.parametrize("ct", ["full", "tied", "diag", "spherical"])
def test_gaussian_mixture(ct, iris_data):
    Xtr, Xte, _, _ = iris_data
    m = compiled(cs.GaussianMixture(n_components=3, covariance_type=ct, random_state=0, ckks_params=FAST).fit(Xtr),
                 Xtr, Xte)
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.predict(Xte))
    np.testing.assert_allclose(m.predict_proba(Xte, fhe="simulate"), m.predict_proba(Xte), atol=1e-8)
    np.testing.assert_allclose(m.score_samples(Xte, fhe="simulate"), m.score_samples(Xte), rtol=1e-9, atol=1e-8)


def test_bayesian_mixture_and_envelope(iris_data):
    Xtr, Xte, _, _ = iris_data
    m = compiled(cs.BayesianGaussianMixture(n_components=3, random_state=0, ckks_params=FAST).fit(Xtr), Xtr, Xte)
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.predict(Xte))
    e = compiled(cs.EllipticEnvelope(random_state=0, ckks_params=FAST).fit(Xtr), Xtr, Xte)
    np.testing.assert_allclose(e.decision_function(Xte, fhe="simulate"), e.decision_function(Xte), rtol=1e-8, atol=1e-8)
    assert np.array_equal(e.predict(Xte, fhe="simulate"), e.predict(Xte))
    assert np.array_equal(e.predict(Xte[:8], fhe="execute"), e.predict(Xte[:8]))


def test_one_class_svms(iris_data):
    Xtr, Xte, _, _ = iris_data
    m = compiled(cs.SGDOneClassSVM(random_state=0, ckks_params=FAST).fit(Xtr), Xtr, Xte)
    np.testing.assert_allclose(m.decision_function(Xte, fhe="simulate"), m.decision_function(Xte), rtol=1e-8, atol=1e-8)
    assert np.array_equal(m.predict(Xte, fhe="simulate"), m.predict(Xte))
    o = compiled(cs.OneClassSVM(nu=0.1, gamma=0.2, ckks_params=FAST).fit(Xtr), Xtr, Xte)
    np.testing.assert_allclose(o.decision_function(Xte, fhe="simulate"), o.decision_function(Xte), atol=2e-3)
    assert (o.predict(Xte, fhe="simulate") == o.predict(Xte)).mean() >= 0.95


def test_isolation_forest(iris_data):
    Xtr, Xte, _, _ = iris_data
    m = compiled(cs.IsolationForest(n_estimators=10, random_state=0, ckks_params=FAST).fit(Xtr), Xtr, Xte)
    q = m.quantizer_
    Xq = q.dequant(q.quant(Xte))
    np.testing.assert_allclose(m.decision_function(Xte, fhe="simulate"), m.sklearn_model_.decision_function(Xq),
                               rtol=1e-7, atol=1e-9)
    assert np.array_equal(m.predict(Xte[:6], fhe="execute"), m.sklearn_model_.predict(Xq[:6]))


@too_deep_for_seal
def test_kernel_density(iris_data):
    Xtr, Xte, _, _ = iris_data
    m = compiled(cs.KernelDensity(bandwidth=1.0, ckks_params=FAST).fit(Xtr), Xtr, Xte)
    np.testing.assert_allclose(m.score_samples(Xte, fhe="simulate"), m.score_samples(Xte), atol=1e-3)
    t = compiled(cs.KernelDensity(kernel="tophat", bandwidth=1.5, ckks_params=FAST).fit(Xtr), Xtr, Xte)
    ok = np.isfinite(t.score_samples(Xte))
    agree = np.isclose(t.score_samples(Xte, fhe="simulate")[ok], t.score_samples(Xte)[ok], atol=1e-6)
    assert agree.mean() >= 0.9          # points on the ball boundary fall inside the sign's eps band


def test_random_trees_embedding(iris_data):
    Xtr, Xte, _, _ = iris_data
    m = compiled(cs.RandomTreesEmbedding(n_estimators=5, max_depth=3, random_state=0, ckks_params=FAST).fit(Xtr),
                 Xtr, Xte)
    q = m.quantizer_
    Xq = q.dequant(q.quant(Xte))
    ref = m.sklearn_model_.transform(Xq).toarray()
    assert np.array_equal(m.transform(Xte, fhe="simulate"), ref)
    assert np.array_equal(m.transform(Xte[:6], fhe="execute"), ref[:6])


# ---------------------------------------------------------------- remaining transformers (simulation only)
def _fit_compile_x(cls, kw, X, y=None):
    m = cls(**kw, ckks_params=FAST).fit(X, y)
    m.compile(X)
    return m


@pytest.mark.parametrize("cls,kw", [
    (cs.GenericUnivariateSelect, {"mode": "k_best", "param": 4}), (cs.SelectFdr, {"alpha": 0.5}),
    (cs.SelectFpr, {"alpha": 0.5}), (cs.SelectFwe, {"alpha": 0.5}),
    (cs.RFECV, {"estimator": LogisticRegression(max_iter=300), "cv": 3}),
    (cs.SequentialFeatureSelector, {"estimator": LogisticRegression(max_iter=300), "n_features_to_select": 3, "cv": 2}),
    (cs.PLSSVD, {"n_components": 2}), (cs.MiniBatchSparsePCA, {"n_components": 3, "random_state": 0}),
], ids=lambda v: getattr(v, "__name__", ""))
def test_more_transformers_exact(cls, kw, multiclass_data):
    Xtr, Xte, ytr, _ = multiclass_data
    y = ytr if cls is not cs.PLSSVD else np.stack([ytr, -ytr + Xtr[:, 0]], 1)
    m = _fit_compile_x(cls, kw, Xtr, y)
    ref = m.transform(Xtr[:30])
    np.testing.assert_allclose(m.transform(Xtr[:30], fhe="simulate"), ref, rtol=1e-8, atol=1e-8 * max(1, np.abs(ref).max()))


def test_nonnegative_inputs_and_text():
    rng = np.random.default_rng(1)
    X = rng.poisson(2.0, size=(150, 6)).astype(float) + rng.uniform(0, 0.5, size=(150, 6))
    for cls, kw, tol in ((cs.SkewedChi2Sampler, {"skewedness": 1.0, "n_components": 8, "random_state": 0}, 3e-2),
                         (cs.AdditiveChi2Sampler, {"sample_steps": 2}, 3e-2),
                         (cs.TfidfTransformer, {}, 2e-2)):
        m = _fit_compile_x(cls, kw, X)
        ref = m.transform(X[:40])
        assert np.abs(m.transform(X[:40], fhe="simulate") - ref).max() <= tol * max(1.0, np.abs(ref).max())


def test_sparse_coding_threshold_and_column_transformer(multiclass_data):
    Xtr, _, ytr, _ = multiclass_data
    D = PCA(n_components=4).fit(Xtr).components_
    m = _fit_compile_x(cs.SparseCoder, {"dictionary": D, "transform_algorithm": "threshold", "transform_alpha": 0.3}, Xtr)
    ref = m.transform(Xtr[:30])
    assert np.abs(m.transform(Xtr[:30], fhe="simulate") - ref).max() <= 3e-2 * max(1.0, np.abs(ref).max())
    ct = _fit_compile_x(cs.ColumnTransformer, {"transformers": [("s", pre.StandardScaler(), [0, 1, 2]), ("p", PCA(n_components=2),
                                                                                           [3, 4, 5, 6])],
                                   "remainder": "passthrough"}, Xtr)
    np.testing.assert_allclose(ct.transform(Xtr[:20], fhe="simulate"), ct.transform(Xtr[:20]), rtol=1e-8, atol=1e-8)
