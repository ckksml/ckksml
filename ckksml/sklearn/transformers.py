"""Transformers and pipelines with encrypted inference.

Every supported transformer becomes a slot-wise feature map (``_featuremap``):

* affine transformers (scalers, PCA, truncated SVD, factor analysis, ICA, sparse PCA, random
  projections, NCA, LDA and PLS projections, feature agglomeration, feature selectors): W and c are read
  from the fitted transformer itself (transform of 0 and of the unit vectors) and the map is accepted
  only if it reproduces ``transform`` on the calibration data; exact;
* PolynomialFeatures: exact monomials;
* transformers whose outputs each depend on one input (PowerTransformer, QuantileTransformer,
  SplineTransformer, AdditiveChi2Sampler): Chebyshev interpolants of the 1-D functions, read from the
  transformer on a grid of the input's interval;
* RBFSampler, SkewedChi2Sampler, BernoulliRBM, sparse coding with thresholding: affine map then an
  interpolated function; Nystroem and KernelPCA: kernel expansions; Normalizer and TfidfTransformer:
  l2 normalization; PolynomialCountSketch: exact polynomial (Fourier transform as linear maps);
* Binarizer, KBinsDiscretizer: indicators by composite signs.

``Pipeline`` compiles a whole pipeline into one program: leading steps that work on categories, text or
missing values (encoders, vectorizers, imputers, FunctionTransformer) run on the client before
encryption; the remaining transformers are feature maps applied to the encrypted features; the final
estimator's program follows. The final program is calibrated on the transformed calibration data and on
the corners of the guaranteed box of the transformed features, so its approximation intervals hold for
every clipped input.
"""

import copy
import warnings

import numpy as np
from sklearn import cluster as sk_cluster
from sklearn import compose as sk_compose
from sklearn import cross_decomposition as sk_cd
from sklearn import decomposition as sk_dec
from sklearn import discriminant_analysis as sk_da
from sklearn import feature_extraction as sk_fe
from sklearn import feature_selection as sk_fs
from sklearn import kernel_approximation as sk_ka
from sklearn import neighbors as sk_nb
from sklearn import neural_network as sk_nn
from sklearn import pipeline as sk_pipe
from sklearn import preprocessing as sk_pre
from sklearn import random_projection as sk_rp
from sklearn.base import TransformerMixin

from ..base import BaseCKKSEstimator, model_classes_for
from ..ckks.approx import ChebyshevApprox, CKKSApproximationWarning, SignApprox
from ..common.fhe_mode import FheMode
from ..common.utils import to_numpy_2d
from ..programs.core import CKKSProgram, FeatureMajorLayout, InputBox
from ..programs.featuremap import (
    AffineMap,
    ChainMap,
    ConcatMap,
    FunctionMap,
    KernelMap,
    NormalizeMap,
    PolyMap,
    SketchMap,
    StepMap,
)
from ..programs.linear import SCORE_RANGE_SLACK

TRANSFORMER_EXTRA = {
    "approx_tol": 1e-3,          # interpolated functions: max error relative to max |g| on the interval
    "max_approx_degree": 247,
    "sign_quantile": 1e-3,       # thresholds (Binarizer, KBinsDiscretizer)
    "sign_tol": 1e-2,
}


def _dense(Y):
    return np.asarray(Y.toarray() if hasattr(Y, "toarray") else Y, dtype=np.float64)


def _tf(t, Z):
    """t.transform(Z) as a dense (len(Z), n_outputs) array (some transformers return a 1-D array for one row)."""
    return _dense(t.transform(Z)).reshape(len(Z), -1)


# ==============================================================================================
# client-side and not-applicable transformers
# ==============================================================================================
CLIENT_SIDE = (sk_pre.OneHotEncoder, sk_pre.OrdinalEncoder, sk_pre.TargetEncoder, sk_pre.FunctionTransformer,
               sk_fe.DictVectorizer, sk_fe.FeatureHasher, sk_fe.text.HashingVectorizer,
               sk_fe.image.PatchExtractor)
try:
    from sklearn import impute as sk_imp

    CLIENT_SIDE = CLIENT_SIDE + (sk_imp.SimpleImputer, sk_imp.KNNImputer, sk_imp.MissingIndicator)
except ImportError:  # pragma: no cover
    pass


def _is_passthrough(t) -> bool:
    """'passthrough', or the identity FunctionTransformer that a fitted ColumnTransformer stores for it."""
    return isinstance(t, str) and t == "passthrough" or (isinstance(t, sk_pre.FunctionTransformer) and t.func is None
                                                          and t.inverse_func is None)


def is_client_side(t) -> bool:
    """Transformers that work on categories, text or missing values: applied by the client before encryption."""
    if isinstance(t, CLIENT_SIDE):
        return True
    if isinstance(t, (sk_compose.ColumnTransformer, sk_pipe.FeatureUnion)):
        try:
            build_map(t, None, None, None, None, probe_only=True)
            return False
        except ValueError:
            return True
    return False


# ==============================================================================================
# map builders
# ==============================================================================================
AFFINE = (sk_pre.StandardScaler, sk_pre.MaxAbsScaler, sk_pre.RobustScaler, sk_pre.MinMaxScaler, sk_pre.KernelCenterer,
          sk_dec.PCA, sk_dec.IncrementalPCA, sk_dec.TruncatedSVD, sk_dec.FactorAnalysis, sk_dec.FastICA,
          sk_dec.SparsePCA, sk_dec.MiniBatchSparsePCA, sk_cd.PLSSVD, sk_rp.GaussianRandomProjection,
          sk_rp.SparseRandomProjection, sk_nb.NeighborhoodComponentsAnalysis, sk_cluster.FeatureAgglomeration,
          sk_da.LinearDiscriminantAnalysis, sk_cd.PLSRegression, sk_cd.PLSCanonical, sk_cd.CCA,
          sk_fs.GenericUnivariateSelect, sk_fs.RFE, sk_fs.RFECV, sk_fs.SelectFdr, sk_fs.SelectFpr,
          sk_fs.SelectFromModel, sk_fs.SelectFwe, sk_fs.SelectKBest, sk_fs.SelectPercentile,
          sk_fs.SequentialFeatureSelector, sk_fs.VarianceThreshold)
ELEMENTWISE = (sk_pre.PowerTransformer, sk_pre.QuantileTransformer, sk_pre.SplineTransformer, sk_ka.AdditiveChi2Sampler)
#: computed exactly (no approximation): the input box only bounds the magnitude of the values
EXACT = AFFINE + (sk_pre.PolynomialFeatures, sk_ka.PolynomialCountSketch)


def _n_in(t):
    return int(t.n_features_in_)


def affine_of(t, X=None, lo=None, hi=None):
    """W, c with transform(x) = W x + c, read from the transformer and validated on X and on random points
    and corners of the input box [lo, hi] (a transformer that clips may be affine on the data only)."""
    d = _n_in(t)
    T = lambda Z: _tf(t, Z)  # noqa: E731
    c = T(np.zeros((1, d)))[0]
    W = (T(np.eye(d)) - c).T
    checks = [] if X is None else [X]
    if lo is not None:
        rng = np.random.default_rng(0)
        lo_, hi_ = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        checks.append(np.vstack([lo_ + (hi_ - lo_) * rng.random((256, d)),
                                 np.where(rng.random((64, d)) < 0.5, lo_, hi_), lo_, hi_]))
    for P in checks:
        ref, mine = T(P), P @ W.T + c
        scale = max(float(np.abs(ref).max()), 1.0)
        if np.abs(ref - mine).max() > 1e-7 * scale:
            raise ValueError(f"{type(t).__name__}: transform is not affine with these parameters "
                             "(e.g. MinMaxScaler(clip=True)); it cannot be computed on encrypted data")
    return W, c


def _elementwise_sources(t, center, lo, hi):
    """Input feature of each output (outputs depending on a single input), found by sweeping each input over its
    interval (outputs with local support, such as B-splines, change only on part of it)."""
    d = _n_in(t)
    base = _tf(t, center[None, :])[0]
    src = np.full(len(base), -1)
    n_pts = int(min(8193, max(257, 16 * len(base))))     # fine enough not to step over a local support
    for j in range(d):
        Z = np.tile(center, (n_pts, 1))
        Z[:, j] = np.linspace(lo[j], hi[j], n_pts)
        changed = np.any(np.abs(_tf(t, Z) - base) > 1e-12, axis=0)
        if np.any(src[changed] >= 0):
            raise ValueError(f"{type(t).__name__}: an output depends on several inputs")
        src[changed] = j
    src[src < 0] = 0          # constant outputs: any source
    return src


def _function_map(t, lo, hi, center, opts):
    src = _elementwise_sources(t, center, lo, hi)
    funcs = []
    for k, j in enumerate(src):
        def g(v, k=k, j=j):
            Z = np.tile(center, (len(np.atleast_1d(v)), 1))
            Z[:, j] = v
            return _tf(t, Z)[:, k]
        funcs.append(g)
    return FunctionMap.fit(funcs, src, lo, hi, opts.approx_tol, opts.max_approx_degree)


def _scalar_map(f, n, lo, hi, opts, scale=None):
    return FunctionMap.fit([f] * n, list(range(n)), lo, hi, opts.approx_tol, opts.max_approx_degree, scale=scale)


def _step_map(src, thresholds, coefs, consts, lo, hi, X, opts, tie):
    """``tie`` = +1 for [x >= t] (KBinsDiscretizer), -1 for [x > t] (Binarizer): inputs equal to a threshold
    (frequent with integer data) get scikit-learn's value through an offset h; R is widened by 1/(1 - h) so that
    every argument stays in [-1, 1], and margins >= eps (in units of the original R) stay h away from 0."""
    R = [[max(abs(lo[j] - t), abs(hi[j] - t), 1e-12) * 1.01 for t in ts] for j, ts in zip(src, thresholds)]
    margins = np.concatenate([np.abs(X[:, j] - t) / r for j, ts, rs in zip(src, thresholds, R) for t, r in zip(ts, rs)]
                             ) if X is not None and len(src) else np.array([0.1])
    m = margins[margins > 0]
    eps = float(np.clip(float(np.quantile(m, opts.sign_quantile)) if m.size else 1e-3, 2.0 ** -14, 0.25))
    h = 0.4 * eps
    R = [[r / (1.0 - h) for r in rs] for rs in R]
    sign = SignApprox.design(h, tol=opts.sign_tol)
    return StepMap(list(src), thresholds, coefs, consts, R, sign, len(lo), offset=tie * h)


def build_map(t, X, lo, hi, opts, probe_only=False):
    """FeatureMap computing ``t.transform`` on encrypted features whose values lie in [lo, hi]."""
    if isinstance(t, sk_pipe.Pipeline):
        maps = []
        for _, step in t.steps:
            if step in (None, "passthrough"):
                continue
            m = build_map(step, X, lo, hi, opts, probe_only)
            if probe_only:
                continue
            maps.append(m)
            X = m.clear(X)
            lo, hi = m.out_box(lo, hi)
        return None if probe_only else ChainMap(maps)
    if isinstance(t, sk_pipe.FeatureUnion):
        parts = []
        for name, tr in t.transformer_list:
            if tr == "drop":
                continue
            m = build_map(tr, X, lo, hi, opts, probe_only)
            if probe_only:
                continue
            w = (t.transformer_weights or {}).get(name)
            if w is not None:
                m = ChainMap([m, AffineMap(w * np.eye(m.n_out))])
            parts.append(m)
        return None if probe_only else ConcatMap(parts, len(lo))
    if isinstance(t, sk_compose.ColumnTransformer):
        parts = []
        for name, tr, _cols in t.transformers_:
            if tr == "drop":
                continue
            idx = np.asarray(t._transformer_to_input_indices[name], dtype=int)
            if len(idx) == 0:
                continue
            if probe_only:
                if not _is_passthrough(tr):
                    build_map(tr, None, None, None, None, True)
                continue
            sel = AffineMap(np.eye(len(lo))[idx])
            if _is_passthrough(tr):
                parts.append(sel)
                continue
            sub = build_map(tr, X[:, idx] if X is not None else None, lo[idx], hi[idx], opts)
            parts.append(ChainMap([sel, sub]))
        return None if probe_only else ConcatMap(parts, len(lo))
    if is_client_side(t) and not isinstance(t, (sk_compose.ColumnTransformer, sk_pipe.FeatureUnion)):
        raise ValueError(f"{type(t).__name__} works on categories, text or missing values and runs on the client")
    if probe_only:
        if isinstance(t, AFFINE + ELEMENTWISE + (sk_pre.PolynomialFeatures, sk_pre.Binarizer, sk_pre.KBinsDiscretizer,
                                                  sk_pre.Normalizer, sk_ka.RBFSampler, sk_ka.SkewedChi2Sampler,
                                                  sk_ka.Nystroem, sk_ka.PolynomialCountSketch, sk_dec.KernelPCA,
                                                  sk_nn.BernoulliRBM, sk_fe.text.TfidfTransformer,
                                                  sk_dec.DictionaryLearning, sk_dec.MiniBatchDictionaryLearning,
                                                  sk_dec.SparseCoder)):
            return None
        raise ValueError(f"{type(t).__name__} is not supported in FHE")
    center = 0.5 * (lo + hi)
    d = len(lo)

    if isinstance(t, AFFINE):
        W, c = affine_of(t, X, lo, hi)
        return AffineMap(W, c)
    if isinstance(t, sk_pre.PolynomialFeatures):
        return PolyMap(t.powers_)
    if isinstance(t, ELEMENTWISE):
        if isinstance(t, sk_ka.AdditiveChi2Sampler) and np.any(lo < 0):
            raise ValueError("AdditiveChi2Sampler needs non-negative inputs")
        nonneg = isinstance(t, sk_ka.AdditiveChi2Sampler)
        return _function_map(t, lo, hi, np.maximum(center, 0) if nonneg else center, opts)
    if isinstance(t, sk_ka.RBFSampler):
        aff = AffineMap(t.random_weights_.T, t.random_offset_)
        alo, ahi = aff.out_box(lo, hi)
        s = (2.0 / t.n_components) ** 0.5
        return ChainMap([aff, _scalar_map(lambda v: s * np.cos(v), len(alo), alo, ahi, opts, scale=s)])
    if isinstance(t, sk_ka.SkewedChi2Sampler):
        if np.any(lo + t.skewedness <= 0):
            raise ValueError("SkewedChi2Sampler needs x + skewedness > 0 on the input box")
        lg = _scalar_map(lambda v: np.log(v + t.skewedness), d, lo, hi, opts)
        llo, lhi = lg.out_box(lo, hi)
        aff = AffineMap(t.random_weights_.T, t.random_offset_)
        alo, ahi = aff.out_box(llo, lhi)
        s = np.sqrt(2.0) / np.sqrt(t.n_components)
        return ChainMap([lg, aff, _scalar_map(lambda v: s * np.cos(v), len(alo), alo, ahi, opts, scale=s)])
    if isinstance(t, sk_nn.BernoulliRBM):
        aff = AffineMap(t.components_, t.intercept_hidden_)
        alo, ahi = aff.out_box(lo, hi)
        return ChainMap([aff, _scalar_map(lambda v: 0.5 * (1 + np.tanh(0.5 * v)), len(alo), alo, ahi, opts, scale=1.0)])
    if isinstance(t, (sk_dec.DictionaryLearning, sk_dec.MiniBatchDictionaryLearning, sk_dec.SparseCoder)):
        algo = t.transform_algorithm
        if algo != "threshold" or getattr(t, "split_sign", False):
            raise ValueError(f"{type(t).__name__}: only transform_algorithm='threshold' (without split_sign) has a "
                             "closed form; the other algorithms are iterative solvers")
        D = t.components_ if hasattr(t, "components_") else t.dictionary
        alpha = t.transform_alpha if t.transform_alpha is not None else float(getattr(t, "alpha", 1.0))
        pos = bool(getattr(t, "positive_code", False))
        aff = AffineMap(D)
        alo, ahi = aff.out_box(lo, hi)

        def soft(v, a=alpha, pos=pos):
            r = np.sign(v) * np.maximum(np.abs(v) - a, 0)
            return np.maximum(r, 0) if pos else r
        scale = max(float(np.abs(alo).max()), float(np.abs(ahi).max()), 1e-9)
        return ChainMap([aff, _scalar_map(soft, len(alo), alo, ahi, opts, scale=scale)])
    if isinstance(t, (sk_pre.Normalizer, sk_fe.text.TfidfTransformer)):
        if isinstance(t, sk_fe.text.TfidfTransformer):
            if t.sublinear_tf:
                raise ValueError("TfidfTransformer(sublinear_tf=True) is not supported")
            pre = AffineMap(np.diag(t.idf_)) if t.use_idf else AffineMap(np.eye(d))
            norm = t.norm
        else:
            pre, norm = AffineMap(np.eye(d)), t.norm
        if norm is None:
            return pre
        if norm != "l2":
            raise ValueError(f"norm={norm!r} is not supported in FHE (l2 only)")
        Z = pre.clear(X)
        plo, phi = pre.out_box(lo, hi)
        s_hi = float(np.maximum(plo ** 2, phi ** 2).sum()) * 1.01
        g_lo = float(np.where((plo <= 0) & (phi >= 0), 0.0, np.minimum(plo ** 2, phi ** 2)).sum())
        if g_lo > 0:                       # the box excludes 0: guaranteed lower bound of ||x||^2
            s_lo = 0.99 * g_lo
        else:
            s_obs = (Z ** 2).sum(1)
            s_lo = 0.5 * float(s_obs[s_obs > 0].min()) if np.any(s_obs > 0) else 0.0
            if s_lo <= 0:
                raise ValueError("Normalizer: the calibration data contain only zero vectors")
            warnings.warn(f"{type(t).__name__}: the input box contains 0, so ||x|| has no positive lower bound; "
                          f"1/||x|| is approximated for ||x||^2 >= {s_lo:.3g} (half the smallest calibration value) "
                          "and inputs with a smaller norm give wrong outputs", CKKSApproximationWarning, stacklevel=2)
        a = ChebyshevApprox.fit("inv_sqrt", s_lo, s_hi, tol=opts.approx_tol / np.sqrt(s_lo), max_degree=1007)
        return ChainMap([pre, NormalizeMap(a, d)])
    if isinstance(t, sk_ka.Nystroem):
        kernel = {"polynomial": "poly"}.get(t.kernel, t.kernel)
        if kernel not in ("rbf", "poly", "sigmoid", "linear"):
            raise ValueError(f"Nystroem(kernel={t.kernel!r}) is not supported in FHE")
        kp = t.kernel_params or {}
        gamma = t.gamma if t.gamma is not None else 1.0 / d
        degree = t.degree if t.degree is not None else 3
        coef0 = t.coef0 if t.coef0 is not None else 1
        return KernelMap.build(t.components_, t.normalization_, np.zeros(len(t.normalization_)), kernel,
                               kp.get("gamma", gamma), kp.get("degree", degree), kp.get("coef0", coef0), lo, hi,
                               opts.approx_tol, opts.max_approx_degree)
    if isinstance(t, sk_dec.KernelPCA):
        kernel = {"polynomial": "poly"}.get(t.kernel, t.kernel)
        if kernel not in ("rbf", "poly", "sigmoid", "linear"):
            raise ValueError(f"KernelPCA(kernel={t.kernel!r}) is not supported in FHE")
        nz = t.eigenvalues_ != 0
        A = np.zeros_like(t.eigenvectors_)     # zero eigenvalues: zero columns, as scikit-learn
        A[:, nz] = t.eigenvectors_[:, nz] / np.sqrt(t.eigenvalues_[nz])
        cen = t._centerer
        M = (A - A.mean(axis=0, keepdims=True)).T
        c = -A.T @ cen.K_fit_rows_ + cen.K_fit_all_ * A.sum(axis=0)
        return KernelMap.build(t.X_fit_, M, c, kernel, t.gamma_, t.degree, t.coef0, lo, hi, opts.approx_tol,
                               opts.max_approx_degree)
    if isinstance(t, sk_ka.PolynomialCountSketch):
        m, deg = t.n_components, t.degree
        aug = AffineMap(np.vstack([np.sqrt(t.gamma) * np.eye(d), np.zeros((1, d))]) if t.coef0 != 0
                        else np.sqrt(t.gamma) * np.eye(d),
                        np.concatenate([np.zeros(d), [np.sqrt(t.coef0)]]) if t.coef0 != 0 else None)
        n_aug = aug.n_out
        L = np.zeros((deg, m, n_aug))
        for k in range(deg):
            L[k, t.indexHash_[k], np.arange(n_aug)] = t.bitHash_[k]
        return ChainMap([aug, SketchMap(L, n_aug)])
    if isinstance(t, sk_pre.Binarizer):
        return _step_map(range(d), [[t.threshold]] * d, [[1.0]] * d, [0.0] * d, lo, hi, X, opts, tie=-1)
    if isinstance(t, sk_pre.KBinsDiscretizer):
        src, ths, cfs, cst = [], [], [], []
        for j, edges in enumerate(t.bin_edges_):
            inner = list(edges[1:-1])
            if t.encode == "ordinal":
                src.append(j), ths.append(inner), cfs.append([1.0] * len(inner)), cst.append(0.0)
                continue
            for b in range(len(edges) - 1):                 # one-hot: [x >= e_b] - [x >= e_{b+1}]
                tb, cb, c0 = [], [], 0.0
                if b == 0:
                    c0 = 1.0
                else:
                    tb.append(edges[b]), cb.append(1.0)
                if b < len(edges) - 2:
                    tb.append(edges[b + 1]), cb.append(-1.0)
                src.append(j), ths.append(tb), cfs.append(cb), cst.append(c0)
        return _step_map(src, ths, cfs, cst, lo, hi, X, opts, tie=+1)
    raise ValueError(f"{type(t).__name__} is not supported in FHE")


# ==============================================================================================
# programs
# ==============================================================================================
class TransformProgram(CKKSProgram):
    """Feature maps on the encrypted inputs; the outputs are the transformed features."""

    def __init__(self, box, clip, fmap, post=None):
        super().__init__(box, clip, packing="feature")
        self.fmap, self.post = fmap, post

    def layout(self, slots, n_samples):
        return FeatureMajorLayout(len(self.box.lo), slots, n_samples, fill=self.box.center)

    def forward(self, B, inputs, layout, group):
        return self.fmap.apply(B, list(inputs))

    def value_bound(self):
        return float(max(super().value_bound(), self.fmap.bound(np.asarray(self.box.lo), np.asarray(self.box.hi))))

    def client_view(self):
        view = copy.copy(self)
        view.fmap = None
        return view

    def postprocess_transform(self, raw):
        return raw if self.post is None else self.post(raw)

    def postprocess_predict(self, raw):
        return self.postprocess_transform(raw)

    def describe(self):
        d = {"model": "transform"}
        if self.fmap is not None:
            d.update(self.fmap.describe())
        return d


class _RawView:
    """The final program seen with the raw input box (to pack raw features with its slot structure)."""

    def __init__(self, inner, box):
        self.__dict__["_inner"], self.__dict__["box"] = inner, box
        self.__dict__["n_features"] = len(box.lo)

    def __getattr__(self, name):
        return getattr(self.__dict__["_inner"], name)


class PipeLayout:
    def __init__(self, inner_layout, raw_layout, n_raw):
        self.inner, self.raw, self.n_raw = inner_layout, raw_layout, n_raw
        self.n_groups = inner_layout.n_groups

    def n_inputs(self, group):
        return self.n_raw

    def pack_group(self, X, group):
        return self.raw.pack_group(X, group)

    def pack(self, X):
        return self.raw.pack(X)

    def unpack(self, outs, n):
        return self.inner.unpack(outs, n)

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)


class PipelineProgram:
    """Client steps (input_transform) -> clip to the raw box -> encrypted feature maps -> final program."""

    def __init__(self, inner, fmap, box, clip, input_transform):
        self.inner, self.fmap, self.box, self.clip = inner, fmap, box, clip
        self.input_transform = input_transform
        self.packing = getattr(inner, "packing", "feature")

    def __getattr__(self, name):
        if name in ("inner", "fmap"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def preprocess(self, X):
        return CKKSProgram.preprocess(self, X)

    def layout(self, slots, n_samples):
        inner_layout = self.inner.layout(slots, n_samples)
        if self.fmap is None:                   # client steps only: the final program sees the inputs as sent
            return inner_layout
        if type(self.inner).__name__ == "TreeProgram":
            raise ValueError("tree models read quantized inputs; their preprocessing must run on the client")
        raw = copy.copy(inner_layout)
        n_raw = len(self.box.lo)
        if isinstance(raw, FeatureMajorLayout):
            raw.n_features, raw.fill = n_raw, np.asarray(self.box.center, dtype=np.float64)
        elif hasattr(raw, "program"):
            raw.program = _RawView(inner_layout.program, self.box)
            if hasattr(raw, "_consts"):
                raw._consts = None
        else:
            raise ValueError(f"the final program's layout ({type(raw).__name__}) cannot follow encrypted feature maps")
        return PipeLayout(inner_layout, raw, n_raw)

    def trace_counts(self, slots):
        return self.inner.trace_counts(slots)

    def extra_rotations(self, slots):
        return self.inner.extra_rotations(slots)

    def forward(self, B, inputs, layout, group):
        if self.fmap is None:
            return self.inner.forward(B, list(inputs), layout, group)
        return self.inner.forward(B, self.fmap.apply(B, list(inputs)), layout.inner, group)

    def value_bound(self):
        b = self.inner.value_bound()
        if self.fmap is not None:
            b = max(b, self.fmap.bound(np.asarray(self.box.lo), np.asarray(self.box.hi)))
        return float(max(b, np.abs(self.box.lo).max(), np.abs(self.box.hi).max(), 1.0))

    def client_view(self):
        view = PipelineProgram(self.inner.client_view(), None, self.box, self.clip, self.input_transform)
        if "returns_labels" in self.__dict__:
            view.returns_labels = self.returns_labels
        return view

    def describe(self):
        d = {"model": "pipeline", "final": self.inner.describe()}
        if self.fmap is not None:
            d["maps"] = self.fmap.describe()
        return d


# ==============================================================================================
# estimators
# ==============================================================================================
class CKKSTransformerMixin(TransformerMixin):
    def fit(self, X, y=None, **fit_params):
        X = to_numpy_2d(X)
        self.sklearn_model = self.sklearn_model_class(**self.get_sklearn_params())
        if y is None:
            self.sklearn_model.fit(X, **fit_params)
        else:
            self.sklearn_model.fit(X, y, **fit_params)
        self._on_fitted(X)
        return self

    def transform(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return _dense(self.sklearn_model.transform(to_numpy_2d(X)))
        return self.program_.postprocess_transform(self._raw_predict(X, fhe))

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y, **fit_params).transform(X)


class _TransformerBase(CKKSTransformerMixin, BaseCKKSEstimator):
    _extra_params = TRANSFORMER_EXTRA

    def _make_program(self, X):
        if isinstance(self.sklearn_model, EXACT):
            # nothing is approximated: the box only bounds the values, so it is widened as for linear models
            # (fhe_output="score") and inputs moderately outside the calibration range are computed exactly.
            # A transformer that is affine on the calibration range only (e.g. MinMaxScaler(clip=True)) keeps
            # the calibration box.
            try:
                return self._program_on(X, self.input_margin + SCORE_RANGE_SLACK)
            except ValueError:
                pass
        return self._program_on(X, self.input_margin)

    def _program_on(self, X, margin):
        box = InputBox(X, margin, getattr(self, "input_bounds", None))
        Xc = box.with_center(box.clip(X) if self.clip_inputs else X)
        fmap = build_map(self.sklearn_model, Xc, np.asarray(box.lo, dtype=np.float64),
                         np.asarray(box.hi, dtype=np.float64), self)
        return TransformProgram(box, self.clip_inputs, fmap)


SUPPORTED_TRANSFORMERS = AFFINE + ELEMENTWISE + (
    sk_pre.PolynomialFeatures, sk_pre.Binarizer, sk_pre.KBinsDiscretizer, sk_pre.Normalizer, sk_ka.RBFSampler,
    sk_ka.SkewedChi2Sampler, sk_ka.Nystroem, sk_ka.PolynomialCountSketch, sk_dec.KernelPCA, sk_nn.BernoulliRBM,
    sk_fe.text.TfidfTransformer, sk_dec.DictionaryLearning, sk_dec.MiniBatchDictionaryLearning, sk_dec.SparseCoder,
    sk_compose.ColumnTransformer, sk_pipe.FeatureUnion)

_SKIP = {"LinearDiscriminantAnalysis", "PLSRegression", "PLSCanonical", "CCA"}   # wrapped as predictors elsewhere
_created = []
for _cls in SUPPORTED_TRANSFORMERS:
    if _cls.__name__ in _SKIP or _cls.__name__ in globals():
        continue
    _new = type(_cls.__name__, (_TransformerBase,), {
        "sklearn_model_class": _cls, "__module__": __name__,
        "__doc__": f"{_cls.__name__} with encrypted ``transform`` (see ckksml.sklearn.transformers)."})
    globals()[_cls.__name__] = _new
    _created.append(_cls.__name__)


# ---------------------------------------------------------------------------------- pipeline
def _unwrap(est):
    """The scikit-learn estimator behind a ckksml step: the fitted model, or, for an unfitted ckksml estimator,
    a new scikit-learn estimator with the same parameters (the CKKS parameters belong to the Pipeline)."""
    if not isinstance(est, BaseCKKSEstimator):
        return est
    if "sklearn_model" in est.__dict__:
        return est.sklearn_model
    return est.sklearn_model_class(**est.get_sklearn_params())


def _ckks_class_for(est):
    found = model_classes_for(type(est))
    for cls in found:
        if not issubclass(cls, _TransformerBase):
            return cls
    if found:
        return found[0]
    raise ValueError(f"{type(est).__name__} is not supported as the final step of an encrypted pipeline")


def _ships_training_rows(t) -> bool:
    """Transformers whose fitted state contains training rows (they must not run on the client)."""
    if type(t).__name__ in ("KNNImputer", "Nystroem", "KernelPCA"):
        return True
    if isinstance(t, sk_compose.ColumnTransformer):
        return any(_ships_training_rows(tr) for _, tr, _ in t.transformers_ if not isinstance(tr, str))
    if isinstance(t, sk_pipe.FeatureUnion):
        return any(_ships_training_rows(tr) for _, tr in t.transformer_list if not isinstance(tr, str))
    if isinstance(t, sk_pipe.Pipeline):
        return any(_ships_training_rows(s) for _, s in t.steps if not isinstance(s, str) and s is not None)
    return False


class _Chained:
    """Two client-side transforms applied in order (picklable)."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def __call__(self, X):
        return self.second(self.first(X))


class ClientSteps:
    """Fitted client-side transformers applied before encryption (picklable, shipped in the client artifact)."""

    def __init__(self, steps):
        self.steps = list(steps)

    def __call__(self, X):
        for t in self.steps:
            X = t.transform(X)
        return _dense(X)


class Pipeline(BaseCKKSEstimator):
    """scikit-learn Pipeline compiled into one encrypted program (see the module docstring)."""

    sklearn_model_class = sk_pipe.Pipeline
    _extra_params = TRANSFORMER_EXTRA

    @property
    def _allow_nan(self) -> bool:
        """Missing values are accepted when the first step runs on the client (imputers, encoders)."""
        steps = getattr(self, "steps", None) or []
        first = next((t for _, t in steps if t not in (None, "passthrough")), None)
        return isinstance(first, CLIENT_SIDE + (sk_compose.ColumnTransformer, sk_pipe.FeatureUnion))

    def fit(self, X, y=None, **fit_params):
        X = to_numpy_2d(X, allow_nan=self._allow_nan)
        params = self.get_sklearn_params()
        params["steps"] = [(n, _unwrap(copy.deepcopy(s)) if isinstance(s, BaseCKKSEstimator) else s)
                           for n, s in params["steps"]]
        self.sklearn_model = sk_pipe.Pipeline(**params)
        self.sklearn_model.fit(X, y, **fit_params) if y is not None else self.sklearn_model.fit(X, **fit_params)
        self._on_fitted(X)
        return self

    def _make_program(self, X):
        steps = [s for _, s in self.sklearn_model.steps if s not in (None, "passthrough")]
        final, transforms = steps[-1], steps[:-1]
        client = []
        while transforms and is_client_side(transforms[0]):
            client.append(transforms.pop(0))
        if any(is_client_side(t) for t in transforms):
            raise ValueError("client-side steps (encoders, imputers, ...) must come before the encrypted steps")
        bad = [type(t).__name__ for t in client if _ships_training_rows(t)]
        if bad:
            raise ValueError(f"client-side step {bad[0]} holds training rows (KNNImputer, or Nystroem / KernelPCA "
                             "inside a ColumnTransformer or FeatureUnion that runs on the client); it would ship them "
                             "in the client artifact. Use SimpleImputer, or move the kernel transformer to its own "
                             "encrypted step.")
        input_transform = ClientSteps(client) if client else None
        Xr = input_transform(X) if input_transform is not None else X
        box = InputBox(Xr, self.input_margin, getattr(self, "input_bounds", None))
        lo, hi = np.asarray(box.lo, dtype=np.float64), np.asarray(box.hi, dtype=np.float64)
        Xc = box.with_center(box.clip(Xr) if self.clip_inputs else Xr)
        fmap = None
        if transforms:
            maps, Z, zlo, zhi = [], Xc, lo, hi
            for t in transforms:
                m = build_map(t, Z, zlo, zhi, self)
                maps.append(m)
                Z = m.clear(Z)
                zlo, zhi = m.out_box(zlo, zhi)
            fmap = ChainMap(maps)
            # the final program sees the transformed features; its box must contain their guaranteed range
            Xf = np.vstack([Z, zlo[None, :], zhi[None, :]])
        else:
            Xf = np.vstack([Xr, lo[None, :], hi[None, :]])     # the final program's box = the pipeline's box
        # without feature maps the final program receives the inputs as sent, and clips them itself
        kw = {"ckks_params": self.ckks_params, "clip_inputs": self.clip_inputs if fmap is None else False,
              "input_margin": 0.0}
        cls = _ckks_class_for(final)
        wrapper = cls.from_sklearn_model(final, **kw)
        if fmap is not None and getattr(wrapper, "packing", None) == "auto" and \
                type(wrapper).__name__ not in ("MLPClassifier", "MLPRegressor"):
            wrapper.packing = "feature"   # one ciphertext per feature, the layout the feature maps produce
        inner = wrapper._make_program(Xf)
        inner_tr = getattr(inner, "input_transform", None)
        if inner_tr is not None:          # BernoulliNB / CategoricalNB: binarization or one-hot by the client
            if fmap is not None:
                raise ValueError(f"{type(final).__name__} binarizes or one-hot encodes its inputs on the client, so "
                                 "in a Pipeline it can follow client-side steps only")
            if input_transform is not None:
                inner.input_transform = _Chained(input_transform, inner_tr)
            self.final_wrapper_ = wrapper
            return inner
        if fmap is None and input_transform is None:
            return inner
        prog = PipelineProgram(inner, fmap, box, self.clip_inputs, input_transform)
        if getattr(inner, "returns_labels", False):
            prog.returns_labels = True
        self.final_wrapper_ = wrapper
        return prog

    # inference -----------------------------------------------------------------------------
    def _final(self):
        return self.sklearn_model.steps[-1][1]

    def predict(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return self.sklearn_model.predict(to_numpy_2d(X, allow_nan=self._allow_nan))
        out = self.program_.postprocess_predict(self._raw_predict(X, fhe))
        classes = getattr(self._final(), "classes_", None)
        if classes is not None and not getattr(self.program_, "returns_labels", False):
            return np.asarray(classes)[out]
        return out

    def predict_proba(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        if fhe == FheMode.DISABLE:
            return self.sklearn_model.predict_proba(to_numpy_2d(X, allow_nan=self._allow_nan))
        return self.program_.postprocess_proba(self._raw_predict(X, fhe))

    def decision_function(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        if fhe == FheMode.DISABLE:
            return self.sklearn_model.decision_function(to_numpy_2d(X, allow_nan=self._allow_nan))
        return self.program_.postprocess_decision(self._raw_predict(X, fhe))

    def transform(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        if fhe == FheMode.DISABLE:
            return _dense(self.sklearn_model.transform(to_numpy_2d(X, allow_nan=self._allow_nan)))
        return self.program_.postprocess_transform(self._raw_predict(X, fhe))

    @property
    def classes_(self):
        return self._final().classes_


def make_pipeline(*steps, **kwargs):
    """Like sklearn.pipeline.make_pipeline, returning an encrypted-inference Pipeline."""
    return Pipeline(steps=sk_pipe.make_pipeline(*[_unwrap(s) for s in steps]).steps, **kwargs)


__all__ = ["Pipeline", "make_pipeline", "TransformProgram", "PipelineProgram", "build_map", "is_client_side"] + _created
