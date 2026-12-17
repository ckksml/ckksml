"""Meta-estimators of scikit-learn whose prediction combines models ckksml supports.

Two constructions, both exact (no approximation beyond those of the base models):

1. Composition into one linear form. When every base model is linear, voting, stacking, bagging,
   multi-output and regressor chains compute a linear function of x; its weights are composed before
   compilation and the linear program evaluates it.
   VotingRegressor, StackingRegressor, StackingClassifier (stack_method="decision_function"),
   MultiOutputRegressor, RegressorChain, BaggingRegressor (linear base).

2. Encrypted base outputs, clear combination on the client. The base decision functions are
   computed on encrypted data (stacked as one multi-output linear program, or the base model's own
   program); after decryption the client applies scikit-learn's combination rule, as it already
   applies the sigmoid or the softmax of a single model.
   VotingClassifier, OneVsRestClassifier, OneVsOneClassifier, OutputCodeClassifier,
   MultiOutputClassifier, CalibratedClassifierCV, FixedThresholdClassifier,
   TunedThresholdClassifierCV, TransformedTargetRegressor.

3. ClassifierChain: each link's label is an input of the next links, so the labels are computed in
   FHE with composite signs (``ChainProgram``); the depth grows with the length of the chain.

The client therefore receives the decrypted base outputs (as for per-tree outputs of ensembles) and
the combination parameters (voting weights, calibrators, thresholds, target transformer); never the
base model weights.
"""


import numpy as np
from sklearn import calibration as sk_cal
from sklearn import compose as sk_compose
from sklearn import ensemble as sk_ens
from sklearn import model_selection as sk_ms
from sklearn import multiclass as sk_mc
from sklearn import multioutput as sk_mo
from sklearn.utils.multiclass import _ovr_decision_function

from ..base import BaseCKKSEstimator, CKKSClassifierMixin, CKKSRegressorMixin, model_classes_for
from ..programs.linear import _sigmoid, build_linear_program, proba_from_decision, proba_rule
from .linear_model import CLASSIFIER_EXTRA, _LinearClassifierBase, _LinearRegressorBase


# ==============================================================================================
# helpers
# ==============================================================================================
def ckks_class_for(est):
    """The ckksml estimator class wrapping the scikit-learn class of ``est``."""
    found = model_classes_for(type(est))
    if found:
        return found[0]
    raise ValueError(f"{type(est).__name__} is not supported as a base estimator for encrypted inference")


def _wrap(est, meta):
    cls = ckks_class_for(est)
    keys = ("ckks_params", "clip_inputs", "input_margin", "input_bounds")
    kw = {k: getattr(meta, k) for k in keys if hasattr(meta, k)}
    return cls.from_sklearn_model(est, **kw)


class LinearUnit:
    """Linear decision function (classifiers) or prediction (regressors) of a fitted base model."""

    proba_rule = "default"

    def __init__(self, est, meta=None):
        if type(est).__name__ == "_ConstantPredictor":   # scikit-learn's stand-in for a single-class target
            d = int(meta.sklearn_model_.n_features_in_)
            self.W, self.b = np.zeros((1, d)), np.asarray(est.y_, dtype=np.float64).reshape(1)
            self.classifier, self.multinomial, self.has_proba, self.n_out = True, False, True, 1
            return
        w = _wrap(est, meta)
        if not isinstance(w, (_LinearRegressorBase, _LinearClassifierBase)):
            raise ValueError(f"{type(est).__name__} is not a linear model; this meta-estimator needs linear bases")
        W, b = w._linear_params()
        self.W = np.atleast_2d(np.asarray(W, dtype=np.float64))
        b = np.atleast_1d(np.asarray(b, dtype=np.float64)).reshape(-1)
        self.b = np.repeat(b, self.W.shape[0]) if b.size == 1 and self.W.shape[0] > 1 else b
        self.classifier = isinstance(w, _LinearClassifierBase)
        self.multinomial = w._is_multinomial() if self.classifier else False
        self.has_proba = hasattr(est, "predict_proba")
        self.proba_rule = proba_rule(est) if self.classifier else "default"
        self.n_out = self.W.shape[0]


def unit_proba(raw, multinomial, rule="default"):
    """scikit-learn's probabilities of a linear classifier from its decision values. ``multinomial`` may be
    the pair (multinomial, proba_rule) of a LinearUnit."""
    if isinstance(multinomial, tuple):
        multinomial, rule = multinomial
    return proba_from_decision(raw, multinomial, rule)


def unit_predict(raw):
    """Index of the predicted class of a linear classifier from its decision values."""
    return (raw[:, 0] > 0).astype(int) if raw.shape[1] == 1 else np.argmax(raw, axis=1)


class PostProgram:
    """A compiled program whose clear post-processing is replaced by ``post``. Everything else
    (layout, forward pass, ranges, client view) is the wrapped program's."""

    def __init__(self, inner, post):
        self.inner, self.post = inner, post

    def __getattr__(self, name):
        if name in ("inner", "post"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def postprocess_predict(self, raw):
        return self.post.predict(self.inner, raw)

    def postprocess_proba(self, raw):
        return self.post.proba(self.inner, raw)

    def postprocess_decision(self, raw):
        return self.post.decision(self.inner, raw)

    def client_view(self):
        view = PostProgram(self.inner.client_view(), self.post)
        if "returns_labels" in self.__dict__:
            view.returns_labels = self.returns_labels
        return view

    def describe(self):
        d = dict(self.inner.describe())
        d["client_combination"] = type(self.post).__name__
        return d


class _Post:
    def predict(self, inner, raw):
        raise NotImplementedError

    def proba(self, inner, raw):
        raise ValueError("predict_proba is not available for this model in FHE")

    def decision(self, inner, raw):
        raise ValueError("decision_function is not available for this model in FHE")


def _stacked_program(meta, X, units: list[LinearUnit], post: _Post):
    W = np.vstack([u.W for u in units])
    b = np.concatenate([u.b for u in units])
    prog = build_linear_program(meta, X, W, b, task="regression", output="score")
    return PostProgram(prog, post)


def _slices(units):
    out, s = [], 0
    for u in units:
        out.append(slice(s, s + u.n_out))
        s += u.n_out
    return out


META_EXTRA = {"fhe_output": "score"}


# ==============================================================================================
# 1. compositions into one linear form
# ==============================================================================================
class _ComposedRegressor(CKKSRegressorMixin, BaseCKKSEstimator):
    _extra_params = META_EXTRA

    def _compose(self):
        raise NotImplementedError

    def _make_program(self, X):
        W, b = self._compose()
        return build_linear_program(self, X, W, b, task="regression", output="score")


class VotingRegressor(_ComposedRegressor):
    """Weighted average of linear regressors = one linear form."""

    sklearn_model_class = sk_ens.VotingRegressor

    def _compose(self):
        sk = self.sklearn_model_
        units = [LinearUnit(e, self) for e in sk.estimators_]
        w = np.ones(len(units)) if sk.weights is None else np.asarray(sk._weights_not_none, dtype=np.float64)
        return sum(wi * u.W for wi, u in zip(w, units)) / w.sum(), sum(wi * u.b for wi, u in zip(w, units)) / w.sum()


class StackingRegressor(_ComposedRegressor):
    """Linear final estimator on the predictions of linear regressors (and x with passthrough)."""

    sklearn_model_class = sk_ens.StackingRegressor

    def _compose(self):
        sk = self.sklearn_model_
        units = [LinearUnit(e, self) for e in sk.estimators_]
        final = LinearUnit(sk.final_estimator_, self)
        Wf, bf = final.W, final.b
        W, b, col = np.zeros((Wf.shape[0], units[0].W.shape[1])), bf.copy(), 0
        for u in units:
            W += Wf[:, col:col + u.n_out] @ u.W
            b += Wf[:, col:col + u.n_out] @ u.b
            col += u.n_out
        if sk.passthrough:
            W += Wf[:, col:]
        return W, b


class MultiOutputRegressor(_ComposedRegressor):
    """One linear regressor per target = one multi-output linear form."""

    sklearn_model_class = sk_mo.MultiOutputRegressor

    def _compose(self):
        units = [LinearUnit(e, self) for e in self.sklearn_model_.estimators_]
        return np.vstack([u.W for u in units]), np.concatenate([u.b for u in units])


class RegressorChain(_ComposedRegressor):
    """Chain of linear regressors: each target is a linear form of x and of the previous targets,
    hence a linear form of x."""

    sklearn_model_class = sk_mo.RegressorChain

    def _compose(self):
        sk = self.sklearn_model_
        units = [LinearUnit(e, self) for e in sk.estimators_]
        d = units[0].W.shape[1]
        Ws, bs = [], []
        for c, u in enumerate(units):                    # y_c = w_x.x + sum_{p < c} w_p y_p + b
            w_x, w_prev = u.W[0, :d], u.W[0, d:d + c]
            Wc = w_x + sum(w_prev[p] * Ws[p] for p in range(c))
            bc = u.b[0] + sum(w_prev[p] * bs[p] for p in range(c))
            Ws.append(Wc)
            bs.append(bc)
        inv = np.empty(len(sk.order_), dtype=int)
        inv[np.asarray(sk.order_)] = np.arange(len(sk.order_))
        return np.vstack(Ws)[inv], np.asarray(bs)[inv]


class StackingClassifier(CKKSClassifierMixin, BaseCKKSEstimator):
    """Linear final classifier on the decision functions of linear classifiers (stack_method=
    "decision_function"), and x with passthrough: one linear decision function of x. The final
    estimator's probabilities and label can also be computed in FHE (``fhe_output``)."""

    sklearn_model_class = sk_ens.StackingClassifier
    _extra_params = CLASSIFIER_EXTRA

    def _make_program(self, X):
        sk = self.sklearn_model_
        if any(m != "decision_function" for m in sk.stack_method_):
            raise ValueError("StackingClassifier: encrypted inference needs stack_method='decision_function' "
                             f"(got {sk.stack_method_}); probabilities of the base models are not linear")
        units = [LinearUnit(e, self) for e in sk.estimators_]
        final = LinearUnit(sk.final_estimator_, self)
        Wf, bf = final.W, final.b
        W, b, col = np.zeros((Wf.shape[0], units[0].W.shape[1])), bf.copy(), 0
        for u in units:
            W += Wf[:, col:col + u.n_out] @ u.W
            b += Wf[:, col:col + u.n_out] @ u.b
            col += u.n_out
        if sk.passthrough:
            W += Wf[:, col:]
        return build_linear_program(self, X, W, b, task="classification", multinomial=final.multinomial)


# ==============================================================================================
# 2. encrypted base outputs, combination on the client
# ==============================================================================================
class _VotingPost(_Post):
    def __init__(self, slices, multinomial, weights, voting, n_classes):
        self.slices, self.multinomial, self.weights, self.voting, self.n_classes = (
            slices, multinomial, weights, voting, n_classes)

    def proba(self, inner, raw):
        if self.voting != "soft":
            raise ValueError("predict_proba is not available when voting='hard'")
        P = [unit_proba(raw[:, s], m) for s, m in zip(self.slices, self.multinomial)]
        return np.average(np.stack(P), axis=0, weights=self.weights)

    def predict(self, inner, raw):
        if self.voting == "soft":
            return np.argmax(self.proba(inner, raw), axis=1)
        preds = np.stack([unit_predict(raw[:, s]) for s in self.slices], axis=1)
        w = np.ones(len(self.slices)) if self.weights is None else self.weights
        return np.array([np.argmax(np.bincount(row, weights=w, minlength=self.n_classes)) for row in preds])


class VotingClassifier(CKKSClassifierMixin, BaseCKKSEstimator):
    """Soft or hard voting of linear classifiers: the base decision functions are encrypted, the vote
    (or the average of probabilities) is taken on the client."""

    sklearn_model_class = sk_ens.VotingClassifier
    _extra_params = META_EXTRA

    def _make_program(self, X):
        sk = self.sklearn_model_
        units = [LinearUnit(e, self) for e in sk.estimators_]
        if sk.voting == "soft" and not all(u.has_proba for u in units):
            raise ValueError("soft voting needs base models with predict_proba")
        w = None if sk.weights is None else np.asarray(sk._weights_not_none, dtype=np.float64)
        rules = [(u.multinomial, u.proba_rule) for u in units]
        post = _VotingPost(_slices(units), rules, w, sk.voting, len(sk.classes_))
        return _stacked_program(self, X, units, post)


class _OvRPost(_Post):
    def __init__(self, n_classes, has_proba):
        self.n_classes, self.has_proba = n_classes, has_proba

    def decision(self, inner, raw):
        return raw[:, 0] if raw.shape[1] == 1 else raw

    def predict(self, inner, raw):
        if raw.shape[1] == 1:
            return (raw[:, 0] > 0).astype(int)
        maxima = np.full(len(raw), -np.inf)
        argmaxima = np.zeros(len(raw), dtype=int)
        for i in range(raw.shape[1]):          # scikit-learn's loop: ties go to the last estimator
            np.maximum(maxima, raw[:, i], out=maxima)
            argmaxima[maxima == raw[:, i]] = i
        return argmaxima

    def proba(self, inner, raw):
        if not self.has_proba:
            raise ValueError("the base estimator has no predict_proba")
        P = _sigmoid(raw)
        if raw.shape[1] == 1:
            return np.stack([1 - P[:, 0], P[:, 0]], axis=1)
        return P / P.sum(axis=1, keepdims=True)


class OneVsRestClassifier(CKKSClassifierMixin, BaseCKKSEstimator):
    """One linear binary classifier per class; their decision functions are encrypted and the client
    takes the argmax. ``predict_proba`` needs sigmoid-calibrated bases (e.g. LogisticRegression)."""

    sklearn_model_class = sk_mc.OneVsRestClassifier
    _extra_params = META_EXTRA

    def _make_program(self, X):
        sk = self.sklearn_model_
        if getattr(sk.label_binarizer_, "y_type_", "multiclass") == "multilabel-indicator":
            raise ValueError("multilabel OneVsRestClassifier is not supported in FHE")
        units = [LinearUnit(e, self) for e in sk.estimators_]
        if any(u.n_out != 1 or u.multinomial for u in units):
            raise ValueError("OneVsRestClassifier needs binary linear base classifiers")
        logistic = ("LogisticRegression", "LogisticRegressionCV")
        proba = all(u.has_proba for u in units) and all(type(e).__name__ in logistic for e in sk.estimators_)
        return _stacked_program(self, X, units, _OvRPost(len(sk.classes_), proba))


class _OvOPost(_Post):
    def __init__(self, n_classes):
        self.n_classes = n_classes

    def decision(self, inner, raw):
        Y = _ovr_decision_function((raw > 0).astype(int), raw, self.n_classes)
        return Y[:, 1] if self.n_classes == 2 else Y

    def predict(self, inner, raw):
        Y = self.decision(inner, raw)
        if self.n_classes == 2:
            return (Y > 0).astype(int)
        return np.argmax(Y, axis=1)


class OneVsOneClassifier(CKKSClassifierMixin, BaseCKKSEstimator):
    """One linear binary classifier per pair of classes; the client applies scikit-learn's vote with
    confidences to the decrypted pairwise decision values."""

    sklearn_model_class = sk_mc.OneVsOneClassifier
    _extra_params = META_EXTRA

    def _make_program(self, X):
        sk = self.sklearn_model_
        units = [LinearUnit(e, self) for e in sk.estimators_]
        if any(u.n_out != 1 for u in units):
            raise ValueError("OneVsOneClassifier needs binary linear base classifiers")
        return _stacked_program(self, X, units, _OvOPost(len(sk.classes_)))


class _CalibratedPost(_Post):
    """scikit-learn's _CalibratedClassifier.predict_proba applied to decrypted decision values."""

    def __init__(self, slices, folds, n_classes):
        self.slices, self.folds, self.n_classes = slices, folds, n_classes  # folds: [(pos_class_indices, calibrators)]

    def proba(self, inner, raw):
        n = self.n_classes
        out = np.zeros((len(raw), n))
        for s, (pos_idx, calibrators) in zip(self.slices, self.folds):
            pred = raw[:, s]
            proba = np.zeros((len(raw), n))
            for class_idx, this_pred, cal in zip(pos_idx, pred.T, calibrators):
                proba[:, class_idx + (1 if n == 2 else 0)] = cal.predict(this_pred)
            if n == 2:
                proba[:, 0] = 1.0 - proba[:, 1]
            else:
                den = proba.sum(axis=1, keepdims=True)
                proba = np.divide(proba, den, out=np.full_like(proba, 1.0 / n), where=den != 0)
            proba[(proba > 1.0) & (proba <= 1.0 + 1e-5)] = 1.0
            out += proba
        return out / len(self.folds)

    def predict(self, inner, raw):
        return np.argmax(self.proba(inner, raw), axis=1)


class CalibratedClassifierCV(CKKSClassifierMixin, BaseCKKSEstimator):
    """Calibrated linear classifier: the decision function of every fitted base model is encrypted;
    the client applies the fitted calibrators (sigmoid or isotonic) and averages them."""

    sklearn_model_class = sk_cal.CalibratedClassifierCV
    _extra_params = META_EXTRA

    def _make_program(self, X):
        sk = self.sklearn_model_
        units, folds = [], []
        for cc in sk.calibrated_classifiers_:
            if not hasattr(cc.estimator, "decision_function"):
                raise ValueError("CalibratedClassifierCV: the base model needs a linear decision_function")
            u = LinearUnit(cc.estimator, self)
            units.append(u)
            pos = np.searchsorted(cc.classes, cc.estimator.classes_)
            folds.append((pos, list(cc.calibrators)))
        return _stacked_program(self, X, units, _CalibratedPost(_slices(units), folds, len(sk.classes_)))


class _ThresholdPost(_Post):
    def __init__(self, response, threshold, pos_label, classes):
        self.response, self.threshold, self.classes = response, threshold, np.asarray(classes)
        self.pos_label = pos_label

    def _score(self, inner, raw):
        pos = 1 if self.pos_label is None else int(np.flatnonzero(self.classes == self.pos_label)[0])
        if self.response == "predict_proba":
            return inner.postprocess_proba(raw)[:, pos]
        s = np.ravel(inner.postprocess_decision(raw))
        return -s if pos == 0 else s

    def predict(self, inner, raw):
        if self.pos_label is None:
            mapping = np.array([0, 1])
        else:
            p = int(np.flatnonzero(self.classes == self.pos_label)[0])
            mapping = np.array([1 - p, p])
        return mapping[(self._score(inner, raw) >= self.threshold).astype(int)]

    def proba(self, inner, raw):
        return inner.postprocess_proba(raw)

    def decision(self, inner, raw):
        return inner.postprocess_decision(raw)


class _ThresholdBase(CKKSClassifierMixin, BaseCKKSEstimator):
    _extra_params = META_EXTRA

    def _threshold(self, response):
        raise NotImplementedError

    def _make_program(self, X):
        sk = self.sklearn_model_
        base = sk.estimator_
        rm = sk.response_method
        if rm == "auto":
            rm = "predict_proba" if hasattr(base, "predict_proba") else "decision_function"
        inner = _wrap(base, self)._make_program(X)
        return PostProgram(inner, _ThresholdPost(rm, self._threshold(rm), self._pos_label(), sk.classes_))

    def _pos_label(self):
        return self.sklearn_model_.pos_label


class FixedThresholdClassifier(_ThresholdBase):
    """Binary classifier with a fixed decision threshold on the base model's probability or decision
    function. The base model's program runs in FHE; the threshold is applied by the client."""

    sklearn_model_class = sk_ms.FixedThresholdClassifier

    def _threshold(self, response):
        t = self.sklearn_model_.threshold
        if t == "auto":
            return 0.5 if response == "predict_proba" else 0.0
        return float(t)


class TunedThresholdClassifierCV(_ThresholdBase):
    """Binary classifier with a cross-validated threshold (``best_threshold_``), applied by the client."""

    sklearn_model_class = sk_ms.TunedThresholdClassifierCV

    def _threshold(self, response):
        return float(self.sklearn_model_.best_threshold_)

    def _pos_label(self):
        return self.sklearn_model_._curve_scorer._get_pos_label()


class _TargetPost(_Post):
    def __init__(self, transformer, training_dim):
        self.transformer, self.training_dim = transformer, training_dim

    def predict(self, inner, raw):
        y = np.asarray(inner.postprocess_predict(raw))
        y2 = y.reshape(-1, 1) if y.ndim == 1 else y
        out = self.transformer.inverse_transform(y2)
        if self.training_dim == 1 and out.ndim == 2 and out.shape[1] == 1:
            out = out.squeeze(axis=1)
        return out


class TransformedTargetRegressor(CKKSRegressorMixin, BaseCKKSEstimator):
    """Regressor on a transformed target: the inner regressor runs in FHE (any supported model), the
    client applies the inverse transform (``transformer_``) after decryption."""

    sklearn_model_class = sk_compose.TransformedTargetRegressor
    _extra_params = META_EXTRA

    def _make_program(self, X):
        sk = self.sklearn_model_
        inner = _wrap(sk.regressor_, self)._make_program(X)
        return PostProgram(inner, _TargetPost(sk.transformer_, sk._training_dim))



class _OutputCodePost(_Post):
    def __init__(self, code_book):
        self.code_book = np.asarray(code_book, dtype=np.float64)

    def predict(self, inner, raw):
        d = ((raw[:, None, :] - self.code_book[None, :, :]) ** 2).sum(axis=2)     # pairwise_distances_argmin
        return np.argmin(d, axis=1)


class OutputCodeClassifier(CKKSClassifierMixin, BaseCKKSEstimator):
    """Error-correcting output codes over linear binary classifiers: their decision values are
    encrypted, the client picks the nearest code word."""

    sklearn_model_class = sk_mc.OutputCodeClassifier
    _extra_params = META_EXTRA

    def _make_program(self, X):
        sk = self.sklearn_model_
        units = [LinearUnit(e, self) for e in sk.estimators_]
        if any(u.n_out != 1 for u in units):
            raise ValueError("OutputCodeClassifier needs binary linear base classifiers")
        if not all(hasattr(e, "decision_function") for e in sk.estimators_):
            raise ValueError("OutputCodeClassifier: base classifiers with a decision_function are needed")
        return _stacked_program(self, X, units, _OutputCodePost(sk.code_book_))


class _MultiOutputPost(_Post):
    """One linear classifier per output; returns labels (not indices), one column per output."""

    def __init__(self, slices, classes, multinomial, has_proba):
        self.slices, self.classes, self.multinomial, self.has_proba = slices, classes, multinomial, has_proba

    def predict(self, inner, raw):
        return np.stack([np.asarray(c)[unit_predict(raw[:, s])] for s, c in zip(self.slices, self.classes)], axis=1)

    def proba(self, inner, raw):
        if not all(self.has_proba):
            raise ValueError("the base estimators have no predict_proba")
        return [unit_proba(raw[:, s], m) for s, m in zip(self.slices, self.multinomial)]


class MultiOutputClassifier(CKKSClassifierMixin, BaseCKKSEstimator):
    """One linear classifier per output; the decision functions are encrypted, each output's label is
    taken by the client. ``predict`` returns labels, one column per output."""

    sklearn_model_class = sk_mo.MultiOutputClassifier
    _extra_params = META_EXTRA

    def _make_program(self, X):
        sk = self.sklearn_model_
        units = [LinearUnit(e, self) for e in sk.estimators_]
        post = _MultiOutputPost(_slices(units), [e.classes_ for e in sk.estimators_],
                                [(u.multinomial, u.proba_rule) for u in units], [u.has_proba for u in units])
        prog = _stacked_program(self, X, units, post)
        prog.returns_labels = True
        return prog

    def predict(self, X, fhe="disable"):
        from ..common.fhe_mode import FheMode

        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return self.sklearn_model_.predict(X)
        return self.program_.postprocess_predict(self._raw_predict(X, fhe))


# ==============================================================================================
# 3. classifier chains (labels fed forward in FHE)
# ==============================================================================================
class ChainProgram:
    """Feature-major program for a chain of linear binary classifiers. Link c computes
    z_c = w_c.[x, y_0, ..., y_{c-1}] + b_c and y_c = step(z_c / R_c), where R_c bounds |z_c| over the
    clipping box and y in [0, 1] (interval arithmetic). The decision values z_c are returned; the client
    reads the labels (z_c > 0) and the probabilities (sigmoid of z_c for logistic links)."""

    def __init__(self, box, clip, links, approx, order):
        from ..programs.core import CKKSProgram

        self._base = CKKSProgram(box, clip, packing="feature")
        self.box, self.clip, self.packing = box, clip, "feature"
        self.links, self.approx, self.order = links, approx, np.asarray(order)
        self.input_transform = None

    def trace_counts(self, slots):
        return [1]

    def extra_rotations(self, slots):
        return set()

    def preprocess(self, X):
        return self._base.preprocess(X)

    def layout(self, slots, n_samples):
        from ..programs.core import FeatureMajorLayout

        return FeatureMajorLayout(len(self.box.lo), slots, n_samples, fill=self.box.center)

    def value_bound(self):
        xmax = np.maximum(np.abs(self.box.lo), np.abs(self.box.hi))
        bound = float(max(xmax.max(), 1.0))
        for (W, b), R in zip(self.links, self.approx["R"]):
            bound = max(bound, R, float(np.abs(W[: len(xmax)]) @ xmax + np.abs(W[len(xmax):]).sum() * 1.1 + abs(b)))
        return bound

    def forward(self, B, inputs, layout, group):
        ys, zs = [], []
        for (W, b), R in zip(self.links, self.approx["R"]):
            z = B.wsum(list(inputs) + ys, W, float(b))
            zs.append(z)
            ys.append(B.step(B.mul(z, 1.0 / R), self.approx["sign"]))
        return zs

    def client_view(self):
        import copy

        view = copy.copy(self)
        view.links, view.approx = [], {}
        return view

    def _reorder(self, M):
        inv = np.empty(len(self.order), dtype=int)
        inv[self.order] = np.arange(len(self.order))
        return M[:, inv]

    def postprocess_predict(self, raw):
        return self._reorder((raw > 0).astype(np.float64))

    def postprocess_proba(self, raw):
        return self._reorder(_sigmoid(raw))

    def postprocess_decision(self, raw):
        return self._reorder(raw)

    def describe(self):
        return {"model": "classifier_chain", "links": len(self.links), "sign": self.approx["sign"].to_dict()}


class ClassifierChain(CKKSClassifierMixin, BaseCKKSEstimator):
    """Chain of linear binary classifiers (multilabel). The labels of the earlier links are computed in
    FHE with composite signs and fed to the later links. ``predict`` returns the label matrix."""

    sklearn_model_class = sk_mo.ClassifierChain
    _extra_params = {"fhe_output": "score", "sign_quantile": 1e-3, "sign_eps": None, "sign_tol": 1e-2}

    def _make_program(self, X):
        from ..ckks.approx import SignApprox
        from ..programs.core import InputBox

        sk = self.sklearn_model_
        if getattr(sk, "chain_method_", "predict") != "predict":
            raise ValueError("ClassifierChain: only chain_method='predict' is supported in FHE (the later links "
                             "read the labels of the earlier ones)")
        units = [LinearUnit(e, self) for e in sk.estimators_]
        if any(u.n_out != 1 for u in units):
            raise ValueError("ClassifierChain needs binary linear base classifiers")
        box = InputBox(X, self.input_margin, getattr(self, "input_bounds", None))
        Xc = box.with_center(box.clip(X) if self.clip_inputs else X)
        d = X.shape[1]
        links, R, margins = [], [], []
        Y = np.zeros((len(Xc), 0))
        slack = 1.05 * float(self.sign_tol)       # step outputs lie within sign_tol of {0, 1}
        lo_y, hi_y = -slack, 1.0 + slack
        for u in units:
            w, b = u.W[0], float(u.b[0])
            wx, wy = w[:d], w[d:]
            lo = b + np.minimum(wx * box.lo, wx * box.hi).sum() + np.minimum(wy * lo_y, wy * hi_y).sum()
            hi = b + np.maximum(wx * box.lo, wx * box.hi).sum() + np.maximum(wy * lo_y, wy * hi_y).sum()
            Rc = max(abs(lo), abs(hi), 1e-12)
            z = Xc @ wx + Y @ wy + b
            margins.append(np.abs(z) / Rc)
            Y = np.hstack([Y, (z > 0).astype(np.float64)[:, None]])
            links.append((w, b))
            R.append(Rc)
        m = np.concatenate(margins)
        m = m[m > 0]
        eps = self.sign_eps or (float(np.quantile(m, self.sign_quantile)) if m.size else 1e-3)
        sign = SignApprox.design(float(np.clip(eps, 2.0 ** -14, 0.25)), tol=self.sign_tol)
        prog = ChainProgram(box, self.clip_inputs, links, {"R": R, "sign": sign}, sk.order_)
        prog.returns_labels = True
        return prog

    def predict(self, X, fhe="disable"):
        from ..common.fhe_mode import FheMode

        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return self.sklearn_model_.predict(X)
        return self.program_.postprocess_predict(self._raw_predict(X, fhe))
