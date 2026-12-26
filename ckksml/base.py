"""Base classes: scikit-learn estimators whose inference can run on CKKS-encrypted data.

Life cycle:

    model = LogisticRegression(C=0.5, fhe_output="proba")      # every sklearn parameter + CKKS ones
    model.fit(X_train, y_train)                                 # trains the sklearn model in the clear
    model.compile(X_train)                                      # calibrates ranges, builds the CKKS program,
                                                                # measures depth/rotations, picks parameters
    model.predict(X_test, fhe="disable" | "simulate" | "execute")

What happens in ``predict(..., fhe="execute")`` (``_fhe_run``):

    client:  clip inputs to the calibrated box -> pack into slot vectors -> encrypt
    server:  program.forward(the library's evaluator, ciphertexts)  (only evaluation keys needed)
    client:  decrypt -> unpack -> clear post-processing (only what is NOT done in FHE)

Each model provides a ``CKKSProgram`` (see ``program.py``) describing packing, the
encrypted forward pass and the clear post-processing.
"""

import copy
import functools
import inspect
import os
import textwrap
import time
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from . import engine
from .ckks.backend import DepthTracker, NumpyBackend, Refresher, Tracked
from .ckks.context import CKKSContext
from .ckks.libraries import PREFERENCE, SIMULATION, available_backends, get_library
from .ckks.params import CKKSParams
from .common.exceptions import NotCompiledError
from .common.fhe_mode import FheMode
from .common.utils import to_numpy_2d

_ALL_MODELS = []

# parameters every CKKS estimator accepts on top of the scikit-learn ones
COMMON_EXTRA_PARAMS: dict[str, Any] = {
    "ckks_params": None,        # CKKSParams | dict | None (defaults: 128-bit, auto depth/scale/ring)
    "clip_inputs": True,        # clip client inputs to the calibration box (guarantees approximation ranges)
    "input_margin": 0.0,        # relative widening of the calibration box
    # how the box is chosen: None (data min/max), (n_features, 2) array, QuantileBounds, DPBounds
    "input_bounds": None,
    "packing": "auto",          # "auto" | "feature" | "sample" (models that support both)
}


def _usage_example(cls, sig) -> str:
    """The four lines of the class docstring that show fit, compile and an encrypted prediction."""
    supervised = issubclass(cls, (ClassifierMixin, RegressorMixin))
    required = [p.name for p in sig.parameters.values()
                if p.name != "self" and p.default is inspect.Parameter.empty
                and p.kind is not inspect.Parameter.VAR_KEYWORD]
    if cls.__name__ == "Pipeline":
        make, supervised = 'Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])', True
    else:
        make = f"{cls.__name__}({', '.join(f'{r}=...' for r in required)})"
    method = "predict" if supervised or not hasattr(cls, "transform") else "transform"
    lines = [(f"model = {make}", ""),
             ("model.fit(X_train, y_train)" if supervised else "model.fit(X_train)",
              "in the clear, as in scikit-learn"),
             ("model.compile(X_train)", "input range and CKKS parameters"),
             (f'model.{method}(X_new, fhe="execute")', "encrypt, compute on ciphertexts, decrypt")]
    width = max(len(code) for code, note in lines if note)
    return "\n".join(f"    {code:<{width}}  # {note}" if note else f"    {code}" for code, note in lines)


def _install_init(cls):
    """Give ``cls`` an ``__init__`` whose signature = sklearn parameters + CKKS parameters.

    scikit-learn discovers parameters through ``inspect.signature(cls.__init__)``; setting
    ``__signature__`` makes get_params/set_params/clone and GridSearchCV work with *all* parameters
    of the installed scikit-learn version, without hand-copying them.
    """
    params = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    seen = {"self"}
    sk_cls = cls.sklearn_model_class
    positional = True   # the leading positional parameters of the first source stay positional, as in
    for i, src in enumerate(_signature_sources(cls)):   # scikit-learn (Pipeline(steps), KMeans(8), ...)
        for p in inspect.signature(src.__init__).parameters.values():
            if p.name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                if p.kind == p.VAR_POSITIONAL or p.kind == p.VAR_KEYWORD:
                    positional = False
                continue
            if p.kind != p.POSITIONAL_OR_KEYWORD or i > 0:
                positional = False
            if p.name in seen:
                continue
            params.append(p if positional else p.replace(kind=inspect.Parameter.KEYWORD_ONLY))
            seen.add(p.name)
    for extra_cls in reversed(cls.__mro__):
        for name, default in getattr(extra_cls, "_extra_params", {}).items():
            if name in seen:
                params = [q.replace(default=default) if q.name == name else q for q in params]
                continue
            params.append(inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default))
            seen.add(name)
    sig = inspect.Signature(params)

    def __init__(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        for k, v in bound.arguments.items():
            if k != "self":
                setattr(self, k, v)

    ckks_params = sorted(n for n in seen if n not in _sk_names(cls))
    sk_module = ".".join(part for part in sk_cls.__module__.split(".") if not part.startswith("_"))
    __init__.__signature__ = sig
    __init__.__doc__ = (f"{cls.__name__}: all parameters of {sk_module}.{sk_cls.__name__}"
                        f" plus CKKS parameters {ckks_params}.")
    cls.__init__ = __init__
    extra = textwrap.fill(f"Same parameters, ``fit`` and clear predictions as ``{sk_module}.{sk_cls.__name__}``, "
                          f"plus the CKKS parameters {', '.join(ckks_params)}, whose defaults suit most uses.",
                          width=100)
    usage = (f"{extra}\n\nUsage::\n\n{_usage_example(cls, sig)}\n\n"
             f"``fhe=\"simulate\"`` runs the same computation without encryption, to check it quickly.\n\n"
             f"Documentation: https://ckksml.org/models/{cls.__name__}.html\n")
    own = cls.__dict__.get("__doc__")
    cls.__doc__ = (f"{own.rstrip()}\n\n" if own else
                   f"{sk_cls.__name__} of ``{sk_module}`` with encrypted inference.\n\n") + usage


def _signature_sources(cls):
    """Classes whose __init__ signatures define the wrapped model's parameters (e.g. XGBoost's
    XGBClassifier forwards **kwargs to XGBModel, so both are needed)."""
    return getattr(cls, "_signature_sources", None) or (cls.sklearn_model_class,)


def _sk_names(cls):
    names = set()
    for src in _signature_sources(cls):
        names |= {p.name for p in inspect.signature(src.__init__).parameters.values()
                  if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    return names


class CKKSCircuit:
    """What ``compile`` returns: the crypto context and the compiled program (``model.fhe_circuit_``)."""

    def __init__(self, context: CKKSContext, program, tracker: DepthTracker):
        self.context = context
        self.program = program
        self.op_counts = dict(tracker.ops)
        self.program_depth = tracker.max_depth

    def keygen(self, force: bool = False):
        return self.context.keygen(force=force)

    def describe(self) -> dict[str, Any]:
        d = dict(self.context.describe())
        d["program_depth"] = self.program_depth
        d["op_counts_per_group"] = self.op_counts
        d.update(self.program.describe())
        return d

    def key_sizes(self):
        return self.context.key_sizes()


class FHEPlan:
    """What each CKKS backend needs to run a compiled model, from ``model.fhe_plan()``.

    ``rows`` holds one dict per backend: ``backend``, ``installed``, ``used`` (the backend ``compile`` chose),
    ``fits`` (None when the backend is not installed), and when it fits ``depth``, ``ring_dim``, ``slots``,
    ``scale_bits``, ``rotations`` and ``key_bytes`` (memory of the evaluation keys, None when the library does
    not tell it before generating them), and ``bootstraps`` (per group of samples) when the model bootstraps there;
    otherwise ``reason``. Printing the plan shows a table.
    """

    _COLUMNS = (("backend", "backend"), ("fits", "fits"), ("depth", "depth"), ("ring_dim", "ring"),
                ("slots", "slots"), ("rotations", "rotations"), ("key_bytes", "keys"))

    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def __iter__(self):
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, backend: str) -> dict[str, Any]:
        for row in self.rows:
            if row["backend"] == backend:
                return row
        raise KeyError(backend)

    @staticmethod
    def _cell(key: str, row: dict[str, Any]) -> str:
        value = row.get(key)
        if key == "backend":
            return value + (" (used)" if row["used"] else "")
        if key == "fits":
            return "not installed" if value is None else ("yes" if value else "no")
        if value is None:
            return "-" if row.get("fits") else ""
        if key == "ring_dim":
            return f"2^{int(value).bit_length() - 1}"
        if key == "key_bytes":
            return f"{value / 2**20:,.0f} MiB" if value >= 2**20 else f"{value / 2**10:,.0f} KiB"
        return str(value)

    def __repr__(self) -> str:
        table = [[title for _, title in self._COLUMNS]]
        table += [[self._cell(key, row) for key, _ in self._COLUMNS] for row in self.rows]
        widths = [max(len(r[i]) for r in table) for i in range(len(self._COLUMNS))]
        lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in table]
        lines += [f"{row['backend']}: {row['reason']}" for row in self.rows if row.get("reason")]
        lines += [f"{row['backend']}: bootstraps, {row['bootstraps']} times per group of samples (depth: levels "
                  "between two bootstraps)" for row in self.rows if "bootstraps" in row]
        if any(row.get("fits") and row.get("key_bytes") is None for row in self.rows):
            lines.append("keys -: the library tells the size only once the keys exist (model.fhe_circuit_.key_sizes())")
        return "\n".join(lines)


def strip_caches(program):
    """A shallow copy of ``program`` without its per-context caches (encoded plaintexts)."""
    p = copy.copy(program)
    for attr in ("_chunk_cache", "_cache"):
        if hasattr(p, attr):
            setattr(p, attr, {})
    return p


def _requires_fit(est) -> bool:
    """The estimator tag ``requires_fit``."""
    return bool(get_tags(est).requires_fit)


def _feature_names(X):
    """The column names of a DataFrame when they are all strings, as scikit-learn records them; else None."""
    columns = getattr(X, "columns", None)
    if columns is None or len(columns) == 0 or not all(isinstance(c, str) for c in columns):
        return None
    return np.asarray(columns, dtype=object)


def _check_feature_names(est, X):
    """scikit-learn's checks between the column names seen in fit and those of X."""
    fitted, names = est.__dict__.get("feature_names_in_"), _feature_names(X)
    name = type(est).__name__
    if fitted is None and names is None:
        return
    if fitted is None:
        warnings.warn(f"X has feature names, but {name} was fitted without feature names", UserWarning,
                      stacklevel=4)
    elif names is None:
        warnings.warn(f"X does not have valid feature names, but {name} was fitted with feature names",
                      UserWarning, stacklevel=4)
    elif len(fitted) != len(names) or (fitted != names).any():
        raise ValueError("The feature names should match those that were passed during fit.")


def _feature_names_hook(kind):
    """Record (kind "fit") or check (kind "check") the column names of X, once per public call: methods
    that call other public methods (fit_transform -> fit, score -> predict) check only at the outer call.
    Kind "partial" (partial_fit) records on the first call and checks on the next ones."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            if self.__dict__.get("_ckksml_in_call"):
                return fn(self, *args, **kwargs)
            X = args[0] if args else kwargs.get("X")
            record = kind == "fit" or (kind == "partial" and "sklearn_model_" not in self.__dict__)
            self.__dict__["_ckksml_in_call"] = True
            try:
                if not record and X is not None:
                    _check_feature_names(self, X)
                out = fn(self, *args, **kwargs)
            finally:
                del self.__dict__["_ckksml_in_call"]
            if record:
                names = _feature_names(X)
                if names is None:
                    self.__dict__.pop("feature_names_in_", None)
                else:
                    self.feature_names_in_ = names
            return out

        wrapper._ckksml_names = True
        if not fn.__doc__ and fn.__name__ in _METHOD_DOCS:
            wrapper.__doc__ = _method_doc(fn.__name__)
        elif not fn.__doc__ and fn.__name__ in _FIT_DOCS:
            wrapper.__doc__ = _FIT_DOCS[fn.__name__]
        return wrapper

    return decorate


_FHE_DOC = """fhe : {"disable", "simulate", "execute"}, default="disable"
    "disable" runs the scikit-learn model in the clear. "execute" encrypts X, computes on the
    ciphertexts and decrypts the result. "simulate" runs the same computation without encryption,
    which is much faster and gives the same result up to about 1e-7. "simulate" and "execute" need
    ``compile(X)`` first."""

_METHOD_DOCS = {
    "predict": ("Predict, in the clear or on encrypted data.",
                "y_pred : ndarray\n    The predictions, in the form the scikit-learn model returns them."),
    "predict_proba": ("Class probabilities, in the clear or on encrypted data.",
                      "proba : ndarray of shape (n_samples, n_classes)\n    Columns in the order of ``classes_``."),
    "decision_function": ("Decision scores, in the clear or on encrypted data.",
                          "scores : ndarray\n    As the scikit-learn model's ``decision_function``."),
    "transform": ("Transform, in the clear or on encrypted data.",
                  "X_new : ndarray of shape (n_samples, n_components)\n    The transformed samples."),
    "score_samples": ("Per-sample scores, in the clear or on encrypted data.",
                      "scores : ndarray of shape (n_samples,)\n    As the scikit-learn model's ``score_samples``."),
}


_FIT_DOCS = {
    "fit": "Train the model in the clear, as scikit-learn does; returns the estimator.",
    "fit_transform": "Fit, then transform X in the clear; returns the transformed samples.",
    "fit_predict": "Fit, then predict on X in the clear; returns the predictions.",
}


def _method_doc(name):
    summary, returns = _METHOD_DOCS[name]
    return (f"{summary}\n\nParameters\n----------\nX : array-like of shape (n_samples, n_features)\n"
            f"    Samples. Under encryption, values outside the range seen by ``compile`` can be clipped to it,\n"
            f"    with a ``CKKSInputRangeWarning``.\n{_FHE_DOC}\n\nReturns\n-------\n{returns}\n")


_FEW_CALIBRATION_SAMPLES = 10   # compile on fewer samples warns that the calibrated range is narrow

_FIT_METHODS = ("fit", "fit_transform", "fit_predict")
_CHECKED_METHODS = ("predict", "predict_proba", "predict_log_proba", "decision_function", "transform",
                    "score_samples", "score", "compile", "partial_fit")


def _hook_names(cls, name):
    """Hook the method ``name`` where it is defined: in ``cls`` or in one of ckksml's own base classes
    (CKKSTransformerMixin, ...). Returns it when ``cls`` itself defines it."""
    owner = next((c for c in cls.__mro__ if name in c.__dict__), None)
    if owner is None or not owner.__module__.startswith("ckksml"):
        return None
    fn = owner.__dict__[name]
    if inspect.isfunction(fn) and not getattr(fn, "_ckksml_names", False):
        fn = _feature_names_hook("fit" if name in _FIT_METHODS else "check")(fn)
        setattr(owner, name, fn)
    return fn if owner is cls else None


def _wrapped_model(est):
    """The fitted scikit-learn model, or before fit an unfitted one with the same parameters."""
    model = est.__dict__.get("sklearn_model_")
    if model is None:
        model = est.sklearn_model_class(**est.get_sklearn_params())
    return model


def _wrapped_has(name):
    """available_if condition: the method exists when the wrapped model has it, as in scikit-learn
    (RandomForestClassifier has no decision_function, SVC(probability=False) no predict_proba)."""

    def check(est) -> bool:
        if name in getattr(type(est), "_own_methods", ()):
            return True
        try:
            model = _wrapped_model(est)
        except Exception:  # noqa: BLE001 - a model that cannot be built without fitting: keep the method
            return True
        return hasattr(model, name)

    return check


_OPTIONAL_METHODS = ("predict_proba", "predict_log_proba", "decision_function", "transform", "score_samples")

# Methods of the wrapped model that have no encrypted counterpart; they run in the clear, as in scikit-learn.
_CLEAR_METHODS = ("apply", "staged_predict", "staged_predict_proba", "staged_decision_function", "kneighbors",
                  "kneighbors_graph", "inverse_transform", "get_feature_names_out", "predict_joint_log_proba",
                  "score_samples")


def _clear_method(name):
    def method(self, *args, **kwargs):
        self.check_model_is_fitted()
        if args and hasattr(args[0], "columns"):   # the wrapped model was fitted on arrays
            args = (to_numpy_2d(args[0], **self._input_rules()), *args[1:])
        if (name == "get_feature_names_out" and not args and kwargs.get("input_features") is None
                and hasattr(self, "feature_names_in_")):
            kwargs["input_features"] = self.feature_names_in_   # the column names it never saw, as scikit-learn
        return getattr(self.sklearn_model_, name)(*args, **kwargs)

    method.__name__ = method.__qualname__ = name
    method.__doc__ = f"``{name}`` of the wrapped scikit-learn model, computed in the clear."
    return available_if(_wrapped_has(name))(_feature_names_hook("check")(method))


class BaseCKKSEstimator(BaseEstimator):
    """Common machinery. Subclasses set ``sklearn_model_class`` and implement ``_make_program``."""

    sklearn_model_class = None
    _extra_params: dict[str, Any] = COMMON_EXTRA_PARAMS

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in _FIT_METHODS + _CHECKED_METHODS:
            fn = _hook_names(cls, name)
            if name in _OPTIONAL_METHODS and inspect.isfunction(fn):
                setattr(cls, name, available_if(_wrapped_has(name))(fn))
        if cls.__dict__.get("sklearn_model_class") is not None:
            _install_init(cls)
            _ALL_MODELS.append(cls)

    # ------------------------------------------------------------------ sklearn plumbing
    def __getattr__(self, name: str):
        # expose the fitted attributes of the wrapped model (coef_, classes_, n_features_in_, ...)
        if name == "program_":
            raise NotCompiledError(
                f"{type(self).__name__} is not compiled: call compile(X_train) before an encrypted prediction "
                f"(fhe='simulate' or 'execute'); fhe='disable' needs only fit.")
        if name.endswith("_") and not name.startswith("__") and "sklearn_model_" in self.__dict__:
            return getattr(self.__dict__["sklearn_model_"], name)
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    @classmethod
    def _sklearn_param_names(cls):
        return [n for n in _sk_names(cls) if n != "self"]

    def get_sklearn_params(self) -> dict[str, Any]:
        names = set(self._sklearn_param_names())
        return {k: v for k, v in self.get_params(deep=False).items() if k in names}

    def _ckks_params(self) -> CKKSParams:
        return CKKSParams.from_any(self.ckks_params)

    # ------------------------------------------------------------------ training
    def fit(self, X, y, **fit_params):
        """Train the model in the clear, exactly as scikit-learn does; returns the estimator."""
        X = to_numpy_2d(X, **self._input_rules())
        self.sklearn_model_ = self.sklearn_model_class(**self.get_sklearn_params())
        self.sklearn_model_.fit(X, y, **fit_params)
        self._on_fitted(X)
        return self

    @classmethod
    def from_sklearn_model(cls, sklearn_model_, X=None, **ckks_kwargs):
        """Wrap an already-fitted scikit-learn model (optionally compiling it on ``X``)."""
        check_is_fitted(sklearn_model_)
        if not isinstance(sklearn_model_, cls.sklearn_model_class):
            raise TypeError(f"Expected a {cls.sklearn_model_class.__name__}, got {type(sklearn_model_).__name__}")
        params = {k: v for k, v in sklearn_model_.get_params(deep=False).items() if k in cls._sklearn_param_names()}
        model = cls(**params, **ckks_kwargs)
        model.sklearn_model_ = copy.deepcopy(sklearn_model_)
        model._on_fitted(None)
        if X is not None:
            model.compile(X)
        return model

    def _on_fitted(self, X):
        """Hook: reset compilation state after (re)fitting."""
        self.fhe_circuit_ = None
        self.__dict__.pop("program_", None)

    def __getstate__(self):
        """Pickling (joblib, pickle) keeps the compiled program but not the CKKS context and keys,
        which cannot be serialized; the context is rebuilt, with new keys, at the first encrypted run."""
        state = dict(super().__getstate__())
        if state.get("fhe_circuit_") is not None:
            state["fhe_circuit_"] = None
            state["program_"] = strip_caches(state["program_"])
        state.pop("last_run_", None)
        return state

    @available_if(_wrapped_has("partial_fit"))
    @_feature_names_hook("partial")
    def partial_fit(self, X, y=None, **fit_params):
        """Update the wrapped model in the clear; the model must be compiled again afterwards."""
        X = to_numpy_2d(X, **self._input_rules())
        if "sklearn_model_" not in self.__dict__:
            self.sklearn_model_ = self.sklearn_model_class(**self.get_sklearn_params())
        args = (X,) if y is None else (X, y)
        self.sklearn_model_.partial_fit(*args, **fit_params)
        self._on_fitted(X)
        return self

    @available_if(lambda est: _wrapped_has("fit_transform")(est) and hasattr(type(est), "transform"))
    @_feature_names_hook("fit")
    def fit_transform(self, X, y=None, **fit_params):
        """Fit in the clear, then ``transform`` X in the clear (compile first to use ``transform(X, fhe=...)``)."""
        return self.fit(X, y, **fit_params).transform(X)

    @available_if(lambda est: _wrapped_has("fit_predict")(est) and hasattr(type(est), "predict"))
    @_feature_names_hook("fit")
    def fit_predict(self, X, y=None, **fit_params):
        """Fit in the clear, then ``predict`` X in the clear."""
        return self.fit(X, y, **fit_params).predict(X)

    def __sklearn_tags__(self):
        """The tags of the wrapped scikit-learn model (estimator type, transformer, multi-output, ...),
        with ckksml's input rules: dense numeric arrays, NaN only where a client-side imputer handles it."""
        tags = super().__sklearn_tags__()
        try:
            wrapped = copy.deepcopy(get_tags(_wrapped_model(self)))
        except Exception:  # noqa: BLE001 - keep scikit-learn's defaults
            return tags
        wrapped.estimator_type = tags.estimator_type or wrapped.estimator_type
        wrapped.input_tags.sparse = False
        wrapped.input_tags.allow_nan = bool(getattr(self, "_allow_nan", False))
        wrapped.input_tags.categorical = False
        wrapped.input_tags.string = False
        return wrapped

    def _input_rules(self) -> dict[str, bool]:
        return {"allow_nan": bool(getattr(self, "_allow_nan", False)),
                "allow_1d": bool(getattr(self, "_allow_1d", False))}

    def __sklearn_is_fitted__(self) -> bool:
        """For scikit-learn's check_is_fitted (used by Pipeline and the meta-estimators)."""
        return "sklearn_model_" in self.__dict__

    def check_model_is_fitted(self):
        if "sklearn_model_" not in self.__dict__:
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet; call fit() or "
                                 "from_sklearn_model() first.")
        if _requires_fit(self.sklearn_model_):    # stateless estimators (e.g. SparseCoder) have nothing to fit
            check_is_fitted(self.sklearn_model_)

    # ------------------------------------------------------------------ compilation
    def _make_program(self, X_calib: np.ndarray):
        raise NotImplementedError

    def compile(self, X):
        """Prepare the fitted model for encrypted predictions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Representative data, usually the training data. It sets the range of each feature that
            encrypted predictions accept: later inputs outside it are clipped, with a warning.

        Returns
        -------
        self
            The estimator, as ``fit`` returns it, so calls can be chained:
            ``model.fit(X, y).compile(X).predict(X_new, fhe="execute")``. The compiled circuit, with the
            chosen CKKS parameters, is ``fhe_circuit_``; ``fhe_circuit_.describe()`` summarizes it.

        Notes
        -----
        The program is built with its polynomial approximations on the calibrated ranges, run once
        without data to measure its multiplicative depth and rotations, and given the smallest ring
        dimension that is secure for that depth. Keys are generated at the first ``fhe="execute"``
        call, or by ``keygen()``.
        """
        self.check_model_is_fitted()
        X = to_numpy_2d(X, **self._input_rules())
        if len(X) == 0:
            raise ValueError("compile(X) needs at least one sample to calibrate the input range; pass the "
                             "training data.")
        if len(X) < _FEW_CALIBRATION_SAMPLES:
            warnings.warn(f"compile(X) calibrates the input range on {len(X)} sample(s). Encrypted predictions clip "
                          "inputs to that range, so new data will often be clipped; pass the training data.",
                          UserWarning, stacklevel=2)
        t0 = time.perf_counter()
        program = self._make_program(X)
        self.fhe_circuit_ = self._compile_circuit(program)
        self.compile_time_ = time.perf_counter() - t0
        return self

    def _compile_circuit(self, program) -> CKKSCircuit | engine.EngineCircuit:
        """The circuit of the program on its CKKS library.

        ``CKKSParams(backend=...)`` or ``CKKSML_BACKEND`` names the library. Otherwise the installed libraries are
        tried in the order of ``PREFERENCE`` and the first one that can run the program is used: on a system with
        SEAL and Lattigo, a model deeper than SEAL allows runs on Lattigo, and an OpenFHE package that does not load
        on this system is passed over. When none can, the error gives the reason of each. With no library
        installed, the model is compiled for ``fhe="simulate"`` only, with a warning.
        """
        params = self._ckks_params()
        if params.backend is not None or os.environ.get("CKKSML_BACKEND"):
            return self._build_circuit(program, params)
        installed = set(available_backends())
        names = [name for name in PREFERENCE if name in installed]
        if not names:
            warnings.warn("No CKKS library is installed, so the model is compiled for fhe='simulate' only; "
                          "encrypted execution needs one (python -m ckksml shows what is installed, and "
                          "https://github.com/enkando/ckksml#platforms how to install one).",
                          UserWarning, stacklevel=3)
            return self._build_circuit(program, replace(params, backend=SIMULATION))
        errors: list[tuple[str, Exception]] = []
        for name in names:
            try:
                return self._build_circuit(program, replace(params, backend=name))
            except (ValueError, ImportError, OSError) as exc:   # too deep, a parameter it lacks, does not load
                errors.append((name, exc))
        if len(errors) == 1 or len({str(exc) for _, exc in errors}) == 1:
            raise errors[0][1]
        missing = [name for name in PREFERENCE if name not in installed]
        raise ValueError(
            "None of the installed CKKS libraries can run this model. "
            + " ".join(f"{name}: {exc}" + ("" if str(exc).endswith(".") else ".") for name, exc in errors)
            + (f" Not installed: {', '.join(missing)} (see https://github.com/enkando/ckksml#platforms)." if missing
               else "")) from errors[-1][1]

    def _build_circuit(self, program, params: CKKSParams | None = None) -> CKKSCircuit | engine.EngineCircuit:
        """Exact depth by dry run, crypto context, then the rotation keys the program needs."""
        params = params or self._ckks_params()
        library = get_library(params.backend)
        library.check_params(params)
        if library.name == engine.NAME and engine.runs(program, params):
            self.program_ = program
            return engine.EngineCircuit(program, params)
        table = library.depth_table(params)

        def tracker(slots):
            return DepthTracker(slots=slots, technique=params.scaling_technique, table=table, generic=table is None)

        probe = tracker(1 << 15)
        self._trace(program, probe)
        ctx = None
        if params.bootstrapping is not True:
            try:
                ctx = CKKSContext(params, probe.max_depth, max_abs_value=program.value_bound())
            except ValueError:
                if params.bootstrapping is False or params.multiparty or not library.supports_bootstrapping:
                    raise
        if ctx is None:                      # bootstrapping: asked for, or no ring holds the model
            layout = library.bootstrap_layout(params)
            budget = int(layout["depth"]) - 1
            probe = Refresher(tracker(layout["ring_dim"] // 2), budget, tracker(layout["ring_dim"] // 2))
            per_group = self._trace(program, probe, count="bootstrap")
            layout["bootstraps_per_group"] = max(per_group, default=0)
            # a bound per bootstrap, the k-th of every group: possible when every group bootstraps the same way
            k = layout["bootstraps_per_group"]
            if k and all(c == k for c in per_group):
                groups = np.reshape(probe.sites, (len(per_group), k))
                if np.all(np.isfinite(groups)):
                    layout["site_bounds"] = [float(b) for b in groups.max(axis=0)]
            ctx = CKKSContext(params, layout["depth"], max_abs_value=program.value_bound(), bootstrap=layout)
            final = Refresher(tracker(ctx.slots), budget, tracker(ctx.slots))
        else:
            final = tracker(ctx.slots)
        self._trace(program, final)
        if final.max_depth != probe.max_depth:
            raise RuntimeError("program depth depends on the slot count; this is a bug in the program")
        ctx.rotations = sorted(final.rotations | program.extra_rotations(ctx.slots))
        self.program_ = program
        return CKKSCircuit(ctx, program, final)

    def _trace(self, program, backend, count: str | None = None) -> list[int]:
        """Dry-run every layout the program can use (e.g. both packings for packing='auto'); with ``count``, the
        number of operations of that kind in each group of samples."""
        per_group = []
        box = getattr(program, "box", None)        # the inputs are clipped to the box before encryption
        bound = (float(max(np.abs(box.lo).max(), np.abs(box.hi).max())) if box is not None and len(box.lo)
                 else float("inf"))
        for n in program.trace_counts(backend.slots):
            layout = program.layout(backend.slots, n_samples=n)
            for g in range(layout.n_groups):
                before = backend.ops[count] if count else 0
                program.forward(backend, [Tracked(0, bound) for _ in range(layout.n_inputs(g))], layout, g)
                if count:
                    per_group.append(backend.ops[count] - before)
        return per_group

    def fhe_plan(self) -> FHEPlan:
        """What each CKKS backend would need to run this compiled model, without generating keys.

        For every installed backend the model is laid out as ``compile`` would do it there: the plan gives the
        multiplicative depth, the ring dimension, the slots (samples per ciphertext for most models), the rotation
        keys and the memory of the evaluation keys, or the reason the backend cannot run the model (SEAL, for
        example, has no ring large enough for deep models). It helps to choose ``CKKSParams(backend=...)``; it
        builds a context per backend, which takes a moment for large rings. The experimental ckksml-engine is
        listed only when the model was compiled for it.

        Returns
        -------
        FHEPlan
            Prints as a table; ``plan.rows`` holds the values and ``plan["lattigo"]`` one backend.
        """
        self._check_compiled()
        params, installed = self._ckks_params(), set(available_backends())
        used = self.fhe_circuit_.context.library.name
        rows = []
        for name in dict.fromkeys((*PREFERENCE, used)):
            row: dict[str, Any] = {"backend": name, "installed": name in installed, "used": name == used}
            if name not in installed:
                rows.append({**row, "fits": None})
                continue
            try:
                ctx = (self.fhe_circuit_ if name == used
                       else self._build_circuit(self.program_, replace(params, backend=name))).context
            except (ImportError, ValueError, RuntimeError, MemoryError) as exc:
                rows.append({**row, "fits": False, "reason": str(exc).split("; ")[0]})
                continue
            rows.append({**row, "fits": True, "depth": ctx.depth, "ring_dim": ctx.ring_dim, "slots": ctx.slots,
                         "scale_bits": ctx.scale_bits, "rotations": len(ctx.rotations),
                         "key_bytes": ctx.lib.estimate_key_bytes(len(ctx.rotations)),
                         **({"bootstraps": ctx.bootstrap["bootstraps_per_group"]} if ctx.bootstrap else {})})
        return FHEPlan(rows)

    def keygen(self, force: bool = False):
        """Generate the CKKS keys now instead of at the first ``fhe="execute"`` call.

        Key generation takes from a fraction of a second for linear models to tens of seconds for large
        trees; calling it ahead keeps that time out of the first prediction. ``force=True`` generates new
        keys even if they exist."""
        self._check_compiled()
        return self.fhe_circuit_.keygen(force=force)

    def _check_compiled(self):
        if getattr(self, "fhe_circuit_", None) is None:
            if "program_" not in self.__dict__:
                raise NotCompiledError(
                f"{type(self).__name__} is not compiled: call compile(X_train) before an encrypted prediction "
                f"(fhe='simulate' or 'execute'); fhe='disable' needs only fit.")
            self.fhe_circuit_ = self._compile_circuit(self.program_)   # after unpickling

    # ------------------------------------------------------------------ inference
    def _check_n_features(self, X):
        """scikit-learn's message when X does not have the number of features seen in fit."""
        expected = getattr(self.__dict__.get("sklearn_model_"), "n_features_in_", None)
        if isinstance(expected, (int, np.integer)) and X.shape[1] != expected:
            hint = (" A 1D array is read as a single feature: use X.reshape(1, -1) for a single sample."
                    if X.shape[1] == 1 else "")
            raise ValueError(f"X has {X.shape[1]} features, but {type(self).__name__} is expecting {expected} "
                             f"features as input.{hint}")

    def _fhe_run(self, X, fhe: FheMode) -> np.ndarray:
        """Run the program on X (simulate or execute). Returns the unpacked FHE outputs."""
        self._check_compiled()
        program, ctx = self.program_, self.fhe_circuit_.context
        ctx.activate()
        X = to_numpy_2d(X, **self._input_rules())
        self._check_n_features(X)
        X = program.preprocess(X)          # client: the clear steps and the clipping
        if fhe == FheMode.EXECUTE and isinstance(self.fhe_circuit_, engine.EngineCircuit):
            scores, timings = self.fhe_circuit_.run(X)
            self.last_run_ = {"mode": fhe.value, **timings, "n_groups": 1, "n_samples": len(X), "op_counts": {}}
            return scores
        layout = program.layout(ctx.slots, n_samples=len(X))
        timings = {"encrypt": 0.0, "server": 0.0, "decrypt": 0.0}
        outs_per_group = []
        backend = NumpyBackend(ctx.slots) if fhe == FheMode.SIMULATE else ctx.evaluator()
        for g, vectors in enumerate(layout.pack(X)):
            if fhe == FheMode.SIMULATE:
                outs_per_group.append(program.forward(backend, vectors, layout, g))
                continue
            t0 = time.perf_counter()
            cts = [ctx.encrypt(v) for v in vectors]
            t1 = time.perf_counter()
            out_cts = backend.ready(program.forward(backend, cts, layout, g))
            t2 = time.perf_counter()
            outs_per_group.append([ctx.decrypt(c) for c in out_cts])
            t3 = time.perf_counter()
            timings["encrypt"] += t1 - t0
            timings["server"] += t2 - t1
            timings["decrypt"] += t3 - t2
            if g == 0:
                timings["input_ciphertexts_per_group"] = len(cts)
                timings["output_ciphertexts_per_group"] = len(out_cts)
        timings["n_groups"] = layout.n_groups
        timings["n_samples"] = len(X)
        timings["op_counts"] = dict(backend.ops)
        self.last_run_ = {"mode": fhe.value, **timings}
        return layout.unpack(outs_per_group, len(X))

    def _raw_predict(self, X, fhe) -> np.ndarray:
        """FHE (or clear) output of the program, before clear post-processing."""
        fhe = FheMode.validate(fhe)
        return self._fhe_run(X, fhe)


for _name in _CLEAR_METHODS:
    setattr(BaseCKKSEstimator, _name, _clear_method(_name))


@available_if(_wrapped_has("score"))
@_feature_names_hook("check")
def _clear_score(self, X, y=None, **kwargs):
    """``score`` of the wrapped scikit-learn model, computed in the clear."""
    self.check_model_is_fitted()
    return self.sklearn_model_.score(to_numpy_2d(X, **self._input_rules()), y, **kwargs)


BaseCKKSEstimator.score = _clear_score   # classifiers and regressors use their mixin's score instead


class CKKSRegressorMixin(RegressorMixin):
    def predict(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return self.sklearn_model_.predict(to_numpy_2d(X, **self._input_rules()))
        y = np.asarray(self.program_.postprocess_predict(self._raw_predict(X, fhe)))
        try:                 # (n,) or (n, 1), as scikit-learn returns for this model
            ndim = np.ndim(self.sklearn_model_.predict(to_numpy_2d(X, **self._input_rules())[:1]))
        except Exception:  # pragma: no cover
            ndim = y.ndim
        if ndim == 2 and y.ndim == 1:
            y = y.reshape(-1, 1)
        elif ndim == 1 and y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        return y


class CKKSClassifierMixin(ClassifierMixin):
    def predict(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return self.sklearn_model_.predict(to_numpy_2d(X, **self._input_rules()))
        idx = self.program_.postprocess_predict(self._raw_predict(X, fhe))
        return self.classes_[idx]

    @available_if(_wrapped_has("predict_proba"))
    @_feature_names_hook("check")
    def predict_proba(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return self.sklearn_model_.predict_proba(to_numpy_2d(X, **self._input_rules()))
        return self.program_.postprocess_proba(self._raw_predict(X, fhe))

    @available_if(_wrapped_has("predict_log_proba"))
    @_feature_names_hook("check")
    def predict_log_proba(self, X, fhe="disable"):
        """Logarithm of ``predict_proba``; under encryption, of the decrypted probabilities (clipped to be
        positive, since the approximation can return values slightly below zero)."""
        if FheMode.validate(fhe) == FheMode.DISABLE:
            self.check_model_is_fitted()
            return self.sklearn_model_.predict_log_proba(to_numpy_2d(X, **self._input_rules()))
        return np.log(np.clip(self.predict_proba(X, fhe=fhe), np.finfo(np.float64).tiny, None))

    @available_if(_wrapped_has("decision_function"))
    @_feature_names_hook("check")
    def decision_function(self, X, fhe="disable"):
        fhe = FheMode.validate(fhe)
        self.check_model_is_fitted()
        if fhe == FheMode.DISABLE:
            return self.sklearn_model_.decision_function(to_numpy_2d(X, **self._input_rules()))
        return self.program_.postprocess_decision(self._raw_predict(X, fhe))


def all_models():
    """All public estimator classes of ckksml: scikit-learn, and XGBoost / PyTorch when installed."""
    import contextlib
    import importlib

    for module in ("ckksml.xgboost", "ckksml.torch"):
        with contextlib.suppress(ImportError):      # optional dependency not installed
            importlib.import_module(module)
    return list(_ALL_MODELS)


def model_classes_for(sk_cls) -> list:
    """The ckksml classes that wrap the class ``sk_cls``. The classes already imported are searched first;
    ckksml.xgboost and ckksml.torch (and with them XGBoost and PyTorch) are imported only when none matches."""
    found = [cls for cls in _ALL_MODELS if cls.sklearn_model_class is sk_cls]
    return found or [cls for cls in all_models() if cls.sklearn_model_class is sk_cls]


for _cls in (BaseCKKSEstimator, CKKSRegressorMixin, CKKSClassifierMixin):
    for _name in _FIT_METHODS + _CHECKED_METHODS:
        _attr = _cls.__dict__.get(_name)
        if inspect.isfunction(_attr):   # the methods behind available_if are hooked where they are defined
            _hook_names(_cls, _name)
