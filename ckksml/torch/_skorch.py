"""The torch module of a fitted skorch net as a clear model, for ``from_sklearn_model``.

skorch's ``NeuralNetClassifier`` and ``NeuralNetRegressor`` are scikit-learn estimators around a torch
module. ``NeuralNetClassifier.from_sklearn_model(net)`` traces the fitted ``net.module_`` with ``torch.fx``
and reduces it to the layer list of ``ckksml.programs.mlp`` (``[(W, b, activation)]``), the input of the
encrypted program of ``NeuralNetClassifier``.

Supported modules: a single 2-D input ``(n_samples, n_features)`` flowing through a chain of

* ``nn.Linear`` / ``F.linear``;
* ``nn.BatchNorm1d`` in eval mode (running statistics): an affine map, folded exactly into the adjacent
  Linear in float64;
* elementwise activations accepted by ``ckksml.nn.describe_activation`` (modules, ``F.relu``,
  ``torch.relu``, ``torch.sigmoid``, ``torch.tanh``, ``F.gelu``, ``F.silu``, ``F.leaky_relu``... and the
  methods ``x.relu()``, ``x.sigmoid()``, ``x.tanh()``), ``ckksml.nn.Square`` / ``Poly2``;
* no-ops in eval mode: ``nn.Dropout`` (and ``F.dropout(..., training=False)``), ``nn.Identity``,
  ``nn.Flatten`` / ``torch.flatten(x, 1)`` on 2-D input;
* a final ``Softmax`` / ``LogSoftmax`` (dim 1) or, with one output, a final ``Sigmoid``: the
  normalization of a classifier, applied by the client after decryption (``fhe_output="proba"``
  computes the probabilities on ciphertexts instead).

Consecutive affine maps (Linear, BatchNorm) are multiplied into one layer; an activation without a
Linear before or after it gets an identity layer. Anything else (skip connections, convolutions,
attention, reshapes, normalizations with batch statistics) raises ``NotImplementedError`` naming the node.
"""

import copy
import functools
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import fx, nn
from torch.nn.modules.dropout import _DropoutNd

from ..ckks.approx import get_function
from ..common.utils import ClearModelTags, to_numpy_2d
from ..nn import Poly2, Square, describe_activation
from ..programs.linear import _sigmoid, _softmax


# ==============================================================================================
# Graph -> layer list
# ==============================================================================================
class _Tracer(fx.Tracer):
    """Keeps ckksml's polynomial activations as single nodes (fx would trace through them)."""

    def is_leaf_module(self, m: nn.Module, qualname: str) -> bool:
        return isinstance(m, (Square, Poly2)) or super().is_leaf_module(m, qualname)


def _arg(node: fx.Node, i: int, name: str, default=None):
    return node.args[i] if len(node.args) > i else node.kwargs.get(name, default)


# functional activations -> equivalent module (described by ckksml.nn.describe_activation)
_FUNCTION_ACTIVATIONS = {
    F.relu: lambda n: nn.ReLU(), torch.relu: lambda n: nn.ReLU(), torch.relu_: lambda n: nn.ReLU(),
    torch.sigmoid: lambda n: nn.Sigmoid(), torch.tanh: lambda n: nn.Tanh(),
    F.gelu: lambda n: nn.GELU(approximate=_arg(n, 1, "approximate", "none")),
    F.silu: lambda n: nn.SiLU(),
    F.softplus: lambda n: nn.Softplus(beta=_arg(n, 1, "beta", 1.0), threshold=_arg(n, 2, "threshold", 20.0)),
    F.elu: lambda n: nn.ELU(alpha=_arg(n, 1, "alpha", 1.0)),
    F.celu: lambda n: nn.CELU(alpha=_arg(n, 1, "alpha", 1.0)),
    F.leaky_relu: lambda n: nn.LeakyReLU(negative_slope=_arg(n, 1, "negative_slope", 0.01)),
}
_METHOD_ACTIVATIONS = {"relu": nn.ReLU, "relu_": nn.ReLU, "sigmoid": nn.Sigmoid, "sigmoid_": nn.Sigmoid,
                       "tanh": nn.Tanh, "tanh_": nn.Tanh}
_FUNCTION_NORMS = {F.softmax: "softmax", torch.softmax: "softmax", F.log_softmax: "log_softmax",
                   torch.log_softmax: "log_softmax"}
_DROPOUT_FUNCTIONS = {F.dropout: "training", F.alpha_dropout: "training", F.feature_alpha_dropout: "training",
                      torch.dropout: "train"}


def _describe_node(node: fx.Node, root: nn.Module) -> str:
    if node.op == "call_module":
        return f"{node.target!r} ({type(root.get_submodule(node.target)).__name__})"
    if node.op == "call_function":
        return f"{node.name!r} (function {getattr(node.target, '__name__', node.target)})"
    if node.op == "call_method":
        return f"{node.name!r} (method .{node.target}())"
    return f"{node.name!r} ({node.op})"


def _unsupported(node: fx.Node, root: nn.Module, why: str = "") -> NotImplementedError:
    return NotImplementedError(
        f"Unsupported node {_describe_node(node, root)}{': ' + why if why else ''}. Supported: a chain of "
        "Linear, BatchNorm1d, elementwise activations, Dropout/Identity/Flatten (2-D input) and a final "
        "Softmax/LogSoftmax/Sigmoid")


def _to_np(t) -> np.ndarray:
    return t.detach().cpu().double().numpy()


def _constant(node: fx.Node, value, root: nn.Module):
    """Tensor argument of a node (a parameter / buffer of the module, or a constant)."""
    if isinstance(value, fx.Node):
        if value.op != "get_attr":
            raise _unsupported(node, root, "weights must be module parameters")
        value = functools.reduce(getattr, value.target.split("."), root)
    return value


def _linear(weight, bias) -> tuple:
    W = _to_np(weight)
    if W.ndim != 2:
        raise ValueError(f"linear weight must be 2-D, got shape {tuple(W.shape)}")
    return ("affine", W, np.zeros(W.shape[0]) if bias is None else _to_np(bias).reshape(-1))


def _batchnorm(m: nn.BatchNorm1d, node: fx.Node, root: nn.Module) -> tuple:
    """Eval-mode BatchNorm1d as an affine map: y = (x - mean) / sqrt(var + eps) * gamma + beta."""
    if m.running_mean is None or m.running_var is None:
        raise _unsupported(node, root, "BatchNorm1d without running statistics (track_running_stats=False) "
                                       "normalizes with batch statistics and cannot be folded")
    scale = 1.0 / np.sqrt(_to_np(m.running_var) + float(m.eps))
    shift = -_to_np(m.running_mean) * scale
    if m.affine:
        gamma, beta = _to_np(m.weight), _to_np(m.bias)
        scale, shift = scale * gamma, shift * gamma + beta
    return ("affine", np.diag(scale), shift)


def _norm_dim_ok(dim) -> bool:
    return dim in (None, 1, -1)


def _convert(node: fx.Node, root: nn.Module) -> tuple | None:
    """One graph node -> ("affine", W, b) | ("act", descriptor) | ("norm", name) | None (no-op)."""
    if node.op == "call_module":
        m = root.get_submodule(node.target)
        if isinstance(m, nn.Linear):
            return _linear(m.weight, m.bias)
        if isinstance(m, nn.BatchNorm1d):
            return _batchnorm(m, node, root)
        if isinstance(m, (_DropoutNd, nn.Identity)):
            return None
        if isinstance(m, nn.Flatten):
            if m.start_dim == 1 and m.end_dim in (1, -1):
                return None
            raise _unsupported(node, root, "only Flatten(start_dim=1) on 2-D input")
        if isinstance(m, (nn.Softmax, nn.LogSoftmax)):
            if not _norm_dim_ok(m.dim):
                raise _unsupported(node, root, f"softmax over dim {m.dim}")
            return ("norm", "softmax" if isinstance(m, nn.Softmax) else "log_softmax")
        try:
            return ("act", describe_activation(m))
        except ValueError:
            raise _unsupported(node, root) from None
    if node.op == "call_function":
        t = node.target
        if t is F.linear:
            return _linear(_constant(node, _arg(node, 1, "weight"), root), _constant(node, _arg(node, 2, "bias"), root))
        if t in _FUNCTION_ACTIVATIONS:
            return ("act", describe_activation(_FUNCTION_ACTIVATIONS[t](node)))
        if t in _FUNCTION_NORMS:
            if not _norm_dim_ok(_arg(node, 1, "dim")):
                raise _unsupported(node, root, "softmax over dim != 1")
            return ("norm", _FUNCTION_NORMS[t])
        if t in _DROPOUT_FUNCTIONS:
            if _arg(node, 2, _DROPOUT_FUNCTIONS[t], True):
                raise _unsupported(node, root, "dropout in training mode (pass training=self.training)")
            return None
        if t is torch.flatten:
            if _arg(node, 1, "start_dim", 0) == 1 and _arg(node, 2, "end_dim", -1) in (1, -1):
                return None
            raise _unsupported(node, root, "only flatten(x, 1) on 2-D input")
        raise _unsupported(node, root)
    if node.op == "call_method":
        t = node.target
        if t in _METHOD_ACTIVATIONS:
            return ("act", describe_activation(_METHOD_ACTIVATIONS[t]()))
        if t in ("softmax", "log_softmax"):
            if not _norm_dim_ok(_arg(node, 1, "dim")):
                raise _unsupported(node, root, "softmax over dim != 1")
            return ("norm", t)
        if t == "flatten" and _arg(node, 1, "start_dim", 0) == 1 and _arg(node, 2, "end_dim", -1) in (1, -1):
            return None
        raise _unsupported(node, root)
    raise _unsupported(node, root)


def trace_chain(module: nn.Module) -> tuple[list[tuple], str | None]:
    """Trace ``module`` (in eval mode) and return its operations ``[("affine", W, b) | ("act", descriptor)]``
    and the final normalization ("softmax", "log_softmax" or None)."""
    try:
        graph = _Tracer().trace(module)
    except Exception as e:  # data-dependent control flow, unsupported Python constructs...
        raise NotImplementedError(f"torch.fx cannot trace {type(module).__name__}: {e}") from e
    ops: list[tuple] = []
    norm, cur = None, None
    for node in graph.nodes:
        if node.op == "get_attr":
            continue
        if node.op == "placeholder":
            if cur is not None:
                raise NotImplementedError(f"Only models with one input tensor are supported (extra {node.name!r})")
            cur = node
            continue
        if node.op == "output":
            out = node.args[0]
            if isinstance(out, (tuple, list)) and len(out) == 1:
                out = out[0]
            if out is not cur:
                raise NotImplementedError("Only models returning a single tensor computed by a chain of layers "
                                          "are supported")
            break
        inputs = [a for a in node.all_input_nodes if a.op != "get_attr"]
        if inputs != [cur]:
            raise _unsupported(node, module, "it combines several tensors (skip connection or multi-input operation)")
        if len(cur.users) != 1:
            others = sorted(u.name for u in cur.users if u is not node)
            raise _unsupported(node, module, f"its input {cur.name!r} also feeds {others} (skip connection or branch)")
        if norm is not None:
            raise _unsupported(node, module, f"{norm} must be the last operation")
        op = _convert(node, module)
        if op is not None and op[0] == "norm":
            norm = op[1]
        elif op is not None:
            ops.append(op)
        cur = node
    return ops, norm


def assemble_layers(ops: list[tuple]) -> list[tuple]:
    """Operations -> ``[(W, b, activation descriptor or None)]`` (the format of ``build_nn_program``):
    consecutive affine maps are multiplied (exact in float64) and an activation with no affine map
    before it gets an identity layer; the last layer is affine (identity after a final activation)."""
    width = next((op[1].shape[1] for op in ops if op[0] == "affine"), None)
    if width is None:
        raise NotImplementedError("The model has no Linear layer")
    layers: list[tuple] = []
    W = b = None
    for op in ops:
        if op[0] == "affine":
            W2, b2 = op[1], op[2]
            if W2.shape[1] != width:
                raise ValueError(f"Shape mismatch: a layer expects {W2.shape[1]} inputs, the previous gives {width}")
            W, b = (W2, b2) if W is None else (W2 @ W, W2 @ b + b2)
            width = W2.shape[0]
        else:
            if W is None:
                W, b = np.eye(width), np.zeros(width)
            layers.append((W, b, op[1]))
            W = b = None
    if W is None:
        W, b = np.eye(width), np.zeros(width)
    layers.append((W, b, None))
    return layers


def _activation(desc) -> Any:
    kind, name, coeffs = desc
    if kind == "exact":
        c0, c1, c2 = coeffs
        return lambda z: c0 + c1 * z + c2 * z * z
    return get_function(name)


def _normalize(norm: str | None, z: np.ndarray) -> np.ndarray:
    if norm == "softmax":
        return _softmax(z)
    if norm == "log_softmax":
        s = z - z.max(axis=1, keepdims=True)
        return s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    if norm == "sigmoid":
        return _sigmoid(z)
    return z


def _eval_copy(module: nn.Module) -> nn.Module:
    if not isinstance(module, nn.Module):
        raise TypeError(f"Expected a torch.nn.Module, got {type(module).__name__}")
    return copy.deepcopy(module).cpu().eval()


# ==============================================================================================
# Clear model (plays the role of the "sklearn_model_")
# ==============================================================================================
class TorchModuleView(ClearModelTags):
    """A trained ``nn.Module`` as a clear model: ``layers()`` for ``build_nn_program`` and
    predict / predict_proba / decision_function like scikit-learn, computed in float64 on the folded
    layers (the function the module computes in eval mode).

    ``task``: "classification" (a final Softmax / LogSoftmax, or Sigmoid with one output, is the output
    normalization and is applied after the logits), "regression" (no normalization; every activation
    is part of the encrypted program) or "auto" (classification if the module ends with such a
    normalization). ``classes``: labels of the outputs (default 0..n-1; two classes for one output).
    """

    def __init__(self, module: nn.Module, task: str = "auto", classes=None, _traced=None):
        self.module_ = _eval_copy(module) if _traced is None else module
        ops, norm = _traced if _traced is not None else trace_chain(self.module_)
        ops = list(ops)
        if (norm is None and task in ("auto", "classification") and ops[-1:] == [("act", ("cheb", "sigmoid", None))]
                and assemble_layers(ops[:-1])[-1][0].shape[0] == 1):     # binary classifier: sigmoid of one logit
            ops, norm = ops[:-1], "sigmoid"
        if task == "auto":
            task = "classification" if norm is not None else "regression"
        if task not in ("classification", "regression"):
            raise ValueError(f"task must be 'classification', 'regression' or 'auto', got {task!r}")
        if task == "regression" and norm is not None:
            raise NotImplementedError(f"A final {norm} is only supported for classifiers")
        self.task, self.norm_ = task, norm
        self.layers_ = assemble_layers(ops)
        self.n_features_in_ = self.layers_[0][0].shape[1]
        self.n_outputs_ = self.layers_[-1][0].shape[0]
        self.classes_ = None
        if task == "classification":
            n_classes = 2 if self.n_outputs_ == 1 else self.n_outputs_
            self.classes_ = np.arange(n_classes) if classes is None else np.asarray(classes)
            if len(self.classes_) != n_classes:
                raise ValueError(f"{len(self.classes_)} classes for a model with {self.n_outputs_} output(s)")

    def fit(self, *_a, **_k):  # already fitted
        return self

    def layers(self) -> list[tuple]:
        """[(W, b, activation descriptor or None)] in float64."""
        return list(self.layers_)

    def logits(self, X) -> np.ndarray:
        """Output before the final normalization, (n, n_outputs)."""
        H = to_numpy_2d(X)
        if H.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {H.shape[1]} features, the model expects {self.n_features_in_}")
        for W, b, act in self.layers_:
            H = H @ W.T + b
            if act is not None:
                H = _activation(act)(H)
        return H

    def normalize(self, z: np.ndarray) -> np.ndarray:
        """The module's final normalization (softmax, log-softmax or sigmoid) applied to logits."""
        return _normalize(self.norm_, z)

    def forward(self, X) -> np.ndarray:
        """What the module returns, (n, n_outputs)."""
        return self.normalize(self.logits(X))

    def decision_function(self, X):
        z = self.logits(X)
        return z.ravel() if z.shape[1] == 1 else z

    def predict_proba(self, X):
        z = self.logits(X)
        if z.shape[1] == 1:
            p = _sigmoid(z[:, 0])
            return np.stack([1 - p, p], axis=1)
        return _softmax(z)

    def predict_index(self, X) -> np.ndarray:
        z = self.logits(X)
        return (z[:, 0] > 0).astype(int) if z.shape[1] == 1 else np.argmax(z, axis=1)

    def predict(self, X):
        if self.task == "classification":
            return self.classes_[self.predict_index(X)]
        z = self.logits(X)
        return z.ravel() if z.shape[1] == 1 else z
