"""Fully-connected neural networks (multilayer perceptrons) trained with PyTorch.

The MLP is trained in float32 (parameters use skorch-style names: ``module__*``, ``lr``,
``max_epochs``...) and the whole network runs on encrypted data with the program of
``ckksml.programs.mlp`` (shared with scikit-learn's MLP).
"""

import time
from typing import Any

import numpy as np
import torch
from torch import nn

from ..base import _ALL_MODELS, BaseCKKSEstimator, CKKSClassifierMixin, CKKSRegressorMixin
from ..common.utils import ClearModelTags, to_numpy_2d
from ..nn import describe_activation
from ..programs.mlp import NN_CKKS_PARAMS, build_nn_program


# ==============================================================================================
# Torch model + clear predictor (plays the role of the "sklearn_model_")
# ==============================================================================================
class MLP(nn.Module):
    """n_layers linear layers; hidden width = int(input_dim * n_hidden_neurons_multiplier)."""

    def __init__(self, input_dim: int, n_outputs: int, n_layers: int, n_hidden_neurons_multiplier: float,
                 activation_function):
        super().__init__()
        if n_layers < 1:
            raise ValueError("module__n_layers must be >= 1")
        hidden = max(1, int(input_dim * n_hidden_neurons_multiplier))
        dims = [input_dim] + [hidden] * (n_layers - 1) + [n_outputs]
        layers: list[nn.Module] = []
        for i in range(n_layers):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < n_layers - 1:
                layers.append(activation_function() if isinstance(activation_function, type) else activation_function)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TorchMLPModel(ClearModelTags):
    """Fitted clear model; exposes predict / predict_proba / decision_function like scikit-learn."""

    def __init__(self, module: MLP, classes: np.ndarray | None, n_features: int):
        self.module_ = module.eval()
        self.classes_ = classes
        self.n_features_in_ = n_features

    def fit(self, *_a, **_k):  # already fitted; present so scikit-learn validation accepts it
        return self

    def _logits(self, X):
        with torch.no_grad():
            return self.module_(torch.as_tensor(np.asarray(X, dtype=np.float32))).double().numpy()

    def decision_function(self, X):
        return self._logits(X)

    def predict_proba(self, X):
        z = self._logits(X)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        z = self._logits(X)
        if self.classes_ is None:
            return z.ravel() if z.shape[1] == 1 else z
        return self.classes_[np.argmax(z, axis=1)]

    def layers(self):
        """[(W, b, activation_descriptor or None)] in float64."""
        mods = list(self.module_.net)
        out = []
        for i, m in enumerate(mods):
            if isinstance(m, nn.Linear):
                act = describe_activation(mods[i + 1]) if i + 1 < len(mods) else None
                out.append((m.weight.detach().double().numpy(), m.bias.detach().double().numpy(), act))
        return out



# ==============================================================================================
# Estimators
# ==============================================================================================
NN_PARAMS: dict[str, Any] = {
    # architecture
    "module__n_layers": 3,
    "module__n_hidden_neurons_multiplier": 4,
    "module__activation_function": nn.ReLU,
    # quantization bit widths: accepted and ignored (CKKS works on floats); they let code written for
    # quantized MLP estimators run unchanged
    "module__n_w_bits": None,
    "module__n_a_bits": None,
    "module__n_accum_bits": None,
    # training (skorch-style names)
    "criterion": None,
    "optimizer": torch.optim.Adam,
    "lr": 0.01,
    "max_epochs": 10,
    "batch_size": 128,
    "optimizer_kwargs": None,
    "verbose": 0,
    "device": "cpu",
    "random_state": None,
    # CKKS
    **NN_CKKS_PARAMS,
}


class _NeuralNetBase(BaseCKKSEstimator):
    _task = "classification"

    def __init__(self, **kwargs):
        unknown = set(kwargs) - set(NN_PARAMS)
        if unknown:
            raise TypeError(f"Unknown parameters {sorted(unknown)}")
        for k, v in NN_PARAMS.items():
            setattr(self, k, kwargs.get(k, v))

    @classmethod
    def _get_param_names(cls):
        return sorted(NN_PARAMS)

    def set_params(self, **params):
        for k, v in params.items():
            if k not in NN_PARAMS:
                raise ValueError(f"Invalid parameter {k!r} for {type(self).__name__}")
            setattr(self, k, v)
        return self

    def fit(self, X, y, **fit_params):
        X = to_numpy_2d(X)
        y = np.asarray(y)
        # the seed applies to this training only: the global PyTorch generator is restored afterwards
        seeded = self.random_state is not None
        with torch.random.fork_rng(devices=[], enabled=seeded):
            if seeded:
                torch.manual_seed(int(self.random_state))
            if self._task == "classification":
                classes, y_idx = np.unique(y, return_inverse=True)
                n_out, target = len(classes), torch.as_tensor(y_idx, dtype=torch.long)
                criterion = (self.criterion or nn.CrossEntropyLoss)()
            else:
                classes = None
                y2 = y.reshape(len(y), -1).astype(np.float32)
                n_out, target = y2.shape[1], torch.as_tensor(y2)
                criterion = (self.criterion or nn.MSELoss)()
            module = MLP(X.shape[1], n_out, self.module__n_layers, self.module__n_hidden_neurons_multiplier,
                         self.module__activation_function).to(self.device)
            opt = self.optimizer(module.parameters(), lr=self.lr, **(self.optimizer_kwargs or {}))
            xt = torch.as_tensor(X, dtype=torch.float32)
            n = len(xt)
            t0 = time.perf_counter()
            for epoch in range(self.max_epochs):
                perm = torch.randperm(n)
                total = 0.0
                for s in range(0, n, self.batch_size):
                    idx = perm[s:s + self.batch_size]
                    opt.zero_grad()
                    loss = criterion(module(xt[idx]), target[idx])
                    loss.backward()
                    opt.step()
                    total += float(loss.detach()) * len(idx)
                if self.verbose:
                    print(f"epoch {epoch + 1}/{self.max_epochs} loss={total / n:.4f}")
            self.train_time_ = time.perf_counter() - t0
        self.sklearn_model_ = TorchMLPModel(module.cpu(), classes, X.shape[1])
        self._on_fitted(X)
        return self

    @classmethod
    def from_sklearn_model(cls, model, X=None, classes=None, **ckks_kwargs):
        """Wrap a network fitted with skorch (``skorch.NeuralNetClassifier`` / ``NeuralNetRegressor``).

        The module of the net (``model.module_``) must be one of the graphs listed in
        ``ckksml/torch/_skorch.py``. ``classes``: labels of the outputs (classifiers; default: the net's
        ``classes_``, else 0..n-1). ``ckks_kwargs``: the CKKS parameters of this class. Compiles on ``X``
        if given."""
        from ._skorch import TorchModuleView

        module = getattr(model, "module_", None)
        if not isinstance(module, nn.Module):
            raise TypeError("Expected a fitted skorch NeuralNetClassifier or NeuralNetRegressor, got "
                            f"{type(model).__name__}")
        unknown = set(ckks_kwargs) - set(NN_CKKS_PARAMS)
        if unknown:
            raise TypeError(f"Unknown CKKS parameters {sorted(unknown)}")
        if classes is None and cls._task == "classification":
            classes = getattr(model, "classes_", None)
        est = cls(**ckks_kwargs)
        est.sklearn_model_ = TorchModuleView(module, task=cls._task, classes=classes)
        est._on_fitted(None)
        if X is not None:
            est.compile(X)
        return est

    def _make_program(self, X):
        model = self.sklearn_model_
        if X.shape[1] != model.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, the model expects {model.n_features_in_}")
        if self.packing == "neuron":  # opt-in: neuron-packed program (logits only)
            from ..programs.mlp_packed import build_packed_mlp_program

            if self.fhe_output != "score" or len(model.layers()) < 2:
                raise ValueError("packing='neuron' needs fhe_output='score' and at least one hidden layer")
            return build_packed_mlp_program(self, X, model, self._task)
        if self.packing != "feature":
            raise ValueError(f"packing must be 'feature' or 'neuron', got {self.packing!r}")
        return build_nn_program(self, X, model, self._task)


class NeuralNetClassifier(CKKSClassifierMixin, _NeuralNetBase):
    """Multilayer perceptron classifier, trained with PyTorch, whose inference can run on encrypted data.

    The interface is skorch's: ``module__n_layers``, ``module__n_hidden_neurons_multiplier`` and
    ``module__activation_function`` set the network; ``max_epochs``, ``lr``, ``batch_size`` and
    ``optimizer`` set the training. ``from_sklearn_model`` wraps a skorch network that is already trained.
    Under encryption the network runs whole (the logits, with the softmax or the argmax depending on
    ``fhe_output``); activations other than polynomials are approximated on the ranges that ``compile``
    measures.

    Usage::

        model = NeuralNetClassifier(max_epochs=50)
        model.fit(X_train, y_train)          # PyTorch training, in the clear
        model.compile(X_train)               # input range and CKKS parameters
        model.predict(X_new, fhe="execute")  # encrypt, compute on ciphertexts, decrypt

    ``fhe="simulate"`` runs the same computation without encryption, to check it quickly.

    Documentation: https://ckksml.org/models/NeuralNetClassifier.html
    """


class NeuralNetRegressor(CKKSRegressorMixin, _NeuralNetBase):
    """Multilayer perceptron regressor, trained with PyTorch, whose inference can run on encrypted data.

    The interface is skorch's: ``module__n_layers``, ``module__n_hidden_neurons_multiplier`` and
    ``module__activation_function`` set the network; ``max_epochs``, ``lr``, ``batch_size`` and
    ``optimizer`` set the training. ``from_sklearn_model`` wraps a skorch network that is already trained.
    Under encryption the network runs whole; activations other than polynomials are approximated
    on the ranges that ``compile`` measures.

    Usage::

        model = NeuralNetRegressor(max_epochs=50)
        model.fit(X_train, y_train)          # PyTorch training, in the clear
        model.compile(X_train)               # input range and CKKS parameters
        model.predict(X_new, fhe="execute")  # encrypt, compute on ciphertexts, decrypt

    ``fhe="simulate"`` runs the same computation without encryption, to check it quickly.

    Documentation: https://ckksml.org/models/NeuralNetRegressor.html
    """

    _task = "regression"


_ALL_MODELS.extend([NeuralNetClassifier, NeuralNetRegressor])
