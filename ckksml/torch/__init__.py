"""Encrypted inference for PyTorch networks behind a scikit-learn interface.

``NeuralNetClassifier`` and ``NeuralNetRegressor`` are scikit-learn estimators, like skorch's: ``fit``
trains a multilayer perceptron with PyTorch (skorch parameter names: ``module__n_layers``, ``max_epochs``,
``lr``...), ``compile`` prepares the encrypted program, and ``predict(X, fhe=...)`` evaluates the whole
network on encrypted data. ``from_sklearn_model`` wraps a network already fitted with skorch.

``Square`` and ``Poly2`` are polynomial activations that CKKS computes exactly; any other torch activation
is replaced by a Chebyshev interpolant fitted per neuron.

Requires ``torch``; ``from_sklearn_model`` also uses ``skorch`` (``pip install ckksml[torch]`` installs both).
"""

from ..nn import Poly2, Square
from ._neural_net import NeuralNetClassifier, NeuralNetRegressor

__all__ = ["NeuralNetClassifier", "NeuralNetRegressor", "Poly2", "Square"]
