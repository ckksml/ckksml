"""CKKS-friendly activation functions for ``NeuralNetClassifier`` / ``NeuralNetRegressor``.

Any torch activation (ReLU, Sigmoid, Tanh, GELU, SiLU, Softplus, ELU, CELU, LeakyReLU...) is
supported: in FHE it is replaced by a Chebyshev interpolant fitted per neuron on the calibrated
pre-activation range (depth 7-9 per layer, small approximation error).

Polynomial activations are evaluated exactly by CKKS and cost one level:

* ``Square``  - a(x) = x^2 (CryptoNets, Gilad-Bachrach et al., ICML 2016).
* ``Poly2``   - a(x) = c0 + c1 x + c2 x^2 with trainable coefficients (one triple per layer).
                In FHE, x and x^2 both feed the next layer's weighted sum, so c0, c1, c2 are folded
                into the next layer's weights: the activation costs exactly one multiplication level.

Trade-off (measured in the benchmark): ReLU nets need ~8 levels per hidden layer -> ring 2^16;
Poly2 nets need 2 levels per layer -> ring 2^14/2^15, i.e. several times faster, with no
approximation error between the clear and the encrypted model.
"""

import torch
from torch import nn


class Square(nn.Module):
    def forward(self, x):
        return x * x


class Poly2(nn.Module):
    """Trainable quadratic activation c0 + c1*x + c2*x^2 (initialized close to a smooth ReLU)."""

    def __init__(self, c0: float = 0.0, c1: float = 0.5, c2: float = 0.1):
        super().__init__()
        self.coeffs = nn.Parameter(torch.tensor([c0, c1, c2], dtype=torch.float32))

    def forward(self, x):
        c = self.coeffs
        return c[0] + c[1] * x + c[2] * x * x


# torch activation class name -> name in ckksml.ckks.approx.FUNCTIONS
TORCH_TO_FUNCTION = {
    "ReLU": "relu", "Sigmoid": "sigmoid", "Tanh": "tanh", "GELU": "gelu", "SiLU": "silu",
    "Softplus": "softplus", "ELU": "elu", "CELU": "celu", "Identity": "identity",
}


def describe_activation(module: nn.Module):
    """('exact', kind, coeffs) for polynomial activations, ('cheb', function_name, None) otherwise."""
    name = type(module).__name__
    if isinstance(module, Square):
        return ("exact", "square", [0.0, 0.0, 1.0])
    if isinstance(module, Poly2):
        return ("exact", "poly2", [float(v) for v in module.coeffs.detach().cpu().numpy()])
    if name == "LeakyReLU":
        slope = float(module.negative_slope)
        return ("cheb", f"leaky_relu:{slope}", None)
    if name in ("ELU", "CELU"):
        return ("cheb", f"{name.lower()}:{float(module.alpha)}", None)
    if name == "Softplus":
        return ("cheb", f"softplus:{float(module.beta)}:{float(module.threshold)}", None)
    if name == "GELU" and getattr(module, "approximate", "none") == "tanh":
        return ("cheb", "gelu_tanh", None)
    if name in TORCH_TO_FUNCTION:
        return ("cheb", TORCH_TO_FUNCTION[name], None)
    raise ValueError(f"Unsupported activation {name} for CKKS; use one of {sorted(TORCH_TO_FUNCTION)} "
                     "or ckksml.nn.Square / ckksml.nn.Poly2")
