"""Polynomial approximations of non-polynomial functions for CKKS.

CKKS only evaluates additions and multiplications, so every non-linear function (sigmoid, exp,
ReLU, sign, 1/x, ...) is replaced by a polynomial that is accurate on a known input interval.

Two families are provided:

* ``ChebyshevApprox`` - one Chebyshev interpolant of degree d on [lo, hi], evaluated in OpenFHE with
  the Paterson-Stockmeyer algorithm (``EvalChebyshevSeries``). Its multiplicative depth only grows
  with ceil(log2(d)), so for each depth there is a *largest* degree that costs nothing more
  (``DEPTH_OPTIMAL_DEGREES``); ``ChebyshevApprox.fit(..., tol=...)`` picks the smallest such degree
  meeting the requested accuracy.

* ``SignApprox`` - the composite polynomial sign of Cheon, Kim & Kim, "Efficient Homomorphic
  Comparison Methods with Optimal Complexity" (ASIACRYPT 2020): g_n applied d_g times then f_n
  applied d_f times. A single interpolant cannot be sharp around 0 at low depth; the composition
  reaches error 2^-beta for |x| >= 2^-alpha with depth O(log alpha + log beta). The iteration counts
  are chosen by exact numerical simulation for the required (eps, tolerance).

The multiplicative depth of each primitive is *measured* on the installed OpenFHE (tiny insecure
context, once per process) instead of being hard-coded, so the compiler's depth accounting is exact
for the running library version and scaling technique.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from numpy.polynomial import chebyshev as npcheb

from .._openfhe import openfhe as o

# largest Chebyshev degree for each Paterson-Stockmeyer depth (OpenFHE FUNCTION_EVALUATION.md)
DEPTH_OPTIMAL_DEGREES = (5, 13, 27, 59, 119, 247, 495, 1007, 2031)

# ---------------------------------------------------------------------------------------------
# Named functions (named so that approximations are serializable and reproducible)
# ---------------------------------------------------------------------------------------------


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _relu(x):
    return np.maximum(x, 0.0)


def _softplus(x):
    return np.logaddexp(0.0, x)


def _gelu(x):
    from math import erf, sqrt

    return 0.5 * x * (1.0 + np.vectorize(erf)(x / sqrt(2.0)))


def _silu(x):
    return x * _sigmoid(x)


def _celu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


FUNCTIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "sigmoid": _sigmoid,
    "tanh": np.tanh,
    "relu": _relu,
    "exp": np.exp,
    "inverse": lambda x: 1.0 / x,
    "sqrt": np.sqrt,
    "inv_sqrt": lambda x: 1.0 / np.sqrt(x),
    "softplus": _softplus,
    "gelu": _gelu,
    "silu": _silu,
    "celu": _celu,
    "elu": _celu,
    "identity": lambda x: x,
    "square": lambda x: x * x,
    "log": np.log,
}


class CKKSApproximationWarning(UserWarning):
    """An approximation does not meet its requested tolerance, or its interval is not guaranteed."""


def get_function(name: str) -> Callable[[np.ndarray], np.ndarray]:
    """Function by name; parametrized activations: 'leaky_relu:s', 'elu:a', 'celu:a', 'softplus:beta:threshold',
    'gelu_tanh'."""
    kind, _, args = name.partition(":")
    vals = [float(v) for v in args.split(":")] if args else []
    if kind == "leaky_relu":
        return lambda x, s=vals[0]: np.where(x > 0, x, s * x)
    if kind == "elu" and vals:
        return lambda x, a=vals[0]: np.where(x > 0, x, a * np.expm1(np.minimum(x, 0)))
    if kind == "celu" and vals:
        return lambda x, a=vals[0]: np.where(x > 0, x, a * np.expm1(np.minimum(x, 0) / a))
    if kind == "softplus" and vals:
        beta, thr = vals
        return lambda x, b=beta, t=thr: np.where(b * x > t, x, np.logaddexp(0.0, b * x) / b)
    if kind == "gelu_tanh":
        return lambda x: 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
    if name not in FUNCTIONS:
        raise ValueError(f"Unknown function {name!r}; known: {sorted(FUNCTIONS)}")
    return FUNCTIONS[name]


# ---------------------------------------------------------------------------------------------
# Empirical depth table (measured once on the installed OpenFHE)
# ---------------------------------------------------------------------------------------------


def _probe_context(scaling_technique):
    p = o.CCParamsCKKSRNS()
    p.SetSecurityLevel(o.SecurityLevel.HEStd_NotSet)
    p.SetRingDim(1 << 11)
    p.SetMultiplicativeDepth(12)  # each primitive is measured alone: it never needs more than ~9
    p.SetScalingModSize(40)
    p.SetFirstModSize(60)
    p.SetScalingTechnique(scaling_technique)
    cc = o.GenCryptoContext(p)
    for f in (o.PKESchemeFeature.PKE, o.PKESchemeFeature.KEYSWITCH, o.PKESchemeFeature.LEVELEDSHE,
              o.PKESchemeFeature.ADVANCEDSHE):
        cc.Enable(f)
    kp = cc.KeyGen()
    cc.EvalMultKeyGen(kp.secretKey)
    return cc, kp


def _need(ct) -> int:
    """Levels consumed so far (includes a pending lazy rescale under FLEXIBLEAUTO)."""
    return ct.GetLevel() + ct.GetNoiseScaleDeg() - 1


def _cache_file(technique: str) -> str:
    import os
    from importlib.metadata import version

    try:
        v = version("openfhe")
    except Exception:  # noqa: BLE001
        v = "unknown"
    base = os.environ.get("CKKSML_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "ckksml"))
    return os.path.join(base, f"depth_table_openfhe-{v}_{technique}.json")


@cache
def depth_table(scaling_technique_name: str = "FLEXIBLEAUTO") -> dict[str, object]:
    """Measure the depth of every primitive used by the compiler, for one scaling technique.

    Measured once per (OpenFHE version, technique) on a tiny insecure context and cached on disk
    (``~/.cache/ckksml``). Chebyshev depths are measured up to degree 119 (the table is +1 level per
    doubling of the degree, which ``cheb_depth`` extrapolates).
    """
    import json
    import os

    path = _cache_file(scaling_technique_name)
    if os.path.exists(path):
        with open(path) as fh:
            d = json.load(fh)
        if "cheb_unit" in d:          # a table without it is measured again
            return {"offset": d["offset"], "cheb": {int(k): v for k, v in d["cheb"].items()},
                    "poly": {int(k): v for k, v in d["poly"].items()},
                    "cheb_unit": {int(k): v for k, v in d["cheb_unit"].items()}}

    from .params import SCALING_TECHNIQUES

    cc, kp = _probe_context(SCALING_TECHNIQUES[scaling_technique_name])
    x = np.linspace(-0.9, 0.9, cc.GetRingDimension() // 2)
    ct = cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext(x))
    offset = _need(cc.EvalMult(ct, 0.5)) - 1  # 1 for FLEXIBLEAUTOEXT, 0 otherwise
    cheb = {}
    for d in DEPTH_OPTIMAL_DEGREES[:5]:
        coeffs = o.EvalChebyshevCoefficients(np.tanh, -1.0, 2.0, d)  # non-symmetric: includes affine map
        cheb[d] = _need(cc.EvalChebyshevSeries(ct, coeffs, -1.0, 2.0)) - offset
    poly = {}
    for d in range(1, 16):
        coeffs = [0.0] + [0.1] * d
        poly[d] = _need(cc.EvalPoly(ct, coeffs)) - offset
    cheb_unit = {}                    # Chebyshev series on [-1, 1] (no affine map): composite sign stages
    for d in range(1, 16):
        coeffs = [0.1] * (d + 1)
        cheb_unit[d] = _need(cc.EvalChebyshevSeries(ct, coeffs, -1.0, 1.0)) - offset
    table = {"offset": offset, "cheb": cheb, "poly": poly, "cheb_unit": cheb_unit}
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(table, fh)
    except OSError:
        pass
    return table


def cheb_depth(degree: int, technique: str = "FLEXIBLEAUTO") -> int:
    table = depth_table(technique)["cheb"]
    for d in sorted(table):
        if degree <= d:
            return table[d]
    # above the measured degrees: +1 level per step of the depth-optimal degree sequence
    top = max(table)
    seq = [d for d in DEPTH_OPTIMAL_DEGREES if d > top]
    for k, d in enumerate(seq, start=1):
        if degree <= d:
            return table[top] + k
    return table[top] + len(seq) + int(np.ceil(np.log2((degree + 1) / (seq[-1] + 1))))


def poly_depth(degree: int, technique: str = "FLEXIBLEAUTO") -> int:
    table = depth_table(technique)["poly"]
    if degree in table:
        return table[degree]
    return table[max(table)] + int(np.ceil(np.log2((degree + 1) / (max(table) + 1))))


def cheb_unit_depth(degree: int, technique: str = "FLEXIBLEAUTO") -> int:
    """Depth of a Chebyshev series on [-1, 1] (``Backend.cheb_unit``)."""
    table = depth_table(technique)["cheb_unit"]
    if degree in table:
        return table[degree]
    return table[max(table)] + int(np.ceil(np.log2((degree + 1) / (max(table) + 1))))


def power_to_cheb(coeffs: Sequence[float]) -> list[float]:
    """Power-basis coefficients -> Chebyshev coefficients in OpenFHE's convention (f = c0/2 + sum c_k T_k)."""
    c = [float(v) for v in npcheb.poly2cheb(np.asarray(coeffs, dtype=np.float64))]
    c[0] *= 2.0
    return c


# ---------------------------------------------------------------------------------------------
# Chebyshev approximation
# ---------------------------------------------------------------------------------------------


@dataclass
class ChebyshevApprox:
    """f(x) ~ c0/2 + sum_k c_k T_k((2x - lo - hi)/(hi - lo)) on [lo, hi] (OpenFHE convention)."""

    name: str
    lo: float
    hi: float
    degree: int
    coeffs: list[float] = field(repr=False)
    max_error: float = float("nan")

    @classmethod
    def fit(cls, name: str, lo: float, hi: float, degree: int | None = None, tol: float | None = None,
            max_degree: int = 1007, func: Callable | None = None) -> "ChebyshevApprox":
        """Fit ``name`` on [lo, hi]. Either a fixed ``degree`` or the smallest depth-optimal degree
        whose max absolute error on a dense grid is <= ``tol``."""
        f = func or get_function(name)
        lo, hi = float(lo), float(hi)
        if not hi > lo:
            raise ValueError(f"Invalid interval [{lo}, {hi}] for {name}")
        if degree is None:
            if tol is None:
                raise ValueError("Give either degree or tol")
            best = None
            for d in DEPTH_OPTIMAL_DEGREES:
                if d > max_degree:
                    break
                approx = cls._make(name, f, lo, hi, d)
                best = approx
                if approx.max_error <= tol:
                    return approx
            import warnings

            warnings.warn(f"{name} on [{lo:.4g}, {hi:.4g}]: tolerance {tol:.3g} not reached up to degree "
                          f"{best.degree}; using the best approximation (max error {best.max_error:.3g}, reported by "
                          "describe())", CKKSApproximationWarning, stacklevel=2)
            return best
        return cls._make(name, f, lo, hi, int(degree))

    @classmethod
    def _make(cls, name, f, lo, hi, degree):
        # f may return an array of one value (numpy >= 2.5 refuses float() on it)
        coeffs = list(o.EvalChebyshevCoefficients(lambda v: float(np.asarray(f(np.float64(v))).reshape(-1)[0]), lo, hi,
                                                  degree))
        approx = cls(name=name, lo=lo, hi=hi, degree=degree, coeffs=coeffs)
        grid = np.linspace(lo, hi, 8001)
        approx.max_error = float(np.max(np.abs(approx(grid) - f(grid))))
        return approx

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the interpolant in the clear (numpy) - identical to what EvalChebyshevSeries computes."""
        x = np.asarray(x, dtype=np.float64)
        t = (2.0 * x - (self.lo + self.hi)) / (self.hi - self.lo)
        c = np.array(self.coeffs, dtype=np.float64)
        c[0] /= 2.0
        return npcheb.chebval(t, c)

    def depth(self, technique: str = "FLEXIBLEAUTO") -> int:
        return cheb_depth(self.degree, technique)

    def to_dict(self):
        return {"name": self.name, "lo": self.lo, "hi": self.hi, "degree": self.degree, "coeffs": self.coeffs,
                "max_error": self.max_error}

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


# ---------------------------------------------------------------------------------------------
# Composite sign (Cheon-Kim-Kim 2020)
# ---------------------------------------------------------------------------------------------

# f_n(x) = sum_{i=0}^{n} (1/4^i) * C(2i, i) * x * (1 - x^2)^i   (fixes +-1, flat there)
F_POLYS = {
    1: [0, 3 / 2, 0, -1 / 2],
    2: [0, 15 / 8, 0, -10 / 8, 0, 3 / 8],
    3: [0, 35 / 16, 0, -35 / 16, 0, 21 / 16, 0, -5 / 16],
    4: [0, 315 / 128, 0, -420 / 128, 0, 378 / 128, 0, -180 / 128, 0, 35 / 128],
}
# g_n: minimax-type polynomials with a much larger slope at 0 (moves small inputs away from 0 fast)
G_POLYS = {
    1: [0, 2126 / 1024, 0, -1359 / 1024],
    2: [0, 3334 / 1024, 0, -6108 / 1024, 0, 3796 / 1024],
    3: [0, 4589 / 1024, 0, -16577 / 1024, 0, 25614 / 1024, 0, -12860 / 1024],
    4: [0, 5850 / 1024, 0, -34974 / 1024, 0, 97015 / 1024, 0, -113492 / 1024, 0, 46623 / 1024],
}


def horner(coeffs: Sequence[float], x) -> np.ndarray:
    """sum_k c[k] x^k with in-place Horner steps; odd polynomials (the composite sign stages) are
    evaluated as c0 + x q(x^2), which halves the multiplications."""
    x = np.asarray(x, dtype=np.float64)
    c = np.asarray(coeffs, dtype=np.float64)
    if c.size > 2 and not np.any(c[2::2]):
        c0, c = c[0], c[1::2]
        y = x * x
    else:
        c0, y = None, x
    out = np.full(y.shape, c[-1])
    for k in range(c.size - 2, -1, -1):
        out *= y
        out += c[k]
    if c0 is not None:
        out *= x
        if c0:
            out += c0
    return out


def _polyval(coeffs: Sequence[float], x: np.ndarray) -> np.ndarray:
    return horner(coeffs, x)


@dataclass
class SignApprox:
    """sign(x) on [-1, 1] ~ f_n^(d_f) o g_n^(d_g) (x).  Accurate (|err| <= tol) for |x| >= eps."""

    n: int
    d_g: int
    d_f: int
    eps: float
    tol: float
    achieved_error: float = float("nan")

    @property
    def stages(self) -> list[list[float]]:
        return [G_POLYS[self.n]] * self.d_g + [F_POLYS[self.n]] * self.d_f

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64)
        for c in self.stages:
            y = _polyval(c, y)
        return y

    def depth(self, technique: str = "FLEXIBLEAUTO") -> int:
        return (self.d_g + self.d_f) * cheb_unit_depth(2 * self.n + 1, technique)

    @classmethod
    def design(cls, eps: float, tol: float = 1e-3, technique: str = "FLEXIBLEAUTO", max_iter: int = 16) -> "SignApprox":
        """Smallest-depth (n, d_g, d_f) with max_{eps<=|x|<=1} |p(x) - sign(x)| <= tol, by simulation.

        The error is evaluated on a dense log-spaced grid over [eps, 1] (p is odd, so x>0 suffices).
        """
        if not 0 < eps < 1:
            raise ValueError("eps must be in (0, 1)")
        grid = np.unique(np.concatenate([np.geomspace(eps, 1.0, 20000), np.linspace(eps, 1.0, 20000)]))
        best = None
        for n in (1, 2, 3, 4):
            per = cheb_unit_depth(2 * n + 1, technique)
            for total in range(1, max_iter + 1):
                found = None
                for d_g in range(total, -1, -1):
                    d_f = total - d_g
                    cand = cls(n=n, d_g=d_g, d_f=d_f, eps=eps, tol=tol)
                    y = cand(grid)
                    if not np.all(np.isfinite(y)):
                        continue
                    err = float(np.max(np.abs(y - 1.0)))
                    # also guard against overshoot outside [-1, 1] (would break later products)
                    if err <= tol and np.max(np.abs(y)) <= 1.0 + tol:
                        cand.achieved_error = err
                        found = cand
                        break
                if found is not None:
                    depth = total * per
                    if best is None or depth < best[0] or (depth == best[0] and total < best[1]):
                        best = (depth, total, found)
                    break
        if best is None:
            raise ValueError(f"No composite sign approximation reaches tol={tol} for eps={eps} "
                             f"within {max_iter} iterations")
        return best[2]

    def to_dict(self):
        return {"n": self.n, "d_g": self.d_g, "d_f": self.d_f, "eps": self.eps, "tol": self.tol,
                "achieved_error": self.achieved_error}

    @classmethod
    def from_dict(cls, d):
        return cls(**d)
