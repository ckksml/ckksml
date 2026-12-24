"""Execution backends for FHE programs.

Every model writes its encrypted computation ONCE, as a function ``forward(B, inputs)`` over an
abstract backend ``B``. The same function then runs on three backends:

* ``NumpyBackend``   (``fhe="simulate"``): slot vectors are numpy arrays; non-linear functions use
  the *same polynomial approximations* as the encrypted run. Simulation therefore reproduces the
  FHE output up to CKKS noise, and is used for calibration, accuracy estimates and tests.
* the evaluator of a CKKS library (``fhe="execute"``): slot vectors are ciphertexts
  (``OpenFHEBackend``, ``SEALBackend``; see ``ckksml.ckks.libraries``).
* ``DepthTracker``   (``compile``): values are just integers (consumed levels). Running the program
  on it gives the exact multiplicative depth and the set of rotation indices -> minimal context and
  minimal keys. Polynomials cost the depths measured on the library when it evaluates them natively
  (OpenFHE), and otherwise the tracker runs the generic algorithms below, as the library will.

Polynomial evaluation. ``cheb``, ``poly`` and ``cheb_unit`` have generic implementations here, built
on ``mul``/``add``/``wsum`` only: the baby-step giant-step evaluation of a Chebyshev series (powers
T_1..T_{k-1} of the baby steps, T_k, T_2k, T_4k, ... of the giant steps, and recursive division by
the giant steps). A series of degree d costs ceil(log2(d + 1)) + 1 levels, plus one for the affine map
of [lo, hi] onto [-1, 1], and about k + log2(d / k) + d / k ciphertext products. Libraries with a native
evaluator (OpenFHE) override them.

All backends record the rotation indices they are asked for and count operations by type.

Bootstrapping (Lattigo, for models deeper than any ring allows): ``Refresher`` wraps the tracker or the evaluator
and bootstraps a value just before an operation that would consume more levels than the value has left.

Semantics shared by all backends (CKKS SIMD semantics):
* a value is a vector of ``slots`` reals;
* constants are python scalars or numpy vectors of length ``slots`` (plaintexts);
* ``rotate(a, k)``: result[i] = a[(i + k) mod slots]  (positive k = left shift, like OpenFHE).
"""

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

from .approx import ChebyshevApprox, SignApprox, cheb_depth, cheb_unit_depth, horner, poly_depth, power_to_cheb

Const = float | int | np.ndarray


def _is_const(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating, np.ndarray))


def _scalar_of(c: Const) -> float | None:
    """Return the scalar value if ``c`` is a scalar or a constant vector, else None."""
    if isinstance(c, np.ndarray):
        if c.size and np.all(c == c.flat[0]):
            return float(c.flat[0])
        return None
    return float(c)



class Backend:
    """Abstract backend. Subclasses implement the primitive operations below."""

    name = "abstract"

    def __init__(self, slots: int):
        self.slots = int(slots)
        self.rotations = set()
        self.ops = Counter()

    # ---- primitives ---------------------------------------------------------------------------
    def add(self, a, b):
        raise NotImplementedError

    def sub(self, a, b):
        raise NotImplementedError

    def neg(self, a):
        raise NotImplementedError

    def mul(self, a, b):
        raise NotImplementedError

    def square(self, a):
        return self.mul(a, a)

    def wsum(self, values: Sequence, weights: Sequence[float], bias: Const | None = None):
        raise NotImplementedError

    def cheb(self, a, approx: ChebyshevApprox):
        """The Chebyshev interpolant ``approx`` (on [approx.lo, approx.hi]) at ``a``."""
        self.ops[f"cheb{approx.degree}"] += 1
        lo, hi = approx.lo, approx.hi
        y = a if (lo, hi) == (-1.0, 1.0) else self.add(self.mul(a, 2.0 / (hi - lo)), -(hi + lo) / (hi - lo))
        coeffs = [float(c) for c in approx.coeffs]
        coeffs[0] /= 2.0
        return _as_value(self, a, _cheb_series(self, y, coeffs))

    def poly(self, a, coeffs: Sequence[float]):
        """The polynomial with power-basis ``coeffs`` at ``a``."""
        self.ops[f"poly{len(coeffs) - 1}"] += 1
        return _as_value(self, a, _power_series(self, a, [float(c) for c in coeffs]))

    def cheb_unit(self, a, coeffs: Sequence[float]):
        """The polynomial with power-basis ``coeffs`` on inputs in [-1, 1], evaluated in the Chebyshev basis.

        Same value as ``poly``, much smaller CKKS error when the power-basis coefficients are large and cancel
        (the composite sign stages: up to ~110 in the power basis, ~1 in the Chebyshev basis). Measured on
        OpenFHE, N = 2^16, scale 40: error per sign stage 7e-5 with ``poly``, 4e-7 with ``cheb_unit``, same depth.
        """
        self.ops[f"cheb_unit{len(coeffs) - 1}"] += 1
        cheb = power_to_cheb(coeffs)
        cheb[0] /= 2.0
        return _as_value(self, a, _cheb_series(self, a, cheb))

    def rotate(self, a, k: int):
        raise NotImplementedError

    # ---- derived operations (shared) ----------------------------------------------------------
    def sign(self, a, approx: SignApprox):
        """Composite polynomial sign; input must already be normalized into [-1, 1]."""
        for coeffs in approx.stages:
            a = self.cheb_unit(a, coeffs)
        return a

    def step(self, a, approx: SignApprox):
        """Heaviside step (0 for x<0, 1 for x>0) = (sign(x) + 1) / 2, normalized input.

        The affine map (s + 1) / 2 is folded into the coefficients of the last composite stage,
        so the step costs exactly the depth of the sign (no extra level).
        """
        stages = approx.stages
        for coeffs in stages[:-1]:
            a = self.cheb_unit(a, coeffs)
        last = [0.5 * c for c in stages[-1]]
        last[0] += 0.5
        return self.cheb_unit(a, last)

    def step_many(self, values: list, approx: SignApprox) -> list:
        """``step`` of each value, stage by stage across the values: the same operations as one ``step`` per value,
        issued in an order that leaves independent operations side by side (the lattigo backend computes
        operations concurrently as they are issued)."""
        stages = approx.stages
        last = [0.5 * c for c in stages[-1]]
        last[0] += 0.5
        for coeffs in list(stages[:-1]) + [last]:
            values = [self.cheb_unit(v, coeffs) for v in values]
        return values

    def rot_sum_many(self, values: list, stride: int, count: int) -> list:
        """``rot_sum`` of each value, rotation by rotation across the values (see ``step_many``)."""
        if count <= 1:
            return list(values)
        if count & (count - 1):
            raise ValueError("rot_sum count must be a power of two")
        shift = stride
        while shift < stride * count:
            values = [self.add(v, self.rotate(v, shift)) for v in values]
            shift *= 2
        return values

    def rot_sum(self, a, stride: int, count: int):
        """sum_{m < count} rotate(a, m * stride) with log2(count) rotations (count: power of 2)."""
        if count <= 1:
            return a
        if count & (count - 1):
            raise ValueError("rot_sum count must be a power of two")
        shift = stride
        while shift < stride * count:
            a = self.add(a, self.rotate(a, shift))
            shift *= 2
        return a

    def product(self, values: list):
        """Balanced binary-tree product (depth ceil(log2(len)))."""
        values = list(values)
        if not values:
            raise ValueError("empty product")
        while len(values) > 1:
            nxt = [self.mul(values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)]
            if len(values) % 2:
                nxt.append(values[-1])
            values = nxt
        return values[0]

    def sum(self, values: Iterable):
        values = list(values)
        acc = values[0]
        for v in values[1:]:
            acc = self.add(acc, v)
        return acc


# ===============================================================================================
class NumpyBackend(Backend):
    """Clear simulation of the encrypted program (exact same arithmetic, no noise)."""

    name = "simulate"

    def _v(self, x):
        if isinstance(x, np.ndarray):
            return x
        return np.float64(x)

    def add(self, a, b):
        self.ops["add"] += 1
        return a + self._v(b)

    def sub(self, a, b):
        self.ops["add"] += 1
        return a - self._v(b)

    def neg(self, a):
        return -a

    def mul(self, a, b):
        self.ops["mul"] += 1
        return a * self._v(b)

    def wsum(self, values, weights, bias=None):
        self.ops["wsum"] += 1
        out = np.zeros(self.slots)
        for v, w in zip(values, weights):
            if w != 0.0:
                out = out + float(w) * v
        if bias is not None:
            out = out + self._v(bias)
        return out

    def cheb(self, a, approx):
        self.ops[f"cheb{approx.degree}"] += 1
        return approx(a)

    def poly(self, a, coeffs):
        self.ops[f"poly{len(coeffs) - 1}"] += 1
        return horner(coeffs, a)

    def cheb_unit(self, a, coeffs):
        self.ops[f"cheb_unit{len(coeffs) - 1}"] += 1
        return horner(coeffs, a)

    def rotate(self, a, k):
        k = int(k) % self.slots
        if k:
            self.rotations.add(k)
        self.ops["rotate"] += 1
        return np.roll(a, -k)


# ===============================================================================================
class Tracked:
    """A value of the DepthTracker: the number of levels consumed to produce it, and a bound on the absolute
    value of its slots (infinite when unknown)."""

    __slots__ = ("depth", "bound")

    def __init__(self, depth: int, bound: float = float("inf")):
        self.depth = int(depth)
        self.bound = float(bound)

    def __repr__(self):
        return f"Tracked(depth={self.depth}, bound={self.bound:.3g})"


def _abs_max(c) -> float:
    return float(np.max(np.abs(np.asarray(c, dtype=float)))) if np.size(c) else 0.0


class DepthTracker(Backend):
    """Computes the exact multiplicative depth and the rotation keys of a program.

    ``table``: depths of the native polynomial primitives of the library (``CKKSLibrary.depth_table``), or None
    when the library evaluates polynomials with the generic algorithms of ``Backend``, which the tracker then runs.
    Without ``table`` or ``generic``, the table is ``REFERENCE_DEPTH_TABLE`` (no CKKS library needed), or, when
    ``technique`` names an OpenFHE scaling technique, the one measured on OpenFHE for it.
    """

    name = "depth"

    def __init__(self, slots: int, technique: str | None = None, table: dict | None = None, generic: bool = False):
        super().__init__(slots)
        self.technique = technique
        self.table = None if generic else (table if table is not None else technique)
        self.max_depth = 0

    def _d(self, x) -> int:
        return x.depth if isinstance(x, Tracked) else 0

    def bound_of(self, x) -> float:
        """A bound on |x| over the slots: propagated from the inputs' bound, or the constant's maximum."""
        return x.bound if isinstance(x, Tracked) else _abs_max(x)

    def _out(self, depth: int, bound: float = float("inf")) -> Tracked:
        self.max_depth = max(self.max_depth, depth)
        return Tracked(depth, bound)

    def fresh(self) -> Tracked:
        return Tracked(0)

    def add(self, a, b):
        return self._out(max(self._d(a), self._d(b)), self.bound_of(a) + self.bound_of(b))

    def sub(self, a, b):
        return self.add(a, b)

    def neg(self, a):
        return self._out(self._d(a), self.bound_of(a))

    def mul(self, a, b):
        self.ops["mul"] += 1
        bound = self.bound_of(a) * self.bound_of(b)
        if _is_const(b):
            s = _scalar_of(b)
            if s is not None and s in (1.0, -1.0):
                return self._out(self._d(a), bound)
            return self._out(self._d(a) + 1, bound)
        return self._out(max(self._d(a), self._d(b)) + 1, bound)

    def wsum(self, values, weights, bias=None):
        self.ops["wsum"] += 1
        bound = sum(abs(float(w)) * self.bound_of(v) for v, w in zip(values, weights))
        return self._out(max(self._d(v) for v in values) + 1, bound + (_abs_max(bias) if bias is not None else 0.0))

    @staticmethod
    def _bounded(out, bound: float):
        return Tracked(out.depth, min(out.bound, bound)) if isinstance(out, Tracked) else out

    def cheb(self, a, approx):
        # a Chebyshev series is bounded by the sum of its coefficients' magnitudes on its interval
        bound = float(np.sum(np.abs(approx.coeffs)))
        if self.table is None:
            return self._bounded(super().cheb(a, approx), bound)
        self.ops[f"cheb{approx.degree}"] += 1
        return self._out(self._d(a) + cheb_depth(approx.degree, self.table), bound)

    def poly(self, a, coeffs):
        x = self.bound_of(a)
        bound = float(sum(abs(float(c)) * x ** k for k, c in enumerate(coeffs))) if np.isfinite(x) else float("inf")
        if self.table is None:
            return self._bounded(super().poly(a, coeffs), bound)
        self.ops[f"poly{len(coeffs) - 1}"] += 1
        return self._out(self._d(a) + poly_depth(len(coeffs) - 1, self.table), bound)

    def cheb_unit(self, a, coeffs):
        bound = float(np.sum(np.abs(power_to_cheb(coeffs))))           # on inputs in [-1, 1]
        if self.table is None:
            return self._bounded(super().cheb_unit(a, coeffs), bound)
        self.ops[f"cheb_unit{len(coeffs) - 1}"] += 1
        return self._out(self._d(a) + cheb_unit_depth(len(coeffs) - 1, self.table), bound)

    def rotate(self, a, k):
        k = int(k) % self.slots
        if k:
            self.rotations.add(k)
        self.ops["rotate"] += 1
        return self._out(self._d(a), self.bound_of(a))

    # ---- bootstrapping (see Refresher) ------------------------------------------------------------
    budget = 0

    def levels_left(self, a) -> int:
        return self.budget - self._d(a)

    def bootstrap(self, a, log_bound: int = 0) -> Tracked:
        return Tracked(0, self.bound_of(a))


# ===============================================================================================
class Refresher(Backend):
    """Bootstrapping: runs a program on ``inner`` and bootstraps an operand that has fewer levels left than the
    operation it enters consumes.

    Decisions are made only at the operations the program calls (the polynomial algorithms of ``inner`` run
    unchanged inside them) and depend only on levels, so the depth analysis (``inner`` a ``DepthTracker``) and the
    encrypted run (``inner`` the evaluator of the library) bootstrap the same values. ``budget``: the levels of a
    fresh or bootstrapped ciphertext that operations may consume. ``needs``: a ``DepthTracker`` of the library,
    which gives the levels each operation consumes. ``log_bound``: every value is below 2^log_bound in absolute
    value (the bootstrapping circuit works on values in [-1, 1]).

    ``site_log_bounds``: one such bound per bootstrap of a group of samples, in the order the program bootstraps
    (the k-th bootstrap of every group uses the k-th bound). A bootstrap returns its value with an absolute error
    of about 2^(log_bound - precision), so a bound fitted to each place, rather than the largest value of the whole
    model, keeps the precision of the values that are small. ``sites`` records, during a dry run on a
    ``DepthTracker``, the bound the tracker gives for each value bootstrapped.
    """

    def __init__(self, inner: Backend, budget: int, needs: "DepthTracker", log_bound: int = 0,
                 site_log_bounds: Sequence[int] | None = None):
        super().__init__(inner.slots)
        self.inner, self.budget, self.needs, self.log_bound = inner, int(budget), needs, int(log_bound)
        self.site_log_bounds = [int(b) for b in site_log_bounds] if site_log_bounds else None
        self.sites: list[float] = []
        self.rotations, self.ops = inner.rotations, inner.ops
        self.name = inner.name
        if isinstance(inner, DepthTracker):
            inner.budget = self.budget
        self._needs_of: dict = {}

    def __getattr__(self, attr):          # what the program asks of the library's evaluator (level, ctx, ...)
        return getattr(self.inner, attr)

    def _need(self, key, op) -> int:
        """Levels consumed by an operation, from the depth tracker of the library (cached by ``key``)."""
        if key is not None and key in self._needs_of:
            return self._needs_of[key][1]
        need = op(self.needs).depth
        if need > self.budget:
            raise ValueError(f"An operation of this model consumes {need} levels, more than the {self.budget} "
                             "levels a ciphertext has between two bootstraps")
        if key is not None:
            self._needs_of[key] = (key, need)
        return need

    def _ready(self, a, need: int, bound: float = float("inf")):
        """``a``, bootstrapped first when it has fewer than ``need`` levels left. ``bound``: a bound on |a| known
        from the operation it enters (the interval of a Chebyshev approximation)."""
        if _is_const(a) or need == 0 or self.inner.levels_left(a) >= need:
            return a
        bound_of = getattr(self.inner, "bound_of", None)
        self.sites.append(min(bound, bound_of(a)) if bound_of is not None else bound)
        log_bound = self.log_bound
        if self.site_log_bounds:
            log_bound = self.site_log_bounds[self.ops["bootstrap"] % len(self.site_log_bounds)]
        self.ops["bootstrap"] += 1
        return self.inner.bootstrap(a, log_bound)

    # ---- operations that consume levels ---------------------------------------------------------
    def mul(self, a, b):
        need = self._need(None, lambda t: t.mul(Tracked(0), b if _is_const(b) else Tracked(0)))
        same = a is b
        a = self._ready(a, need)
        b = a if same else self._ready(b, need)
        return self.inner.mul(a, b)

    def square(self, a):
        return self.inner.square(self._ready(a, self._need("square", lambda t: t.square(Tracked(0)))))

    def wsum(self, values, weights, bias=None):
        need = self._need("wsum", lambda t: t.wsum([Tracked(0)], [2.0]))
        return self.inner.wsum([self._ready(v, need) for v in values], weights, bias)

    def cheb(self, a, approx):
        need = self._need(("cheb", id(approx)), lambda t: t.cheb(Tracked(0), approx))
        return self.inner.cheb(self._ready(a, need, max(abs(approx.lo), abs(approx.hi))), approx)

    def poly(self, a, coeffs):
        key = ("poly",) + tuple(float(c) for c in coeffs)
        return self.inner.poly(self._ready(a, self._need(key, lambda t: t.poly(Tracked(0), coeffs))), coeffs)

    def cheb_unit(self, a, coeffs):
        key = ("cheb_unit",) + tuple(float(c) for c in coeffs)
        need = self._need(key, lambda t: t.cheb_unit(Tracked(0), coeffs))
        return self.inner.cheb_unit(self._ready(a, need), coeffs)

    # ---- operations that consume none -----------------------------------------------------------
    def add(self, a, b):
        return self.inner.add(a, b)

    def sub(self, a, b):
        return self.inner.sub(a, b)

    def neg(self, a):
        return self.inner.neg(a)

    def rotate(self, a, k):
        return self.inner.rotate(a, k)

    def sum(self, values):
        return self.inner.sum(values)


# ===============================================================================================
# Generic polynomial evaluation (baby-step giant-step), on the primitives of any backend
# ===============================================================================================


def _trim(coeffs: list[float]) -> list[float]:
    while len(coeffs) > 1 and coeffs[-1] == 0.0:
        coeffs = coeffs[:-1]
    return coeffs


def _split(degree: int) -> tuple[int, int]:
    """(k, m): baby steps k = 2^l and m giant steps with k * 2^m > degree, fewest ciphertext products."""
    total = max(1, int(degree) + 1)
    best = None
    for log_k in range(0, total.bit_length() + 1):
        k = 1 << log_k
        m = max(0, int(np.ceil(np.log2(total / k)))) if total > k else 0
        cost = k + m + (1 << m)
        if best is None or cost < best[0]:
            best = (cost, k, m)
    return best[1], best[2]


_NUMBER = (int, float, np.integer, np.floating)


def _as_value(B, x, value):
    """A constant result (a polynomial of degree 0) as a value of the backend, with the shape of ``x``.

    Inside the polynomial algorithms constants are plain numbers; a numpy array is a value (the simulation)."""
    if isinstance(value, _NUMBER):
        return B.add(B.mul(x, 0.0), float(value))
    return value


def _combine(B, q, giant, r):
    """q * giant + r, where q and r are values or constants (None = 0)."""
    if q is None:
        prod = None
    elif isinstance(q, _NUMBER):
        prod = B.mul(giant, float(q)) if q != 0.0 else None
    else:
        prod = B.mul(q, giant)
    if prod is None:
        return r
    if r is None or (isinstance(r, _NUMBER) and r == 0.0):
        return prod
    return B.add(prod, r)


def _linear(B, coeffs: list[float], basis: list):
    """sum_j coeffs[j] * basis[j] with basis[0] = 1 (a constant); returns a value, a constant or None."""
    coeffs = _trim(coeffs)
    values = [basis[j] for j in range(1, len(coeffs)) if coeffs[j] != 0.0]
    weights = [coeffs[j] for j in range(1, len(coeffs)) if coeffs[j] != 0.0]
    bias = coeffs[0]
    if not values:
        return bias if bias != 0.0 else None
    if len(values) == 1:
        out = values[0] if weights[0] == 1.0 else B.mul(values[0], weights[0])
        return B.add(out, bias) if bias != 0.0 else out
    return B.wsum(values, weights, bias if bias != 0.0 else None)


def _cheb_series(B, y, coeffs: list[float]):
    """sum_k coeffs[k] T_k(y), y in [-1, 1] (standard basis: f = sum c_k T_k)."""
    coeffs = _trim([float(c) for c in coeffs])
    degree = len(coeffs) - 1
    if degree == 0:
        return coeffs[0]
    k, m = _split(degree)
    k = max(k, 2)

    T = {1: y}

    def cheb_power(j: int):
        """T_j(y) by T_{a+b} = 2 T_a T_b - T_{|a-b|}, with a the largest power of 2 below j (depth ceil(log2 j))."""
        if j in T:
            return T[j]
        if j & (j - 1) == 0:              # T_{2a} = 2 T_a^2 - 1
            half = cheb_power(j // 2)
            sq = B.mul(half, half)
            T[j] = B.sub(B.add(sq, sq), 1.0)
            return T[j]
        a = 1 << (j.bit_length() - 1)
        b = j - a
        prod = B.mul(cheb_power(a), cheb_power(b))
        prod = B.add(prod, prod)
        T[j] = B.sub(prod, cheb_power(a - b)) if a != b else B.sub(prod, 1.0)
        return T[j]

    baby = [1.0] + [cheb_power(j) for j in range(1, k)]

    def evaluate(c: list[float], giant_index: int):
        """c has degree < k * 2^giant_index; divides by T_{k * 2^(giant_index - 1)}."""
        c = _trim(c)
        if len(c) <= k:
            return _linear(B, c, baby)
        K = k << (giant_index - 1)
        if len(c) <= K:
            return evaluate(c, giant_index - 1)
        # c = q * T_K + r with T_i = 2 T_{i-K} T_K - T_{2K-i} for K < i < 2K, and T_K = T_0 T_K
        q = [0.0] * (len(c) - K)
        r = list(c[:K])
        q[0] = c[K]
        for i in range(K + 1, len(c)):
            q[i - K] += 2.0 * c[i]
            r[2 * K - i] -= c[i]
        return _combine(B, evaluate(q, giant_index - 1), cheb_power(K), evaluate(r, giant_index - 1))

    return evaluate(coeffs, m)


def _power_series(B, x, coeffs: list[float]):
    """sum_k coeffs[k] x^k with the same baby-step giant-step structure (x^{a+b} = x^a x^b)."""
    coeffs = _trim([float(c) for c in coeffs])
    degree = len(coeffs) - 1
    if degree == 0:
        return coeffs[0]
    k, m = _split(degree)
    k = max(k, 2)
    P = {1: x}

    def power(j: int):
        if j in P:
            return P[j]
        a = 1 << (j.bit_length() - 1)
        if a == j:
            half = power(j // 2)
            P[j] = B.mul(half, half)
        else:
            P[j] = B.mul(power(a), power(j - a))
        return P[j]

    baby = [1.0] + [power(j) for j in range(1, k)]

    def evaluate(c: list[float], giant_index: int):
        c = _trim(c)
        if len(c) <= k:
            return _linear(B, c, baby)
        K = k << (giant_index - 1)
        if len(c) <= K:
            return evaluate(c, giant_index - 1)
        return _combine(B, evaluate(c[K:], giant_index - 1), power(K), evaluate(c[:K], giant_index - 1))

    return evaluate(coeffs, m)


def __getattr__(name):
    if name == "OpenFHEBackend":       # moved to the OpenFHE library module, which loads OpenFHE
        from .libraries.openfhe import OpenFHEBackend

        return OpenFHEBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
