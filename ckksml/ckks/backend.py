"""Execution backends for FHE programs.

Every model writes its encrypted computation ONCE, as a function ``forward(B, inputs)`` over an
abstract backend ``B``. The same function then runs on three backends:

* ``NumpyBackend``   (``fhe="simulate"``): slot vectors are numpy arrays; non-linear functions use
  the *same polynomial approximations* as the encrypted run. Simulation therefore reproduces the
  FHE output up to CKKS noise, and is used for calibration, accuracy estimates and tests.
* ``OpenFHEBackend`` (``fhe="execute"``): slot vectors are CKKS ciphertexts.
* ``DepthTracker``   (``compile``): values are just integers (consumed levels). Running the program
  on it gives the exact multiplicative depth (using the empirically measured per-primitive depths
  of ``approx.depth_table``) and the set of rotation indices -> minimal context and minimal keys.

All backends record the rotation indices they are asked for and count operations by type.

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
        raise NotImplementedError

    def poly(self, a, coeffs: Sequence[float]):
        raise NotImplementedError

    def cheb_unit(self, a, coeffs: Sequence[float]):
        """The polynomial with power-basis ``coeffs`` on inputs in [-1, 1], evaluated in the Chebyshev basis.

        Same value as ``poly``, much smaller CKKS error when the power-basis coefficients are large and cancel
        (the composite sign stages: up to ~110 in the power basis, ~1 in the Chebyshev basis). Measured on
        OpenFHE, N = 2^16, scale 40: error per sign stage 7e-5 with ``poly``, 4e-7 with ``cheb_unit``, same depth.
        """
        raise NotImplementedError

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
    """A value of the DepthTracker: the number of levels consumed to produce it."""

    __slots__ = ("depth",)

    def __init__(self, depth: int):
        self.depth = int(depth)

    def __repr__(self):
        return f"Tracked(depth={self.depth})"


class DepthTracker(Backend):
    """Computes the exact multiplicative depth and the rotation keys of a program."""

    name = "depth"

    def __init__(self, slots: int, technique: str = "FLEXIBLEAUTO"):
        super().__init__(slots)
        self.technique = technique
        self.max_depth = 0

    def _d(self, x) -> int:
        return x.depth if isinstance(x, Tracked) else 0

    def _out(self, depth: int) -> Tracked:
        self.max_depth = max(self.max_depth, depth)
        return Tracked(depth)

    def fresh(self) -> Tracked:
        return Tracked(0)

    def add(self, a, b):
        return self._out(max(self._d(a), self._d(b)))

    def sub(self, a, b):
        return self.add(a, b)

    def neg(self, a):
        return self._out(self._d(a))

    def mul(self, a, b):
        self.ops["mul"] += 1
        if _is_const(b):
            s = _scalar_of(b)
            if s is not None and s in (1.0, -1.0):
                return self._out(self._d(a))
            return self._out(self._d(a) + 1)
        return self._out(max(self._d(a), self._d(b)) + 1)

    def wsum(self, values, weights, bias=None):
        self.ops["wsum"] += 1
        return self._out(max(self._d(v) for v in values) + 1)

    def cheb(self, a, approx):
        self.ops[f"cheb{approx.degree}"] += 1
        return self._out(self._d(a) + cheb_depth(approx.degree, self.technique))

    def poly(self, a, coeffs):
        self.ops[f"poly{len(coeffs) - 1}"] += 1
        return self._out(self._d(a) + poly_depth(len(coeffs) - 1, self.technique))

    def cheb_unit(self, a, coeffs):
        self.ops[f"cheb_unit{len(coeffs) - 1}"] += 1
        return self._out(self._d(a) + cheb_unit_depth(len(coeffs) - 1, self.technique))

    def rotate(self, a, k):
        k = int(k) % self.slots
        if k:
            self.rotations.add(k)
        self.ops["rotate"] += 1
        return self._out(self._d(a))


# ===============================================================================================
class OpenFHEBackend(Backend):
    """Runs the program on CKKS ciphertexts (server side: needs only public evaluation keys)."""

    name = "execute"

    def __init__(self, ctx, max_cached_plaintexts: int = 256):
        super().__init__(ctx.slots)
        self.ctx = ctx
        self.cc = ctx.cc
        self._pt_cache = {}
        self._max_cached = max_cached_plaintexts
        self._cheb_coeffs = {}

    # plaintext encoding, cached per (array identity, level): model constants used by several
    # sample groups are encoded once; the cache is bounded (FIFO) because an encoded plaintext is
    # as large as a ciphertext half (N * levels * 8 bytes).
    def _pt(self, arr: np.ndarray, level: int):
        key = (id(arr), level)
        entry = self._pt_cache.get(key)
        if entry is not None and entry[0] is arr:
            return entry[1]
        self.ops["encode"] += 1
        pt = self.cc.MakeCKKSPackedPlaintext(np.ascontiguousarray(arr, dtype=np.float64), 1, level)
        if len(self._pt_cache) >= self._max_cached:
            self._pt_cache.pop(next(iter(self._pt_cache)))
        self._pt_cache[key] = (arr, pt)
        return pt

    def add(self, a, b):
        self.ops["add"] += 1
        if _is_const(b):
            s = _scalar_of(b)
            if s is not None:
                return a if s == 0.0 else self.cc.EvalAdd(a, s)
            return self.cc.EvalAdd(a, self._pt(b, a.GetLevel()))
        return self.cc.EvalAdd(a, b)

    def sub(self, a, b):
        self.ops["add"] += 1
        if _is_const(b):
            s = _scalar_of(b)
            if s is not None:
                return a if s == 0.0 else self.cc.EvalSub(a, s)
            return self.cc.EvalSub(a, self._pt(b, a.GetLevel()))
        return self.cc.EvalSub(a, b)

    def neg(self, a):
        return self.cc.EvalNegate(a)

    def mul(self, a, b):
        self.ops["mul"] += 1
        if _is_const(b):
            s = _scalar_of(b)
            if s is not None:
                if s == 1.0:
                    return a
                if s == -1.0:
                    return self.cc.EvalNegate(a)
                return self.cc.EvalMult(a, s)
            return self.cc.EvalMult(a, self._pt(b, a.GetLevel()))
        self.ops["mul_ct"] += 1
        if a is b:
            return self.cc.EvalSquare(a)
        return self.cc.EvalMult(a, b)

    def wsum(self, values, weights, bias=None):
        self.ops["wsum"] += 1
        pairs = [(v, float(w)) for v, w in zip(values, weights) if w != 0.0]
        if not pairs:
            # all-zero weights: 0 * x keeps the ciphertext shape/level
            out = self.cc.EvalMult(values[0], 0.0)
        elif len(pairs) == 1:
            out = self.cc.EvalMult(pairs[0][0], pairs[0][1])
        else:
            out = self.cc.EvalLinearWSum([p[0] for p in pairs], [p[1] for p in pairs])
        if bias is not None:
            out = self.add(out, bias)
        return out

    def cheb(self, a, approx):
        self.ops[f"cheb{approx.degree}"] += 1
        return self.cc.EvalChebyshevSeries(a, approx.coeffs, approx.lo, approx.hi)

    def poly(self, a, coeffs):
        self.ops[f"poly{len(coeffs) - 1}"] += 1
        return self.cc.EvalPoly(a, [float(c) for c in coeffs])

    def cheb_unit(self, a, coeffs):
        self.ops[f"cheb_unit{len(coeffs) - 1}"] += 1
        key = tuple(float(c) for c in coeffs)
        cheb = self._cheb_coeffs.get(key)
        if cheb is None:
            cheb = self._cheb_coeffs[key] = power_to_cheb(key)
        return self.cc.EvalChebyshevSeries(a, cheb, -1.0, 1.0)

    def rotate(self, a, k):
        k = int(k) % self.slots
        if k == 0:
            return a
        self.rotations.add(k)
        self.ops["rotate"] += 1
        return self.cc.EvalRotate(a, k)

    def rot_sum(self, a, stride, count):
        """In-place accumulation variant (fresh accumulator, so shared inputs are never mutated)."""
        if count <= 1:
            return a
        if count & (count - 1):
            raise ValueError("rot_sum count must be a power of two")
        acc = self.cc.EvalAdd(a, self.rotate(a, stride))
        shift = 2 * stride
        while shift < stride * count:
            self.cc.EvalAddInPlace(acc, self.rotate(acc, shift))
            self.ops["add"] += 1
            shift *= 2
        return acc

    def sum(self, values):
        values = list(values)
        if len(values) == 1:
            return values[0]
        acc = self.cc.EvalAdd(values[0], values[1])
        for v in values[2:]:
            self.cc.EvalAddInPlace(acc, v)
        self.ops["add"] += len(values) - 1
        return acc
