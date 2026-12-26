"""Polynomials on encrypted values, with few ciphertext products (baby-step giant-step).

A polynomial is divided by a giant step ``T_K``, then its quotient and remainder again, until the parts are short enough
to be weighted sums of the baby steps ``T_1 ... T_{k-1}``. ``plan`` chooses ``k`` and every division, from the number of
products and the depth. Odd and even polynomials, such as those of the sign, need fewer steps.

The algorithms run on the primitives of any ``Backend``. The libraries without native polynomials use them.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, lru_cache
from math import isqrt
from typing import NamedTuple

import numpy as np

_NUMBER = (int, float, np.integer, np.floating)


# ---- plan -------------------------------------------------------------------------------------
class Division(NamedTuple):
    """Division by the giant step ``K``. The parts are divisions, or None for weighted sums of baby steps."""

    K: int
    quotient: Division | None
    remainder: Division | None


class _Cost(NamedTuple):
    work: float
    division: Division | None


def _log2(n: int) -> int:
    """ceil(log2(n)): the depth of the step n."""
    return (n - 1).bit_length()


def _factors(j: int) -> tuple[int, int]:
    """The steps whose product gives the step j > 1, at depth ceil(log2(j))."""
    if j % 2 == 0:
        return j // 2, j // 2
    a = 1 << (j.bit_length() - 1)
    return a, j - a


def _steps(wanted, chebyshev: bool) -> set[int]:
    """The steps to compute for the ``wanted`` ones, without the step 1."""
    steps, todo = set(), list(wanted)
    while todo:
        j = todo.pop()
        if j > 1 and j not in steps:
            steps.add(j)
            a, b = _factors(j)
            todo += [a, b, a - b] if chebyshev else [a, b]
    return steps


@lru_cache(maxsize=1024)
def plan(degree: int, parity: int | None = None, chebyshev: bool = True, sums: bool = False) -> Division | None:
    """The divisions of a polynomial. ``parity``: 0 or 1 when only the coefficients of even or odd steps are not zero
    (the constant is always allowed). ``sums``: whether a sum of products costs as much as one product. The depth does
    not depend on it."""
    found = _search(degree + 1, parity, chebyshev, False)
    # a product takes longer with more levels, a little less than with their square
    depth = min(found, key=lambda d: (found[d].work * d ** 1.5, d))
    return (_search(degree + 1, parity, chebyshev, True) if sums else found)[depth].division


def _search(n: int, parity: int | None, chebyshev: bool, sums: bool) -> dict[int, _Cost]:
    """The least work to evaluate ``n`` coefficients, for each depth."""
    best: dict[int, _Cost] = {}
    for k in range(2, max(2, min(n, 2 * isqrt(n) + 2)) + 1):        # more baby steps never pay off
        if parity is not None and k % 2:
            continue
        baby = [j for j in range(1, min(k, n)) if parity is None or j % 2 == parity]
        giants: list[int] = []
        while True:
            work = len(_steps(baby + giants, chebyshev))
            for depth, cost in _divide(n, k, tuple(giants), parity, sums).items():
                if depth not in best or work + cost.work < best[depth].work:
                    best[depth] = _Cost(work + cost.work, cost.division)
            following = k << len(giants)
            if following >= n:
                break
            giants.append(following)
    return best


def _divide(n: int, k: int, giants: tuple[int, ...], parity: int | None, sums: bool) -> dict[int, _Cost]:
    """The least work to evaluate ``n`` coefficients from the steps, for each depth of the result."""

    @cache
    def options(n: int) -> dict[int, _Cost]:
        if parity is not None and n > 1 and (n - 1) % 2 != parity:
            n -= 1                                          # the last coefficient is zero
        if n <= k:
            return {0 if n == 1 else _log2(n - 1) + 1: _Cost(0.0, None)}
        found: dict[int, _Cost] = {}
        for K in [K for K in giants if n > K][-3:]:         # the smaller ones never win
            for q_depth, q in options(n - K).items():
                depth = max(q_depth, _log2(K)) + 1
                product = 0.0 if n - K == 1 else 1.0       # a constant quotient is a weight
                for r_depth, r in options(K).items():
                    # a remainder that ends in a product of the same level joins the sum
                    joined = sums and r.division is not None and r_depth == depth
                    work = q.work + r.work + (0.1 if joined else product)
                    total = max(depth, r_depth)
                    if total not in found or work < found[total].work:
                        found[total] = _Cost(work, Division(K, q.division, r.division))
        return found

    return options(n)


# ---- evaluation -------------------------------------------------------------------------------
def _trim(coeffs: list[float]) -> list[float]:
    while len(coeffs) > 1 and coeffs[-1] == 0.0:
        coeffs = coeffs[:-1]
    return coeffs


def as_value(B, x, value):
    """A constant result (a polynomial of degree 0) as a value of the backend, with the shape of ``x``.

    Inside the polynomial algorithms constants are plain numbers; a numpy array is a value (the simulation)."""
    if isinstance(value, _NUMBER):
        return B.add(B.mul(x, 0.0), float(value))
    return value


def _combine(B, q, giant: Callable, r):
    """q * giant() + r, where q and r are values or constants (None = 0)."""
    if q is None or (isinstance(q, _NUMBER) and q == 0.0):
        return r
    product = B.mul(giant(), float(q)) if isinstance(q, _NUMBER) else B.mul(q, giant())
    if r is None or (isinstance(r, _NUMBER) and r == 0.0):
        return product
    return B.add(product, r)


def _linear(B, coeffs: list[float], step: Callable):
    """sum_j coeffs[j] * step(j) with step 0 = 1 (a constant); returns a value, a constant or None."""
    bias = coeffs[0]
    terms = [(step(j), c) for j, c in enumerate(coeffs) if j and c != 0.0]
    if not terms:
        return bias if bias != 0.0 else None
    if len(terms) == 1:
        (value, weight), = terms
        out = value if weight == 1.0 else B.mul(value, weight)
        return B.add(out, bias) if bias != 0.0 else out
    return B.wsum([v for v, _ in terms], [w for _, w in terms], bias if bias != 0.0 else None)


def _evaluate(B, coeffs: list[float], step: Callable, split: Callable, chebyshev: bool):
    # rounding errors in the place of zeros would hide that a function is odd or even
    negligible = 1e-16 * sum(abs(float(c)) for c in coeffs)
    coeffs = _trim([float(c) if abs(c) > negligible else 0.0 for c in coeffs])
    if len(coeffs) == 1:
        return coeffs[0]
    parities = {j % 2 for j, c in enumerate(coeffs) if j and c != 0.0}
    parity = parities.pop() if len(parities) == 1 else None

    def evaluate(c: list[float], division: Division | None):
        c = _trim(c)
        if division is None:
            return _linear(B, c, step)
        K, quotient, remainder = division
        if len(c) <= K:
            return evaluate(c, remainder)
        q, r = split(c, K)
        return _combine(B, evaluate(q, quotient), lambda: step(K), evaluate(r, remainder))

    out = evaluate(coeffs, plan(len(coeffs) - 1, parity, chebyshev, B.sums_of_products))
    return 0.0 if out is None else out


def chebyshev_series(B, y, coeffs: list[float]):
    """sum_k coeffs[k] T_k(y), y in [-1, 1] (standard basis: f = sum c_k T_k)."""
    T = {1: y}

    def step(j: int):
        """T_j(y), by T_{a+b} = 2 T_a T_b - T_{a-b}."""
        if j not in T:
            a, b = _factors(j)
            product = B.mul(step(a), step(b))
            T[j] = B.sub(B.add(product, product), 1.0 if a == b else step(a - b))
        return T[j]

    def split(c: list[float], K: int):
        # T_i = 2 T_{i-K} T_K - T_{|2K-i|}, from the last step down to K, as the difference can be K or more
        c, q = list(c), [0.0] * (len(c) - K)
        for i in range(len(c) - 1, K, -1):
            q[i - K] = 2.0 * c[i]
            c[abs(2 * K - i)] -= c[i]
        q[0] = c[K]
        return q, c[:K]

    return _evaluate(B, coeffs, step, split, chebyshev=True)


def power_series(B, x, coeffs: list[float]):
    """sum_k coeffs[k] x^k."""
    P = {1: x}

    def step(j: int):
        if j not in P:
            a, b = _factors(j)
            P[j] = B.mul(step(a), step(b))
        return P[j]

    return _evaluate(B, coeffs, step, lambda c, K: (c[K:], c[:K]), chebyshev=False)
