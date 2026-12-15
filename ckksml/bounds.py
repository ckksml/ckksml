"""How the calibration box is chosen (the ``input_bounds`` parameter of every estimator).

The input box ``[lo, hi]`` of each feature ships in the client artifact: the client clips its inputs to it, tree
models derive their quantization grid from it and unused slots are filled with its centre. By default it is the
minimum and maximum of the calibration data, which are often values of single training records (the most
extreme patient of a clinical dataset, for instance). ``input_bounds`` replaces these extremes:

* ``None`` (default): minimum and maximum of the calibration data;
* an array of shape ``(n_features, 2)``: bounds known in advance, e.g. from the definition of each feature
  (age in [0, 120]); nothing about the data reaches the client;
* ``QuantileBounds(q)``: the ``q`` and ``1 - q`` quantiles of the calibration data. This hides the most
  extreme records but is still computed from the data, with no formal guarantee;
* ``DPBounds(epsilon, domain)``: the same quantiles computed with epsilon-differential privacy (exponential
  mechanism, Smith 2011) inside a public ``domain`` of shape ``(n_features, 2)``. The box, and everything the
  client artifact derives from it, is then epsilon-differentially private with respect to the calibration rows
  (replace-one-row neighbouring; the number of rows is public). With ``delta``, the budget is accounted with
  zero-concentrated differential privacy and the box is (epsilon, delta)-differentially private, which leaves
  each bound about three times more budget on 30 features.

The guarantee covers the box only. Preprocessing fitted on the calibration rows before ``compile`` (a
standardization, for instance) is computed from the same records and needs its own protection.

Inputs outside the box are clipped before encryption (``clip_inputs=True``), so every approximation interval stays
guaranteed whatever the bounds; tighter bounds clip more inputs, wider ones widen the intervals.
"""

from __future__ import annotations

import numpy as np


class QuantileBounds:
    """Per-feature ``q`` and ``1 - q`` quantiles of the calibration data (0 <= q < 0.5)."""

    def __init__(self, q: float = 0.01):
        self.q = q

    def __repr__(self):
        return f"QuantileBounds(q={self.q})"

    def __call__(self, X: np.ndarray):
        q = float(self.q)
        if not 0.0 <= q < 0.5:
            raise ValueError("QuantileBounds: q must be in [0, 0.5)")
        return np.quantile(X, q, axis=0), np.quantile(X, 1.0 - q, axis=0)


class DPBounds:
    """Per-feature ``q`` and ``1 - q`` quantiles with ``epsilon``-differential privacy.

    ``domain`` (shape ``(n_features, 2)``) is a public range for each feature, fixed without looking at the data;
    values outside it are clipped to it. Each of the ``2 * n_features`` quantiles uses the exponential mechanism
    (rank utility, sensitivity 1 when one row is replaced and the number of rows is public). Its budget is:

    * ``delta=None``: ``epsilon / (2 * n_features)`` (basic composition); the box is epsilon-DP;
    * ``delta > 0``: each mechanism is epsilon_0-bounded-range, hence (epsilon_0^2 / 8)-zCDP (Cesar and Rogers,
      ALT 2021); the ``2 * n_features`` of them compose to rho-zCDP with rho = n_features * epsilon_0^2 / 4, and
      rho-zCDP implies (rho + 2 sqrt(rho log(1/delta)), delta)-DP (Bun and Steinke, TCC 2016). epsilon_0 is the
      largest value for which this equals ``epsilon``, or ``epsilon / (2 * n_features)`` if that is larger (few
      features); the box is (epsilon, delta)-DP.
    ``random_state`` makes the draw reproducible. The box drawn for a calibration set is kept and returned
    again for the same data (models that build several boxes, such as pipelines and meta-estimators, then
    release one box and spend the budget once).
    """

    def __init__(self, epsilon: float, domain, q: float = 0.01, delta=None, random_state=None):
        self.epsilon, self.domain, self.q, self.delta, self.random_state = epsilon, domain, q, delta, random_state
        self._drawn = {}

    def __repr__(self):
        return f"DPBounds(epsilon={self.epsilon}, q={self.q}, delta={self.delta})"

    def __call__(self, X: np.ndarray):
        import hashlib

        X = np.ascontiguousarray(X, dtype=np.float64)
        key = (X.shape, hashlib.sha256(X.tobytes()).hexdigest(), float(self.epsilon), float(self.q), self.delta,
               np.asarray(self.domain, dtype=np.float64).tobytes())
        if key not in self._drawn:
            self._drawn[key] = self._draw(X)
        lo, hi = self._drawn[key]
        return lo.copy(), hi.copy()

    def _draw(self, X: np.ndarray):
        dom = np.asarray(self.domain, dtype=np.float64)
        d = X.shape[1]
        if dom.shape != (d, 2) or np.any(dom[:, 1] <= dom[:, 0]):
            raise ValueError(f"DPBounds: domain must have shape ({d}, 2) with lower < upper bounds")
        if not float(self.epsilon) > 0:
            raise ValueError("DPBounds: epsilon must be positive")
        q = float(self.q)
        if not 0.0 <= q < 0.5:
            raise ValueError("DPBounds: q must be in [0, 0.5)")
        rng = np.random.default_rng(self.random_state)
        eps = per_bound_epsilon(float(self.epsilon), self.delta, 2 * d)
        lo, hi = np.empty(d), np.empty(d)
        for f in range(d):
            a, b = dom[f]
            x = X[:, f]
            lo[f] = dp_quantile(x, q, eps, a, b, rng)
            hi[f] = dp_quantile(x, 1.0 - q, eps, a, b, rng)
            if hi[f] < lo[f]:
                lo[f], hi[f] = hi[f], lo[f]
        return lo, hi


def per_bound_epsilon(epsilon, delta, k):
    """Budget of each of ``k`` exponential mechanisms for a total of ``epsilon`` (pure DP) or (``epsilon``,
    ``delta``) (zCDP accounting, see DPBounds)."""
    if delta is None:
        return epsilon / k
    delta = float(delta)
    if not 0.0 < delta < 1.0:
        raise ValueError("DPBounds: delta must be in (0, 1)")
    L = np.log(1.0 / delta)
    s = -np.sqrt(L) + np.sqrt(L + epsilon)          # sqrt(rho): rho + 2 sqrt(rho L) = epsilon
    rho = s * s
    # basic composition is also (epsilon, delta)-DP: take whichever accounting leaves each bound more budget
    return float(max(epsilon / k, np.sqrt(8.0 * rho / k)))


def dp_quantile(x, q, epsilon, a, b, rng):
    """The ``q``-quantile of ``x`` with ``epsilon``-DP, inside the public range ``[a, b]`` (Smith 2011).

    The sorted values split ``[a, b]`` into ``n + 1`` intervals; interval ``i`` is chosen with probability
    proportional to its length times ``exp(-epsilon * |i - q n| / 2)`` (the utility has sensitivity 1), and the
    result is drawn uniformly inside it."""
    z = np.concatenate([[a], np.sort(np.clip(np.asarray(x, dtype=np.float64), a, b)), [b]])
    n = len(z) - 2
    width = np.diff(z)
    with np.errstate(divide="ignore"):
        logp = np.log(width) - 0.5 * epsilon * np.abs(np.arange(n + 1) - q * n)
    logp[width <= 0] = -np.inf
    p = np.exp(logp - logp.max())
    i = rng.choice(n + 1, p=p / p.sum())
    return float(rng.uniform(z[i], z[i + 1]))


def resolve(bounds, X: np.ndarray):
    """(lo, hi) of the calibration box for ``input_bounds`` and calibration data ``X``."""
    if bounds is None:
        return X.min(axis=0), X.max(axis=0)
    if callable(bounds):
        lo, hi = bounds(X)
        return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    arr = np.asarray(bounds, dtype=np.float64)
    if arr.shape != (X.shape[1], 2) or np.any(arr[:, 1] < arr[:, 0]):
        raise ValueError(f"input_bounds must be None, QuantileBounds, DPBounds or an array of shape "
                         f"({X.shape[1]}, 2) with lower <= upper bounds")
    return arr[:, 0].copy(), arr[:, 1].copy()
