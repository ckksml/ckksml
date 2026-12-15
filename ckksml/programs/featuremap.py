"""Slot-wise feature maps: encrypted preprocessing on one-ciphertext-per-feature inputs.

A ``FeatureMap`` turns a list of feature ciphertexts into another list of feature ciphertexts with
operations that act on every slot independently (weighted sums, products, polynomials). Any program
whose inputs are one ciphertext per feature with the same slot structure (feature-major, kernel and
neuron layouts, the k-NN pair layout) can therefore be preceded by feature maps: this is how
transformers and pipelines run on encrypted data.

Each map provides
* ``apply(B, feats)``: the encrypted computation (any backend);
* ``clear(X)``: the same computation in numpy, including the polynomial approximations, used to
  calibrate the next steps on exactly what the encrypted program computes;
* ``out_box(lo, hi)``: a guaranteed interval for every output given intervals for the inputs, so the
  approximation intervals of later steps hold for every clipped input;
* ``bound(lo, hi)``: a bound on the magnitude of every intermediate value.

Maps: AffineMap (exact), PolyMap (exact monomials), FunctionMap (one 1-D function of one input per
output, Chebyshev interpolant), StepMap (thresholds by composite signs), KernelMap (kernel expansion
followed by a linear map), NormalizeMap (l2 normalization), SketchMap (polynomial count sketch,
exact), ConcatMap and ChainMap (composition).
"""


import numpy as np

from ..ckks.approx import ChebyshevApprox, SignApprox


def _ilin(W, c, lo, hi):
    """Exact range of W x + c for x in the box [lo, hi] (per output)."""
    Wp, Wn = np.maximum(W, 0.0), np.minimum(W, 0.0)
    return Wp @ lo + Wn @ hi + c, Wp @ hi + Wn @ lo + c


class FeatureMap:
    n_in: int
    n_out: int

    def apply(self, B, feats: list):
        raise NotImplementedError

    def clear(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def out_box(self, lo, hi):
        raise NotImplementedError

    def bound(self, lo, hi) -> float:
        a, b = self.out_box(lo, hi)
        return float(max(np.abs(a).max(initial=0), np.abs(b).max(initial=0), 1.0))

    def describe(self):
        return {"map": type(self).__name__, "n_in": self.n_in, "n_out": self.n_out}


# ---------------------------------------------------------------------------------------------- exact maps
class AffineMap(FeatureMap):
    """y = W x + c. Rows that select one input unchanged cost nothing; others one weighted sum (1 level)."""

    def __init__(self, W, c=None):
        self.W = np.atleast_2d(np.asarray(W, dtype=np.float64))
        self.c = np.zeros(self.W.shape[0]) if c is None else np.asarray(c, dtype=np.float64).reshape(-1)
        self.n_out, self.n_in = self.W.shape

    def _selects(self, k):
        nz = np.flatnonzero(self.W[k])
        return int(nz[0]) if len(nz) == 1 and self.W[k, nz[0]] == 1.0 and self.c[k] == 0.0 else None

    def apply(self, B, feats):
        out = []
        for k in range(self.n_out):
            j = self._selects(k)
            out.append(feats[j] if j is not None else B.wsum(feats, self.W[k], float(self.c[k])))
        return out

    def clear(self, X):
        return X @ self.W.T + self.c

    def out_box(self, lo, hi):
        return _ilin(self.W, self.c, lo, hi)

    def bound(self, lo, hi):
        m = np.maximum(np.abs(lo), np.abs(hi))
        return float(max((np.abs(self.W) @ m + np.abs(self.c)).max(initial=0), m.max(initial=0), 1.0))

    def then(self, other: "AffineMap") -> "AffineMap":
        """self followed by other, as one affine map (one level instead of two)."""
        return AffineMap(other.W @ self.W, other.W @ self.c + other.c)


class PolyMap(FeatureMap):
    """Monomials: output k = prod_j x_j^P[k, j] (PolynomialFeatures). Exact."""

    def __init__(self, powers):
        self.P = np.asarray(powers, dtype=np.int64)
        self.n_out, self.n_in = self.P.shape

    def apply(self, B, feats):
        cache = {}

        def power(j, e):          # x_j^e by squaring, cached
            if (j, e) in cache:
                return cache[(j, e)]
            if e == 1:
                r = feats[j]
            elif e % 2 == 0:
                h = power(j, e // 2)
                r = B.square(h)
            else:
                r = B.mul(power(j, e - 1), feats[j])
            cache[(j, e)] = r
            return r

        out = []
        for k in range(self.n_out):
            factors = [power(j, int(e)) for j, e in enumerate(self.P[k]) if e > 0]
            out.append(B.product(factors) if factors else B.add(B.mul(feats[0], 0.0), 1.0))
        return out

    def clear(self, X):
        return np.prod(X[:, None, :] ** self.P[None, :, :], axis=2)

    def out_box(self, lo, hi):
        olo, ohi = np.ones(self.n_out), np.ones(self.n_out)
        for k in range(self.n_out):
            for j, e in enumerate(self.P[k]):
                if e == 0:
                    continue
                cand = np.array([lo[j] ** e, hi[j] ** e])
                plo = 0.0 if (e % 2 == 0 and lo[j] <= 0 <= hi[j]) else cand.min()
                phi = cand.max()
                prods = [olo[k] * plo, olo[k] * phi, ohi[k] * plo, ohi[k] * phi]
                olo[k], ohi[k] = min(prods), max(prods)
        return olo, ohi

    def bound(self, lo, hi):
        m = np.maximum(np.abs(lo), np.abs(hi))
        partial = max((np.prod(m ** self.P[k]) for k in range(self.n_out)), default=1.0)
        return float(max(partial, m.max(initial=0) ** max(int(self.P.max(initial=1)), 1), 1.0))


# ---------------------------------------------------------------------------------------------- approximated maps
class FunctionMap(FeatureMap):
    """Output k = g_k(x_{src[k]}): a one-dimensional function of one input, by a Chebyshev interpolant on the
    input's guaranteed interval (PowerTransformer, QuantileTransformer, SplineTransformer, ...)."""

    def __init__(self, src, approx: list[ChebyshevApprox], n_in: int):
        self.src, self.approx = list(src), list(approx)
        self.n_in, self.n_out = n_in, len(self.src)

    @classmethod
    def fit(cls, funcs, src, lo, hi, tol, max_degree=247, scale=None):
        approx = []
        for k, (f, j) in enumerate(zip(funcs, src)):
            a, b = float(lo[j]), float(hi[j])
            if not b > a:
                b = a + 1e-6
            grid = f(np.linspace(a, b, 2001))
            s = max(float(np.abs(grid).max()), 1e-9) if scale is None else scale
            approx.append(ChebyshevApprox.fit(f"g{k}", a, b, tol=tol * s, max_degree=max_degree, func=f))
        return cls(src, approx, len(lo))

    def apply(self, B, feats):
        return [B.cheb(feats[j], a) for j, a in zip(self.src, self.approx)]

    def clear(self, X):
        return np.stack([a(X[:, j]) for j, a in zip(self.src, self.approx)], axis=1)

    def out_box(self, lo, hi):
        olo, ohi = [], []
        for j, a in zip(self.src, self.approx):
            g = a(np.linspace(max(lo[j], a.lo), min(hi[j], a.hi), 2001))
            olo.append(g.min())
            ohi.append(g.max())
        return np.array(olo), np.array(ohi)

    def describe(self):
        d = super().describe()
        d["max_degree"] = max(a.degree for a in self.approx)
        d["max_error"] = max(a.max_error for a in self.approx)
        return d


class StepMap(FeatureMap):
    """Thresholds: output k = sum_m coef[k][m] * [x_{src[k]} >= t[k][m]] + const[k], each indicator by a composite
    sign on (x - t) / R with R the exact range over the interval (Binarizer, KBinsDiscretizer)."""

    def __init__(self, src, thresholds, coefs, consts, R, sign: SignApprox, n_in, offset=0.0):
        self.src, self.t, self.coefs, self.consts, self.R, self.sign = src, thresholds, coefs, consts, R, sign
        self.n_in, self.n_out = n_in, len(src)
        # tie offset: +h makes x = t count as above the threshold ([x >= t]), -h as below ([x > t])
        self.offset = float(offset)

    def apply(self, B, feats):
        cache, out = {}, []
        for j, ts, cs, c0, Rs in zip(self.src, self.t, self.coefs, self.consts, self.R):
            terms = []
            for t, c, R in zip(ts, cs, Rs):
                key = (j, t)
                if key not in cache:
                    cache[key] = B.step(B.add(B.mul(feats[j], 1.0 / R), -t / R + getattr(self, "offset", 0.0)),
                                        self.sign)
                terms.append(B.mul(cache[key], c) if c != 1.0 else cache[key])
            acc = B.sum(terms) if terms else B.mul(feats[j], 0.0)
            out.append(B.add(acc, c0) if c0 != 0 else acc)
        return out

    def clear(self, X):
        cols = []
        for j, ts, cs, c0, Rs in zip(self.src, self.t, self.coefs, self.consts, self.R):
            v = np.full(len(X), float(c0))
            for t, c, R in zip(ts, cs, Rs):
                v += c * (0.5 * (self.sign((X[:, j] - t) / R + getattr(self, "offset", 0.0)) + 1.0))
            cols.append(v)
        return np.stack(cols, axis=1)

    def out_box(self, lo, hi):
        olo, ohi = [], []
        slack = 1.05 * float(getattr(self.sign, "tol", 0.02))      # step outputs lie within tol of {0, 1}
        for cs, c0 in zip(self.coefs, self.consts):
            cs = np.asarray(cs, dtype=np.float64)
            olo.append(c0 + np.minimum(cs, 0).sum() - slack * np.abs(cs).sum())
            ohi.append(c0 + np.maximum(cs, 0).sum() + slack * np.abs(cs).sum())
        return np.array(olo), np.array(ohi)


class KernelMap(FeatureMap):
    """y = M k(x) + c with k_j(x) = K(x, s_j) for centres s_j (Nystroem, KernelPCA). rbf: u_j = ||x||^2 -
    2 s_j.x + ||s_j||^2 by one weighted sum, then exp(-gamma u) by a Chebyshev interpolant on the exact range
    of u over the box; poly: power of gamma s.x + coef0 (exact); sigmoid: tanh interpolant; linear: s.x."""

    def __init__(self, S, M, c, kernel, gamma, degree, coef0, approx: ChebyshevApprox | None):
        self.S, self.M = np.asarray(S, dtype=np.float64), np.atleast_2d(np.asarray(M, dtype=np.float64))
        self.c = np.asarray(c, dtype=np.float64).reshape(-1)
        self.kernel, self.gamma, self.degree, self.coef0 = kernel, float(gamma), int(degree), float(coef0)
        self.approx = approx
        self.n_in, self.n_out = self.S.shape[1], self.M.shape[0]

    @staticmethod
    def arg_range(S, kernel, gamma, coef0, lo, hi):
        if kernel == "rbf":
            a, b = (lo[None, :] - S) ** 2, (hi[None, :] - S) ** 2
            inside = (lo[None, :] <= S) & (hi[None, :] >= S)
            return np.where(inside, 0.0, np.minimum(a, b)).sum(1), np.maximum(a, b).sum(1)
        if kernel == "linear":          # k(x, s) = s.x (no gamma, no coef0)
            return _ilin(S, np.zeros(len(S)), lo, hi)
        return _ilin(gamma * S, np.full(len(S), coef0), lo, hi)

    @classmethod
    def build(cls, S, M, c, kernel, gamma, degree, coef0, lo, hi, tol, max_degree=247):
        approx = None
        if kernel in ("rbf", "sigmoid"):
            alo, ahi = cls.arg_range(S, kernel, gamma, coef0, lo, hi)
            a, b = float(alo.min()), float(ahi.max())
            b = b if b > a else a + 1e-6
            f = (lambda u, g=gamma: np.exp(-g * u)) if kernel == "rbf" else np.tanh
            w = max(float(np.abs(M).sum(axis=1).max()), 1e-12)
            approx = ChebyshevApprox.fit("kernel", a, b, tol=tol / w, max_degree=max_degree, func=f)
        return cls(S, M, c, kernel, gamma, degree, coef0, approx)

    def _k_clear(self, X):
        if self.kernel == "rbf":
            u = (X ** 2).sum(1)[:, None] - 2 * X @ self.S.T + (self.S ** 2).sum(1)[None, :]
            return self.approx(u)
        t = self.gamma * X @ self.S.T + self.coef0
        if self.kernel == "poly":
            return t ** self.degree
        if self.kernel == "sigmoid":
            return self.approx(t)
        return X @ self.S.T

    def apply(self, B, feats):
        if self.kernel == "rbf":
            xx = B.sum([B.square(x) for x in feats])
            K = [B.cheb(B.wsum([xx] + list(feats), np.concatenate([[1.0], -2.0 * s]), float(s @ s)), self.approx)
                 for s in self.S]
        elif self.kernel == "linear":
            K = [B.wsum(feats, s) for s in self.S]
        else:
            t = [B.wsum(feats, self.gamma * s, self.coef0) for s in self.S]
            K = [B.poly(ti, [0.0] * self.degree + [1.0]) for ti in t] if self.kernel == "poly" else \
                [B.cheb(ti, self.approx) for ti in t]
        return [B.wsum(K, self.M[k], float(self.c[k])) for k in range(self.n_out)]

    def clear(self, X):
        return self._k_clear(X) @ self.M.T + self.c

    def _k_box(self, lo, hi):
        alo, ahi = self.arg_range(self.S, self.kernel, self.gamma, self.coef0, lo, hi)
        if self.kernel == "rbf":
            g = self.approx(np.linspace(self.approx.lo, self.approx.hi, 4001))
            pad = 0.01 * float(g.max() - g.min()) + 1e-9     # extrema between grid points
            return np.full(len(self.S), g.min() - pad), np.full(len(self.S), g.max() + pad)
        if self.kernel == "sigmoid":
            return np.full(len(self.S), -1.01), np.full(len(self.S), 1.01)
        if self.kernel == "poly":
            m = np.maximum(np.abs(alo), np.abs(ahi)) ** self.degree
            return (np.zeros_like(m) if self.degree % 2 == 0 else -m), m
        return alo, ahi

    def out_box(self, lo, hi):
        klo, khi = self._k_box(lo, hi)
        return _ilin(self.M, self.c, klo, khi)

    def bound(self, lo, hi):
        alo, ahi = self.arg_range(self.S, self.kernel, self.gamma, self.coef0, lo, hi)
        m = np.maximum(np.abs(lo), np.abs(hi))
        b = [float(np.abs(alo).max()), float(np.abs(ahi).max()), float((m ** 2).sum()),
             float((2 * np.abs(self.S) @ m + (self.S ** 2).sum(1)).max() + (m ** 2).sum())]
        klo, khi = self._k_box(lo, hi)
        km = np.maximum(np.abs(klo), np.abs(khi))
        b.append(float((np.abs(self.M) @ km + np.abs(self.c)).max()))
        return max(max(b), 1.0)

    def describe(self):
        d = super().describe()
        d.update({"kernel": self.kernel, "centres": len(self.S)})
        if self.approx is not None:
            d.update({"kernel_degree": self.approx.degree, "kernel_max_error": self.approx.max_error})
        return d


class NormalizeMap(FeatureMap):
    """l2 normalization x / ||x||. 1 / sqrt(s) is interpolated on [s_lo, s_hi]: s_hi is guaranteed by the box;
    s_lo is calibrated on data (half the smallest squared norm observed), since the box may contain 0."""

    def __init__(self, approx: ChebyshevApprox, n):
        self.approx, self.n_in, self.n_out = approx, n, n

    def apply(self, B, feats):
        inv = B.cheb(B.sum([B.square(x) for x in feats]), self.approx)
        return [B.mul(x, inv) for x in feats]

    def clear(self, X):
        return X * self.approx((X ** 2).sum(1))[:, None]

    def out_box(self, lo, hi):
        return -1.01 * np.ones(self.n_out), 1.01 * np.ones(self.n_out)

    def bound(self, lo, hi):
        m = np.maximum(np.abs(lo), np.abs(hi))
        return float(max((m ** 2).sum(), 1.0 / np.sqrt(self.approx.lo), m.max(), 1.0))


class SketchMap(FeatureMap):
    """PolynomialCountSketch: count sketches C_d = L_d x (linear), product of their discrete Fourier transforms
    and inverse transform. Every step is a linear map or a product, so the result is computed exactly."""

    def __init__(self, L, n_in):
        self.L = np.asarray(L, dtype=np.float64)        # (degree, m, n_in)
        self.degree, self.m = self.L.shape[0], self.L.shape[1]
        self.n_in, self.n_out = n_in, self.m
        q = np.arange(self.m)
        ang = 2 * np.pi * np.outer(q, q) / self.m
        self.cos, self.sin = np.cos(ang), np.sin(ang)

    def apply(self, B, feats):
        prod_re = prod_im = None
        for d in range(self.degree):
            Fr, Fi = self.cos @ self.L[d], -self.sin @ self.L[d]   # DFT of the sketch, as linear maps of x
            re = [B.wsum(feats, Fr[q]) for q in range(self.m)]
            im = [B.wsum(feats, Fi[q]) for q in range(self.m)]
            if prod_re is None:
                prod_re, prod_im = re, im
            else:
                prod_re, prod_im = ([B.sub(B.mul(a, c), B.mul(b, e)) for a, b, c, e in zip(prod_re, prod_im, re, im)],
                                    [B.add(B.mul(a, e), B.mul(b, c)) for a, b, c, e in zip(prod_re, prod_im, re, im)])
        out = []
        for k in range(self.m):   # real part of the inverse DFT
            w = np.concatenate([self.cos[k], -self.sin[k]]) / self.m
            out.append(B.wsum(prod_re + prod_im, w))
        return out

    def clear(self, X):
        P = np.ones((len(X), self.m), dtype=complex)
        for d in range(self.degree):
            P *= np.fft.fft(X @ self.L[d].T, axis=1)
        return np.real(np.fft.ifft(P, axis=1))

    def out_box(self, lo, hi):
        m = np.maximum(np.abs(lo), np.abs(hi))
        r = np.prod([np.abs(self.L[d]).sum(0) @ m for d in range(self.degree)]) * 1.01
        return -np.full(self.m, r), np.full(self.m, r)

    def bound(self, lo, hi):
        # every input goes to one bucket of each sketch, so |DFT_q(C_d)| <= sum_q' |C_d[q']| <= r_d for every q (and
        # so are its real and imaginary parts, and every partial sum of the weighted sums, since |cos|, |sin| <= 1);
        # partial products of the transforms stay below prod r_d, and the inverse transform sums 2m terms / m
        m = np.maximum(np.abs(lo), np.abs(hi))
        r = [float(np.abs(self.L[d]).sum(0) @ m) for d in range(self.degree)]
        return float(max(2.0 * np.prod(r), max(r), m.max(initial=0), 1.0))


# ---------------------------------------------------------------------------------------------- composition
class ConcatMap(FeatureMap):
    """Several maps applied to the same inputs, outputs concatenated (FeatureUnion, ColumnTransformer)."""

    def __init__(self, maps: list[FeatureMap], n_in):
        self.maps, self.n_in = maps, n_in
        self.n_out = sum(m.n_out for m in maps)

    def apply(self, B, feats):
        return [y for m in self.maps for y in m.apply(B, feats)]

    def clear(self, X):
        return np.hstack([m.clear(X) for m in self.maps])

    def out_box(self, lo, hi):
        boxes = [m.out_box(lo, hi) for m in self.maps]
        return np.concatenate([b[0] for b in boxes]), np.concatenate([b[1] for b in boxes])

    def bound(self, lo, hi):
        return max(m.bound(lo, hi) for m in self.maps)


class ChainMap(FeatureMap):
    """Maps applied one after the other; consecutive affine maps are merged into one."""

    def __init__(self, maps: list[FeatureMap]):
        merged = []
        for m in maps:
            if merged and isinstance(m, AffineMap) and isinstance(merged[-1], AffineMap):
                merged[-1] = merged[-1].then(m)
            else:
                merged.append(m)
        self.maps = merged
        self.n_in, self.n_out = merged[0].n_in, merged[-1].n_out

    def apply(self, B, feats):
        for m in self.maps:
            feats = m.apply(B, feats)
        return feats

    def clear(self, X):
        for m in self.maps:
            X = m.clear(X)
        return X

    def boxes(self, lo, hi):
        out = [(lo, hi)]
        for m in self.maps:
            lo, hi = m.out_box(lo, hi)
            out.append((lo, hi))
        return out

    def out_box(self, lo, hi):
        return self.boxes(lo, hi)[-1]

    def bound(self, lo, hi):
        b = 1.0
        for m, (l, h) in zip(self.maps, self.boxes(lo, hi)):
            b = max(b, m.bound(l, h))
        return b

    def describe(self):
        return {"maps": [m.describe() for m in self.maps]}


class SqDistMap(FeatureMap):
    """Squared euclidean distances to centres: ||x||^2 - 2 c.x + ||c||^2 (one squaring per input, shared, and
    one weighted sum per centre). Exact."""

    def __init__(self, C):
        self.C = np.atleast_2d(np.asarray(C, dtype=np.float64))
        self.n_out, self.n_in = self.C.shape

    def apply(self, B, feats):
        xx = B.sum([B.square(x) for x in feats])
        return [B.wsum([xx] + list(feats), np.concatenate([[1.0], -2.0 * c]), float(c @ c)) for c in self.C]

    def clear(self, X):
        return (X ** 2).sum(1)[:, None] - 2 * X @ self.C.T + (self.C ** 2).sum(1)[None, :]

    def out_box(self, lo, hi):
        a, b = (lo[None, :] - self.C) ** 2, (hi[None, :] - self.C) ** 2
        inside = (lo[None, :] <= self.C) & (hi[None, :] >= self.C)
        return np.where(inside, 0.0, np.minimum(a, b)).sum(1), np.maximum(a, b).sum(1)

    def bound(self, lo, hi):
        m = np.maximum(np.abs(lo), np.abs(hi))
        xx = float((m ** 2).sum())
        centred = xx + (2 * np.abs(self.C) @ m + (self.C ** 2).sum(1)).max()
        return float(max(centred, self.out_box(lo, hi)[1].max(), 1.0))
