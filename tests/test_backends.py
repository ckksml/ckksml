"""The CKKS library layer: choosing a backend, the generic polynomial algorithms, and the same models on every
installed library (encrypted results against the simulation, client/server deployment)."""

import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest
from conftest import FAST

import ckksml.sklearn as cs
from ckksml import CKKSParams
from ckksml.ckks import available_backends, default_backend, get_library
from ckksml.ckks.approx import ChebyshevApprox, SignApprox, power_to_cheb
from ckksml.ckks.backend import Backend, DepthTracker, NumpyBackend, Tracked
from ckksml.ckks.libraries import PREFERENCE
from ckksml.ckks.polynomials import chebyshev_series, power_series
from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer

INSTALLED = [name for name in PREFERENCE if name in available_backends()]   # the ones chosen by default
HAS_SEAL = any(importlib.util.find_spec(name) is not None for name in ("any_seal", "seal"))


def _params(backend):
    return dict(FAST, backend=backend)


# ----------------------------------------------------------------------------- choosing a backend
def test_backend_names_are_checked():
    with pytest.raises(ValueError, match="backend"):
        CKKSParams(backend="heaan")
    assert CKKSParams(backend="seal").backend == "seal"
    assert CKKSParams().backend is None


def _refuse(monkeypatch, name, message):
    """Make the library ``name`` refuse every model at compile, as SEAL refuses a model deeper than it allows."""
    lib = get_library(name)

    def check_params(params):
        raise ValueError(message)

    monkeypatch.setattr(lib, "check_params", check_params)


@pytest.mark.skipif(len(INSTALLED) < 2, reason="needs two CKKS libraries")
def test_compile_falls_back_to_the_next_library_that_can_run_the_model(monkeypatch, binary_data):
    Xtr, Xte, ytr, _ = binary_data
    monkeypatch.delenv("CKKSML_BACKEND", raising=False)
    first, second = [name for name in PREFERENCE if name in INSTALLED][:2]
    _refuse(monkeypatch, first, f"No secure {first} ring for this depth")
    m = cs.LogisticRegression(ckks_params=dict(FAST, backend=None)).fit(Xtr, ytr).compile(Xtr)
    assert m.fhe_circuit_.context.library.name == second
    np.testing.assert_array_equal(m.predict(Xte[:4], fhe="simulate"), m.predict(Xte[:4]))
    # a library named in the parameters is used or refused, never replaced
    with pytest.raises(ValueError, match=f"No secure {first} ring"):
        cs.LogisticRegression(ckks_params=dict(FAST, backend=first)).fit(Xtr, ytr).compile(Xtr)
    monkeypatch.setenv("CKKSML_BACKEND", first)
    with pytest.raises(ValueError, match=f"No secure {first} ring"):
        cs.LogisticRegression(ckks_params=dict(FAST, backend=None)).fit(Xtr, ytr).compile(Xtr)


@pytest.mark.skipif(len(INSTALLED) < 2, reason="needs two CKKS libraries")
def test_compile_gives_the_reason_of_each_library_when_none_can_run_the_model(monkeypatch, binary_data):
    Xtr, _, ytr, _ = binary_data
    monkeypatch.delenv("CKKSML_BACKEND", raising=False)
    for name in INSTALLED:
        _refuse(monkeypatch, name, f"{name} has no ring for this depth")
    with pytest.raises(ValueError, match="None of the installed CKKS libraries") as info:
        cs.LogisticRegression(ckks_params=dict(FAST, backend=None)).fit(Xtr, ytr).compile(Xtr)
    for name in INSTALLED:
        assert f"{name}: {name} has no ring for this depth." in str(info.value)


def test_without_a_ckks_library_models_compile_for_simulation(monkeypatch, binary_data, tmp_path):
    import ckksml.base

    Xtr, Xte, ytr, _ = binary_data
    monkeypatch.delenv("CKKSML_BACKEND", raising=False)
    monkeypatch.setattr(ckksml.base, "available_backends", lambda: [])
    m = cs.LogisticRegression(ckks_params=dict(FAST, backend=None)).fit(Xtr, ytr)
    with pytest.warns(UserWarning, match="compiled for fhe='simulate' only"):
        m.compile(Xtr)
    assert m.fhe_circuit_.describe()["backend"] == "simulation"
    np.testing.assert_array_equal(m.predict(Xte, fhe="simulate"), m.predict(Xte))
    with pytest.raises(ImportError, match="can only be simulated"):
        m.predict(Xte[:2], fhe="execute")
    with pytest.raises(ImportError, match="can only be simulated"):
        FHEModelDev(tmp_path / "artifacts", m).save()


def test_simulation_mode_can_be_chosen_on_any_system(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    sim = cs.RandomForestClassifier(n_estimators=3, max_depth=3, random_state=0,
                                    ckks_params=dict(FAST, backend="simulation")).fit(Xtr, ytr).compile(Xtr)
    ref = cs.RandomForestClassifier(n_estimators=3, max_depth=3, random_state=0,
                                    ckks_params=dict(FAST, backend=INSTALLED[0])).fit(Xtr, ytr).compile(Xtr)
    assert sim.fhe_circuit_.program_depth == ref.fhe_circuit_.program_depth
    np.testing.assert_allclose(sim.predict_proba(Xte, fhe="simulate"), ref.predict_proba(Xte, fhe="simulate"),
                               atol=1e-9)


def test_default_backend_follows_the_environment(monkeypatch):
    monkeypatch.setenv("CKKSML_BACKEND", INSTALLED[0])
    assert default_backend() == INSTALLED[0]
    monkeypatch.setenv("CKKSML_BACKEND", "nope")
    with pytest.raises(ValueError, match="CKKSML_BACKEND"):
        default_backend()
    monkeypatch.delenv("CKKSML_BACKEND")
    assert default_backend() in INSTALLED


@pytest.mark.skipif(not HAS_SEAL, reason="neither any-seal nor seal-python is installed")
def test_seal_refuses_what_it_does_not_support(binary_data):
    Xtr, _, ytr, _ = binary_data
    for bad in ({"scaling_technique": "FIXEDAUTO"}, {"key_switch_technique": "BV"},
                {"secret_key_dist": "SPARSE_TERNARY"}, {"security_level": "128_quantum"}):
        m = cs.LogisticRegression(ckks_params=dict(_params("seal"), **bad)).fit(Xtr, ytr)
        with pytest.raises(ValueError, match="seal backend does not support"):
            m.compile(Xtr)


# ----------------------------------------------------------------------------- generic polynomial algorithms
class _GenericNumpy(NumpyBackend):
    """The simulation, but polynomials evaluated with the generic algorithms of ``Backend``."""

    cheb = Backend.cheb
    poly = Backend.poly
    cheb_unit = Backend.cheb_unit


@pytest.mark.parametrize("name,lo,hi,degree", [("sigmoid", -8, 8, 5), ("tanh", -3, 2, 13), ("exp", -4, 1, 27),
                                               ("sigmoid", -12, 12, 59), ("relu", -2, 2, 119)])
def test_generic_chebyshev_matches_the_interpolant(name, lo, hi, degree):
    approx = ChebyshevApprox.fit(name, lo, hi, degree=degree)
    x = np.linspace(lo, hi, 257)
    B = _GenericNumpy(len(x))
    np.testing.assert_allclose(B.cheb(x, approx), approx(x), atol=1e-9)


@pytest.mark.parametrize("coeffs", [[0.3], [0.1, -2.0], [1.0, 0.0, -0.5, 0.25], list(np.linspace(-1, 1, 16))])
def test_generic_power_and_unit_series(coeffs):
    x = np.linspace(-1, 1, 101)
    B = _GenericNumpy(len(x))
    expected = np.polynomial.polynomial.polyval(x, coeffs)
    np.testing.assert_allclose(B.poly(x, coeffs), expected, atol=1e-9)
    np.testing.assert_allclose(B.cheb_unit(x, coeffs), expected, atol=1e-9)


def test_generic_sign_stages():
    s = SignApprox.design(0.05, tol=1e-2)
    x = np.concatenate([np.linspace(-1, -0.05, 50), np.linspace(0.05, 1, 50)])
    np.testing.assert_allclose(_GenericNumpy(len(x)).sign(x, s), s(x), atol=1e-9)


@pytest.mark.parametrize("degree", [1, 2, 3, 5, 7, 13, 15, 27, 59, 119])
def test_generic_depth(degree):
    """ceil(log2(d + 1)) + 1 levels on [-1, 1], one more with the affine map of [lo, hi]."""
    T = DepthTracker(slots=8, generic=True)
    unit = T.cheb_unit(Tracked(0), [0.1] * (degree + 1)).depth
    assert unit <= int(np.ceil(np.log2(degree + 1))) + 1
    approx = ChebyshevApprox.fit("tanh", -1, 2, degree=degree) if degree > 1 else None
    if approx is not None:
        assert T.cheb(Tracked(0), approx).depth <= unit + 1


class _Products(_GenericNumpy):
    """Counts the products of two values."""

    products = 0

    def mul(self, a, b):
        self.products += isinstance(b, np.ndarray)
        return super().mul(a, b)


@pytest.mark.parametrize("nonzero,degree,products,depth", [
    ("all", 7, 5, 3), ("all", 15, 7, 5), ("all", 16, 7, 5), ("all", 27, 11, 5),
    ("odd", 5, 3, 3), ("odd", 9, 5, 4), ("odd", 27, 10, 5), ("even", 8, 3, 4), ("even", 16, 6, 5)])
def test_polynomials_take_few_products(nonzero, degree, products, depth):
    coeffs = np.random.default_rng(0).uniform(0.5, 1.0, degree + 1)
    if nonzero != "all":
        coeffs[2 if nonzero == "odd" else 1::2] = 0.0
    x = np.linspace(-1, 1, 33)
    for basis, value in ((np.polynomial.polynomial.polyval, "poly"), (np.polynomial.chebyshev.chebval, "chebyshev")):
        B, T = _Products(len(x)), DepthTracker(slots=8, generic=True)
        series = power_series if value == "poly" else chebyshev_series
        np.testing.assert_allclose(series(B, x, coeffs), basis(x, coeffs), atol=1e-9)
        assert (B.products, series(T, Tracked(0), coeffs).depth) == (products, depth)


@pytest.mark.parametrize("sums", [False, True])
def test_every_degree_is_evaluated(sums):
    x = np.linspace(-1, 1, 9)
    rng = np.random.default_rng(1)
    for degree in range(1, 90):
        coeffs = rng.uniform(-1, 1, degree + 1)
        if degree % 3 == 0:                  # odd or even
            coeffs[np.arange(degree + 1) % 2 != degree % 2] = 0.0
        B = _GenericNumpy(len(x))
        B.sums_of_products = sums
        expected = np.polynomial.chebyshev.chebval(x, coeffs)
        np.testing.assert_allclose(chebyshev_series(B, x, coeffs), expected, atol=1e-9)


def test_power_to_cheb_convention():
    c = power_to_cheb([0.0, 0.0, 1.0])            # x^2 = (T_0 + T_2) / 2, T_0 term halved: c0 = 1.0
    np.testing.assert_allclose(c, [1.0, 0.0, 0.5])


# ----------------------------------------------------------------------------- the same models on every library
MODELS = [
    ("logistic", lambda p: cs.LogisticRegression(ckks_params=p, fhe_output="proba"), "binary"),
    ("tree", lambda p: cs.DecisionTreeClassifier(ckks_params=p, max_depth=3, random_state=0), "binary"),
    ("forest", lambda p: cs.RandomForestClassifier(ckks_params=p, n_estimators=3, max_depth=3, n_bits=4,
                                                   random_state=0), "binary"),
    ("mlp", lambda p: cs.MLPClassifier(ckks_params=p, hidden_layer_sizes=(6,), max_iter=300, random_state=0), "iris"),
    ("ridge", lambda p: cs.Ridge(ckks_params=p), "regression"),
]


@pytest.mark.parametrize("backend", INSTALLED)
@pytest.mark.parametrize("label,make,data", MODELS, ids=[m[0] for m in MODELS])
def test_encrypted_matches_simulation(backend, label, make, data, binary_data, iris_data, regression_data):
    Xtr, Xte, ytr, _ = {"binary": binary_data, "iris": iris_data, "regression": regression_data}[data]
    m = make(_params(backend)).fit(Xtr, ytr).compile(Xtr)
    assert m.fhe_circuit_.describe()["backend"] == backend
    X = Xte[:8]
    if data == "regression":
        np.testing.assert_allclose(m.predict(X, fhe="execute"), m.predict(X, fhe="simulate"), rtol=1e-3, atol=1e-3)
    else:
        np.testing.assert_allclose(m.predict_proba(X, fhe="execute"), m.predict_proba(X, fhe="simulate"), atol=2e-3)


@pytest.mark.parametrize("backend", INSTALLED)
def test_deployment_on_every_backend(backend, binary_data, tmp_path):
    Xtr, Xte, ytr, _ = binary_data
    m = cs.RandomForestClassifier(ckks_params=_params(backend), n_estimators=2, max_depth=3, n_bits=4,
                                  random_state=0).fit(Xtr, ytr).compile(Xtr)
    FHEModelDev(tmp_path / "dep", m).save()
    client = FHEModelClient(tmp_path / "dep", key_dir=tmp_path / "keys")
    assert client.backend == backend
    server = FHEModelServer(tmp_path / "dep")
    out = server.run(client.encrypt_serialize(Xte[:6]), client.get_serialized_evaluation_keys())
    np.testing.assert_array_equal(client.predict(out), m.predict(Xte[:6], fhe="simulate"))
    again = FHEModelClient(tmp_path / "dep", key_dir=tmp_path / "keys")      # keys read back from key_dir
    np.testing.assert_array_equal(again.predict(out), client.predict(out))


@pytest.mark.skipif(len(INSTALLED) < 2, reason="needs two CKKS libraries")
def test_payloads_of_another_backend_are_refused(binary_data, tmp_path):
    Xtr, Xte, ytr, _ = binary_data
    paths = {}
    for b in INSTALLED[:2]:
        m = cs.LogisticRegression(ckks_params=_params(b)).fit(Xtr, ytr).compile(Xtr)
        FHEModelDev(tmp_path / b, m).save()
        paths[b] = tmp_path / b
    a, b = INSTALLED[:2]
    client = FHEModelClient(paths[a])
    with pytest.raises(ValueError, match="same backend"):
        FHEModelServer(paths[b]).run(client.encrypt_serialize(Xte[:2]), client.get_serialized_evaluation_keys())


@pytest.mark.skipif(not HAS_SEAL, reason="neither any-seal nor seal-python is installed")
def test_seal_scales_stay_close_to_the_target():
    from ckksml.ckks.libraries.seal import _chain

    primes, scales = _chain(1 << 15, 18, 40, 60)
    assert len(primes) == 18 + 2 and len(set(primes)) == len(primes)
    assert max(abs(np.log2(s) - 40) for s in scales) < 1e-4
    lib = get_library("seal")
    assert lib.ring_dim(CKKSParams(backend="seal"), 18, 40) == 1 << 15
    assert lib.ring_dim(CKKSParams(backend="seal"), 40, 40) is None          # beyond SEAL's largest secure ring
    # the depth cap also holds without security, where evaluation keys would otherwise exhaust the memory
    assert lib.ring_dim(CKKSParams.insecure_test(ring_dim=1 << 15, backend="seal"), 56, 40) is None


@pytest.mark.skipif(not HAS_SEAL, reason="neither any-seal nor seal-python is installed")
def test_seal_says_when_a_model_is_too_deep(iris_data):
    Xtr, _, ytr, _ = iris_data
    params = dict(CKKSParams.insecure_test(ring_dim=1 << 15).to_dict(), backend="seal")
    m = cs.KNeighborsClassifier(n_neighbors=3, ckks_params=params).fit(Xtr, ytr)
    with pytest.raises(ValueError, match="openfhe"):
        m.compile(Xtr)


# ----------------------------------------------------------------------------- modulus chain, memory guard
def test_modulus_chain_is_exact_and_secure():
    from ckksml.ckks.libraries._rns import max_modulus_bits, modulus_bits, modulus_chain

    q, p, scales = modulus_chain(1 << 14, 10, 40, 60, (61, 61))
    assert len(q) == 11 and len(p) == 2 and len(set(q + p)) == 13
    assert all(x % (2 << 14) == 1 for x in q[1:] + p)                  # NTT-friendly data and special primes
    assert max(abs(np.log2(s) - 40) for s in scales) < 1e-4
    for level in range(1, 11):                                          # Delta_{l-1} = Delta_l^2 / q_l
        assert abs(scales[level - 1] - scales[level] ** 2 / q[level]) / scales[level - 1] < 1e-12
    assert max_modulus_bits(1 << 15, "128_classic") == 881
    assert max_modulus_bits(1 << 17, "256_classic") == 1866
    assert max_modulus_bits(1 << 15, "none") is None
    assert modulus_bits(q + p) > 11 * 40


def test_key_memory_guard(monkeypatch):
    from ckksml.common import memory

    monkeypatch.setattr(memory, "physical_memory_bytes", lambda: 8 << 30)
    memory.check_key_memory(4 << 30, "keys")                            # 4 GiB of 8: allowed
    memory.check_key_memory(None, "keys")                               # unknown size: allowed
    with pytest.raises(MemoryError, match="12.0 GiB"):
        memory.check_key_memory(12 << 30, "keys")
    monkeypatch.setenv("CKKSML_SKIP_MEMORY_CHECK", "1")
    memory.check_key_memory(12 << 30, "keys")
    monkeypatch.setattr(memory, "physical_memory_bytes", lambda: None)
    monkeypatch.delenv("CKKSML_SKIP_MEMORY_CHECK")
    memory.check_key_memory(12 << 30, "keys")                           # memory unknown: allowed


# ----------------------------------------------------------------------------- Lattigo
HAS_LATTIGO = "lattigo" in INSTALLED
needs_lattigo = pytest.mark.skipif(not HAS_LATTIGO, reason="any-lattigo is not installed")


@needs_lattigo
def test_lattigo_key_switching_layout():
    from ckksml.ckks.libraries._rns import max_modulus_bits, modulus_bits, modulus_chain
    from ckksml.ckks.libraries.lattigo import SPECIAL_PRIME_BITS

    lib = get_library("lattigo")
    for depth in (2, 10, 24, 40):
        n, n_special = lib.layout(CKKSParams(backend="lattigo"), depth, 40)
        q, p, _ = modulus_chain(n, depth, 40, 60, (SPECIAL_PRIME_BITS,) * n_special)
        assert modulus_bits(q + p) <= max_modulus_bits(n, "128_classic")
        smaller = lib.layout(CKKSParams.insecure_test(ring_dim=n // 2, backend="lattigo"), depth, 40)
        assert smaller is not None                                       # the ring, not the code, sets the limit
    # shallow programs: the smallest ring and one digit
    assert lib.layout(CKKSParams(backend="lattigo"), 2, 40) == (1 << 13, 1)
    # depth 40: N = 2^16 would need 41 digits (a 1.8 GB key); N = 2^17 with 2 digits has 7 times fewer coefficients
    assert lib.layout(CKKSParams(backend="lattigo"), 40, 40) == (1 << 17, 21)
    # a fixed number of digits gives ceil((L + 1) / dnum) special primes
    _, n_special = lib.layout(CKKSParams(backend="lattigo", num_large_digits=2), 9, 40)
    assert n_special == 5
    assert lib.ring_dim(CKKSParams(backend="lattigo"), 400, 40) is None


@needs_lattigo
def test_lattigo_refuses_what_it_does_not_support(binary_data):
    Xtr, _, ytr, _ = binary_data
    for bad in ({"scaling_technique": "FIXEDAUTO"}, {"key_switch_technique": "BV"}, {"batch_size": 24}):
        m = cs.LogisticRegression(ckks_params=dict(_params("lattigo"), **bad)).fit(Xtr, ytr)
        with pytest.raises(ValueError, match="lattigo backend does not support"):
            m.compile(Xtr)


@needs_lattigo
def test_lattigo_frees_its_objects(binary_data):
    import gc

    from ckksml.ckks.libraries.lattigo import _native

    Xtr, Xte, ytr, _ = binary_data
    lib = _native()
    gc.collect()
    before = lib.ckl_count()
    m = cs.LogisticRegression(ckks_params=_params("lattigo")).fit(Xtr, ytr).compile(Xtr)
    m.predict_proba(Xte[:4], fhe="execute")
    m.predict_proba(Xte[:4], fhe="execute")
    del m
    gc.collect()
    assert lib.ckl_count() == before


def test_plaintext_cache_is_bounded_in_bytes():
    from ckksml.ckks.libraries._cache import PlaintextCache

    cache = PlaintextCache(max_bytes=100)
    a, b, c = np.zeros(1), np.zeros(1), np.zeros(1)
    cache.put(("a",), "pa", 40, a)
    cache.put(("b",), "pb", 40, b)
    assert cache.get(("a",), a) == "pa"                                 # a is now the most recently used
    cache.put(("c",), "pc", 40, c)                                      # evicts b, the least recently used
    assert cache.get(("b",), b) is None and cache.get(("a",), a) == "pa" and cache.get(("c",), c) == "pc"
    assert cache.nbytes == 80 and len(cache) == 2
    assert cache.get(("a",), np.zeros(1)) is None                       # same key, another array: no hit
    cache.put(("big",), "pbig", 200)                                    # larger than the bound: not kept
    assert cache.get(("big",)) is None and cache.nbytes == 80
    cache.put(("a",), "pa2", 10, a)                                     # replacing an entry updates the size
    assert cache.nbytes == 50 and cache.get(("a",), a) == "pa2"


@needs_lattigo
def test_lattigo_reports_errors_of_background_operations():
    from ckksml.ckks.libraries.lattigo import LattigoContext, LattigoLibrary, _call, _native

    lib = _native()
    ctx = LattigoContext(LattigoLibrary(), 1 << 12, 2, 40, 60, 1, "none", 8)
    ctx.keygen([])
    ct = ctx.encrypt(np.arange(8.0))
    low = ctx.wrap(_call(lib.ckl_drop_level, ctx.h, ct.h, 2), 0)
    bad = ctx.wrap(_call(lib.ckl_rescale, ctx.h, low.h, 1.0), 0)     # returns at once; fails in the background
    later = ctx.wrap(_call(lib.ckl_neg, ctx.h, bad.h), 0)             # an operation on the failed result
    for c in (bad, later):
        with pytest.raises(RuntimeError, match="no level left"):
            ctx.decrypt(c)
    np.testing.assert_allclose(ctx.decrypt(ct), np.arange(8.0), atol=1e-6)


@needs_lattigo
def test_lattigo_thread_count():
    lib = get_library("lattigo")
    before = lib.current_threads()
    try:
        lib.set_threads(3)
        assert lib.current_threads() == 3
        lib.set_threads(None)
        assert lib.current_threads() >= 1
    finally:
        lib.set_threads(before)


def test_fhe_plan_compares_the_installed_backends(binary_data):
    Xtr, _, ytr, _ = binary_data
    m = cs.LogisticRegression(ckks_params=FAST).fit(Xtr, ytr).compile(Xtr)
    plan = m.fhe_plan()
    library = m.fhe_circuit_.context.library.name
    assert [r["backend"] for r in plan] == list(dict.fromkeys((*PREFERENCE, library)))
    used = plan[library]
    assert used["used"] and used["fits"] and used["ring_dim"] == m.fhe_circuit_.context.ring_dim
    for row in plan:
        assert row["installed"] == (row["backend"] in available_backends())
        if row["fits"]:
            assert row["depth"] >= 1 and row["slots"] == row["ring_dim"] // 2
    text = repr(plan)
    assert "(used)" in text and "backend" in text.splitlines()[0]
    assert not hasattr(m.fhe_circuit_.context.lib, "secret_key") or not m.fhe_circuit_.context.lib.has_keys


@pytest.mark.skipif(not HAS_SEAL, reason="needs seal-python or any-seal")
def test_fhe_plan_explains_a_backend_that_cannot_run_the_model(binary_data):
    deep = [b for b in ("openfhe", "lattigo") if b in available_backends()]
    if not deep:
        pytest.skip("needs a backend with rings larger than SEAL's")
    Xtr, _, ytr, _ = binary_data
    m = cs.LogisticRegression(ckks_params={**FAST, "multiplicative_depth": 40, "backend": deep[0]})
    m.fit(Xtr, ytr).compile(Xtr)
    row = m.fhe_plan()["seal"]
    assert row["fits"] is False and "seal" in row["reason"].lower()
    assert "seal: " in repr(m.fhe_plan())


@needs_lattigo
def test_lattigo_buffer_copy():
    """The copy out of the bridge (no 32-bit size, so evaluation keys above 2 GiB come out whole)."""
    import ctypes

    from ckksml.ckks.libraries import lattigo

    data = (ctypes.c_ubyte * 16)(*range(16))
    assert lattigo._copy_bytes(ctypes.cast(data, lattigo._PU8), 16) == bytes(range(16))
    assert lattigo._copy_bytes(lattigo._PU8(), 0) == b""


@needs_lattigo
def test_lattigo_key_sizes_match_the_serialized_keys(binary_data):
    Xtr, _, ytr, _ = binary_data
    m = cs.LogisticRegression(ckks_params={**FAST, "backend": "lattigo"}).fit(Xtr, ytr).compile(Xtr)
    m.keygen()
    lib = m.fhe_circuit_.context.lib
    sizes, blobs = lib.key_sizes(), lib.save_evaluation_keys()
    assert sizes["relin_key_bytes"] == len(blobs[0])
    assert sizes.get("rotation_keys_bytes", 0) == (len(blobs[1]) if len(blobs) > 1 else 0)
    assert sizes["public_key_bytes"] == len(lib.save_public_key())


@needs_lattigo
def test_lattigo_refuses_malformed_data():
    """What a client or a party sends is checked before Lattigo reads it: a short coefficient row would make its
    arithmetic run past the end of a buffer, and a size header larger than the data would allocate it anyway."""
    import struct

    from ckksml.ckks.libraries.lattigo import LattigoContext, LattigoLibrary, pack_messages

    n = 1 << 12
    ctx = LattigoContext(LattigoLibrary(), n, 2, 40, 60, 1, "none", 8)
    ctx.keygen([1])
    data = ctx.save_ciphertext(ctx.encrypt(np.arange(8.0)))
    np.testing.assert_allclose(ctx.decrypt(ctx.load_ciphertext(data))[:8], np.arange(8.0), atol=1e-6)

    row = data.index(struct.pack("<Q", n))                              # the length of the first coefficient row
    short = data[:row] + struct.pack("<Q", n - 1) + data[row + 8: row + 8 + (n - 1) * 8] + data[row + 8 + n * 8:]
    huge = data[:row] + struct.pack("<Q", 1 << 40) + data[row + 8:]
    for bad, match in ((short, "coefficient row of 4095"), (huge, "exceeds"), (data + b"\0", "trailing"),
                       (data[:-8], "malformed"), (b"", "malformed")):
        with pytest.raises(RuntimeError, match=match):
            ctx.load_ciphertext(bad)

    pk = ctx.save_public_key()
    row = pk.index(struct.pack("<Q", n))
    with pytest.raises(RuntimeError, match="exceeds"):
        ctx.load_keys(pk[:row] + struct.pack("<Q", 1 << 40) + pk[row + 8:], ctx.save_secret_key())
    evk = ctx.save_evaluation_keys()
    for i, blob in enumerate(evk):
        row = blob.index(struct.pack("<Q", n))
        bad = list(evk)
        bad[i] = blob[:row] + struct.pack("<Q", n - 1) + blob[row + 8: row + 8 + (n - 1) * 8] + blob[row + 8 + n * 8:]
        with pytest.raises(RuntimeError, match="coefficient row of 4095"):
            ctx.load_evaluation_keys(bad)
    with pytest.raises(RuntimeError, match="more parts than bytes"):
        ctx.mp_server_round1(bytes(32), [], [b"\xff\xff\xff\xff", b"\xff\xff\xff\xff"])
    with pytest.raises(RuntimeError, match="malformed|exceeds"):
        ctx.mp_server_round1(bytes(32), [], [pack_messages([b"\x01" * 24] * 3)] * 2)


@needs_lattigo
def test_lattigo_errors_keep_their_own_message():
    """Calls that fail on several threads at once each report their own error."""
    from concurrent.futures import ThreadPoolExecutor

    from ckksml.ckks.libraries.lattigo import LattigoContext, LattigoLibrary

    ctx = LattigoContext(LattigoLibrary(), 1 << 12, 2, 40, 60, 1, "none", 8)

    def load(i):
        try:
            ctx.load_ciphertext(b"x" * i)
        except RuntimeError as exc:
            return str(exc)

    with ThreadPoolExecutor(8) as pool:
        messages = list(pool.map(load, range(1, 200)))
    assert all(m and m.startswith("Lattigo: malformed") for m in messages)


@pytest.mark.parametrize("name", ["lattigo", "ckksml-engine"])
def test_the_number_of_threads_can_be_set_inside_python(name):
    if name not in available_backends():
        pytest.skip(f"{name} is not installed")
    code = ("import os; os.environ['CKKSML_NUM_THREADS'] = '1'; from ckksml.ckks import get_library; "
            f"library = get_library('{name}'); print(library.current_threads())")
    clean = {key: value for key, value in os.environ.items() if key != "CKKSML_NUM_THREADS"}
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=clean)
    assert run.stdout.split() == ["1"], run.stderr
