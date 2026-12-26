"""NeuralNetClassifier / NeuralNetRegressor.from_sklearn_model on networks fitted with skorch: modules traced
with torch.fx (Sequential or custom forward), BatchNorm folding, no-op layers, functional activations,
output heads, unsupported graphs and deployment."""

import copy

import numpy as np
import pytest
from conftest import FAST, SEAL_DEFAULT

from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer

torch = pytest.importorskip("torch")  # no wheels for Intel Macs
skorch = pytest.importorskip("skorch")

import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from ckksml.torch import NeuralNetClassifier, NeuralNetRegressor, Poly2, Square  # noqa: E402


def _agree(a, b):
    return float(np.mean(np.asarray(a) == np.asarray(b)))


def _train(module, X, y, epochs=60, loss=None, seed=0):
    """Short full-batch training (classification by default) so the weights are not random."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(module.parameters(), lr=0.02)
    xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y)
    loss = loss or nn.CrossEntropyLoss()
    module.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss(module(xt), yt).backward()
        opt.step()
    return module.eval()


def _skorch(module, regression=False):
    """A skorch net holding an already trained module (what a user has after skorch's fit)."""
    net = (skorch.NeuralNetRegressor if regression else skorch.NeuralNetClassifier)(
        module, train_split=None, verbose=0).initialize()
    net.module_ = module
    return net


def _wrap(module, X, regression=False, **ckks):
    est = NeuralNetRegressor if regression else NeuralNetClassifier
    return est.from_sklearn_model(_skorch(module, regression), X, ckks_params=FAST, **ckks)


def _torch64(module, X):
    """Reference: the module in float64, eval mode."""
    m = copy.deepcopy(module).double().eval()
    with torch.no_grad():
        return m(torch.as_tensor(X, dtype=torch.float64)).numpy()


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _randomize_bn(module, seed=0):
    """Non-trivial running statistics and affine parameters for every BatchNorm1d."""
    g = torch.Generator().manual_seed(seed)
    for m in module.modules():
        if isinstance(m, nn.BatchNorm1d):
            n = m.num_features
            m.running_mean.copy_(torch.randn(n, generator=g))
            m.running_var.copy_(torch.rand(n, generator=g) + 0.5)
            if m.affine:
                m.weight.data.copy_(torch.randn(n, generator=g))
                m.bias.data.copy_(torch.randn(n, generator=g))
    return module


# ----------------------------------------------------------------------------- Sequential + execute
def test_sequential_relu_simulate_and_execute(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    torch.manual_seed(0)
    net = _train(nn.Sequential(nn.Linear(30, 8), nn.ReLU(), nn.Linear(8, 2)), Xtr, ytr)
    model = _wrap(net, Xtr)
    ref = _torch64(net, Xte)
    np.testing.assert_allclose(model.decision_function(Xte), ref, atol=1e-10)
    Xc = model.program_.preprocess(Xte)                      # simulate / execute clip to the inputset box
    sim = np.asarray(model.decision_function(Xte, fhe="simulate")).reshape(len(Xte), -1)
    assert np.abs(sim - _torch64(net, Xc)).max() < 0.05 * np.abs(ref).max()
    assert _agree(model.predict(Xte, fhe="simulate"), ref.argmax(1)) >= 0.97
    exe = np.asarray(model.decision_function(Xte[:10], fhe="execute")).reshape(10, -1)
    assert np.abs(exe - sim[:10]).max() < 1e-3
    d = model.fhe_circuit_.describe()
    assert d["model"] == "mlp" and d["hidden_neurons"] == [8]


def test_neuron_packing(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    torch.manual_seed(0)
    net = _train(nn.Sequential(nn.Linear(30, 6), nn.Tanh(), nn.Linear(6, 2)), Xtr, ytr)
    feat = _wrap(net, Xtr)
    packed = _wrap(net, Xtr, packing="neuron")
    assert packed.fhe_circuit_.describe()["model"] == "mlp:neuron-packed"
    np.testing.assert_allclose(packed.decision_function(Xte, fhe="simulate"),
                               feat.decision_function(Xte, fhe="simulate"), atol=0.02)


# ----------------------------------------------------------------------------- folding
def test_batchnorm_folding_is_exact(binary_data):
    Xtr, Xte, _, _ = binary_data
    torch.manual_seed(1)
    net = _randomize_bn(nn.Sequential(nn.BatchNorm1d(30), nn.Linear(30, 8), nn.BatchNorm1d(8), nn.Tanh(),
                                      nn.Linear(8, 6), nn.BatchNorm1d(6, affine=False), nn.Linear(6, 2)))
    model = _wrap(net.eval(), Xtr)
    layers = model.sklearn_model_.layers()
    assert [W.shape for W, _, _ in layers] == [(8, 30), (2, 8)]       # BatchNorms and Linear(8,6)+Linear(6,2) folded
    np.testing.assert_allclose(model.decision_function(Xte), _torch64(net, Xte), atol=1e-10)


def test_batchnorm_folding_through_fhe_is_exact(binary_data):
    """With a polynomial activation the program has no approximation: simulate == torch on the inputset."""
    Xtr, _, _, _ = binary_data
    torch.manual_seed(2)
    net = _randomize_bn(nn.Sequential(nn.Linear(30, 6), nn.BatchNorm1d(6), Square(), nn.Linear(6, 4),
                                      nn.BatchNorm1d(4), Poly2(0.1, 0.5, 0.2), nn.Linear(4, 2)))
    for p in net.parameters():
        p.data.mul_(0.3)
    model = _wrap(net.eval(), Xtr)
    assert model.fhe_circuit_.describe()["program_depth"] == 5      # 2 levels per hidden layer + output
    np.testing.assert_allclose(model.decision_function(Xtr, fhe="simulate"), _torch64(net, Xtr),
                               rtol=1e-6, atol=1e-6)


def test_consecutive_linears_are_merged(regression_data):
    Xtr, Xte, _, _ = regression_data
    torch.manual_seed(3)
    net = nn.Sequential(nn.Linear(10, 7), nn.Linear(7, 5), nn.Identity(), nn.Linear(5, 1))
    model = _wrap(net, Xtr, regression=True)
    assert len(model.sklearn_model_.layers()) == 1
    assert model.fhe_circuit_.describe()["program_depth"] == 1
    np.testing.assert_allclose(np.ravel(model.predict(Xte, fhe="simulate")),
                               _torch64(net, model.program_.preprocess(Xte)).ravel(), atol=1e-6)


# ----------------------------------------------------------------------------- no-op layers
class _DropoutNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.drop, self.fc2 = nn.Linear(30, 6), nn.Dropout(0.9), nn.Linear(6, 2)
        self.flat = nn.Flatten()

    def forward(self, x):
        x = F.dropout(self.flat(x), p=0.5, training=self.training)
        return self.fc2(self.drop(torch.relu(self.fc1(torch.flatten(x, 1)))))


def test_dropout_and_flatten_are_ignored(binary_data):
    Xtr, Xte, _, _ = binary_data
    torch.manual_seed(4)
    net = _DropoutNet().train()                      # traced in eval mode; the user's module is untouched
    model = _wrap(net, Xtr)
    assert net.training
    assert len(model.sklearn_model_.layers()) == 2
    np.testing.assert_allclose(model.decision_function(Xte), _torch64(net, Xte), atol=1e-10)


def test_dropout_in_training_mode_is_rejected(binary_data):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(30, 2)

        def forward(self, x):
            return self.fc(F.dropout(x, 0.5))       # training=True even in eval mode

    with pytest.raises(NotImplementedError, match="dropout"):
        _wrap(Net(), binary_data[0])


# ----------------------------------------------------------------------------- custom forward / functional
class _FunctionalNet(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.act = act
        self.w1 = nn.Parameter(torch.randn(6, 13) * 0.3)
        self.b1 = nn.Parameter(torch.zeros(6))
        self.fc2 = nn.Linear(6, 3)

    def forward(self, x):
        return self.fc2(self.act(F.linear(x, self.w1, self.b1)))


@pytest.mark.parametrize("act", [
    F.relu, torch.relu, torch.sigmoid, torch.tanh, F.silu, lambda x: x.relu(), lambda x: x.tanh(),
    lambda x: F.leaky_relu(x, 0.1), lambda x: F.gelu(x, approximate="tanh"), lambda x: F.elu(x, alpha=0.5),
], ids=["F.relu", "torch.relu", "torch.sigmoid", "torch.tanh", "F.silu", "x.relu", "x.tanh", "F.leaky_relu",
        "F.gelu-tanh", "F.elu"])
def test_functional_activations(act, multiclass_data):
    Xtr, Xte, ytr, _ = multiclass_data
    torch.manual_seed(5)
    net = _train(_FunctionalNet(act), Xtr, ytr, epochs=40)
    model = _wrap(net, Xtr)
    ref = _torch64(net, Xte)
    np.testing.assert_allclose(model.decision_function(Xte), ref, atol=1e-10)
    sim = model.decision_function(Xte, fhe="simulate")
    assert np.abs(sim - _torch64(net, model.program_.preprocess(Xte))).max() < 0.05 * np.abs(ref).max()
    assert _agree(sim.argmax(1), ref.argmax(1)) >= 0.95


def test_leading_and_trailing_activations(regression_data):
    """An activation with no Linear before / after it gets an identity layer; it is computed in FHE."""
    Xtr, Xte, _, _ = regression_data
    torch.manual_seed(6)
    net = nn.Sequential(nn.Tanh(), nn.Linear(10, 4), nn.ReLU(), nn.Linear(4, 3), nn.Tanh())
    model = _wrap(net, Xtr, regression=True)
    shapes = [W.shape for W, _, _ in model.sklearn_model_.layers()]
    assert shapes == [(10, 10), (4, 10), (3, 4), (3, 3)]
    ref = _torch64(net, model.program_.preprocess(Xte))
    np.testing.assert_allclose(model.predict(Xte, fhe="simulate"), ref, atol=0.03)


# ----------------------------------------------------------------------------- classification heads
@pytest.mark.parametrize("final", [nn.Softmax(dim=1), nn.LogSoftmax(dim=-1), lambda z: F.softmax(z, dim=1)],
                         ids=["Softmax", "LogSoftmax", "F.softmax"])
def test_final_normalization_applied_by_client(final, multiclass_data):
    Xtr, Xte, _, _ = multiclass_data
    torch.manual_seed(7)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(13, 6), Poly2(), nn.Linear(6, 3))
            self.final = final

        def forward(self, x):
            return self.final(self.body(x))

    net = Net().eval()
    model = _wrap(net, Xtr)
    assert model.sklearn_model_.norm_ in ("softmax", "log_softmax")
    np.testing.assert_allclose(model.predict_proba(Xte), _softmax(_torch64(net.body, Xte)), atol=1e-10)
    np.testing.assert_allclose(model.predict_proba(Xtr, fhe="simulate"), _softmax(_torch64(net.body, Xtr)),
                               atol=1e-5)


def test_binary_sigmoid_output(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    torch.manual_seed(8)
    net = _train(nn.Sequential(nn.Linear(30, 4), nn.ReLU(), nn.Linear(4, 1), nn.Sigmoid()), Xtr,
                 ytr.reshape(-1, 1).astype(np.float32), loss=nn.BCELoss())
    model = _wrap(net, Xtr)
    assert model.sklearn_model_.norm_ == "sigmoid" and len(model.sklearn_model_.layers()) == 2
    ref = _torch64(net, Xte)[:, 0]
    p = model.predict_proba(Xte, fhe="simulate")
    assert p.shape == (len(Xte), 2) and np.abs(p[:, 1] - ref).max() < 0.05
    proba = _wrap(net, Xtr, fhe_output="proba")
    p = proba.predict_proba(Xte, fhe="simulate")
    assert p.shape == (len(Xte), 2) and np.abs(p[:, 1] - ref).max() < 0.05


@pytest.mark.parametrize("output", ["proba", "label"])
def test_encrypted_heads(output, multiclass_data):
    if output == "label" and SEAL_DEFAULT:
        pytest.skip("deeper than the SEAL backend allows")
    Xtr, Xte, ytr, _ = multiclass_data
    torch.manual_seed(9)
    net = _train(nn.Sequential(nn.Linear(13, 6), Poly2(), nn.Linear(6, 3)), Xtr, ytr, epochs=25)
    model = _wrap(net, Xtr, fhe_output=output)
    Xc = model.program_.preprocess(Xte)                       # the same clipped inputs, in the clear
    if output == "proba":
        sim = model.predict_proba(Xte, fhe="simulate")
        assert sim.shape == (len(Xte), 3) and np.abs(sim - model.predict_proba(Xc)).max() < 1e-3
    else:
        sim = model.predict(Xte, fhe="simulate")
        assert sim.shape == (len(Xte),) and _agree(sim, model.predict(Xc)) >= 0.95
        assert _agree(model.predict(Xte[:10], fhe="execute"), sim[:10]) == 1.0


# ----------------------------------------------------------------------------- unsupported graphs
class _Skip(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(30, 30)

    def forward(self, x):
        return x + self.fc(x)


class _Reshape(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(30, 4)

    def forward(self, x):
        return self.fc(x).view(-1, 2, 2)


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(30, 2, batch_first=True)

    def forward(self, x):
        return self.attn(x, x, x)[0]


class _TwoInputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(30, 2)

    def forward(self, x, y):
        return self.fc(x) * y


@pytest.mark.parametrize("make, match", [
    (_Skip, "skip connection"),
    (_Reshape, "view"),
    (_Attention, "MultiheadAttention"),
    (_TwoInputs, "one input"),
    (lambda: nn.Sequential(nn.Linear(30, 4), nn.LayerNorm(4)), "LayerNorm"),
    (lambda: nn.Sequential(nn.Conv1d(1, 2, 3)), "Conv1d"),
    (lambda: nn.Sequential(nn.Linear(30, 4), nn.BatchNorm1d(4, track_running_stats=False)), "running statistics"),
    (lambda: nn.Sequential(nn.Linear(30, 4), nn.Hardtanh()), "Hardtanh"),
    (lambda: nn.Sequential(nn.Linear(30, 4), nn.Softmax(dim=1), nn.Linear(4, 2)), "last operation"),
], ids=["skip", "reshape", "attention", "two-inputs", "layernorm", "conv", "bn-batch-stats", "hardtanh",
        "softmax-not-last"])
def test_unsupported_graphs_raise(make, match, binary_data):
    with pytest.raises(NotImplementedError, match=match):
        _wrap(make(), binary_data[0])


def test_arguments(binary_data):
    Xtr = binary_data[0]
    net = nn.Sequential(nn.Linear(30, 4), nn.ReLU(), nn.Linear(4, 2))
    with pytest.raises(TypeError, match="skorch"):
        NeuralNetClassifier.from_sklearn_model(net, Xtr, ckks_params=FAST)    # a bare module is not an estimator
    with pytest.raises(TypeError, match="bogus"):
        _wrap(net, Xtr, bogus=1)
    with pytest.raises(ValueError, match="features"):
        _wrap(nn.Sequential(nn.Linear(5, 2)), Xtr)
    with pytest.raises(ValueError, match="packing"):
        _wrap(net, Xtr, packing="rows")


# ----------------------------------------------------------------------------- deployment
def test_deployment_roundtrip(multiclass_data, tmp_path):
    Xtr, Xte, ytr, _ = multiclass_data
    torch.manual_seed(10)
    net = _train(nn.Sequential(nn.Linear(13, 5), nn.Tanh(), nn.Linear(5, 3), nn.Softmax(dim=1)), Xtr, ytr,
                 loss=lambda p, y: F.nll_loss(torch.log(p), y))
    model = _wrap(net, Xtr)
    FHEModelDev(tmp_path / "dep", model).save()
    client = FHEModelClient(tmp_path / "dep", key_dir=tmp_path / "keys")
    server = FHEModelServer(tmp_path / "dep")
    out = server.run(client.encrypt_serialize(Xte[:8]), client.get_serialized_evaluation_keys())
    np.testing.assert_allclose(client.predict_proba(out), model.predict_proba(Xte[:8], fhe="simulate"), atol=1e-3)
    np.testing.assert_array_equal(client.predict(out), model.predict(Xte[:8], fhe="simulate"))
    assert client.program.hidden == []                                                 # no weights on the client


# ----------------------------------------------------------------------------- classes, skorch training
def test_explicit_classes(binary_data):
    Xtr, Xte, ytr, _ = binary_data
    torch.manual_seed(11)
    net = _train(nn.Sequential(nn.Linear(30, 6), nn.BatchNorm1d(6), nn.ReLU(), nn.Linear(6, 2)), Xtr, ytr)
    m = NeuralNetClassifier.from_sklearn_model(_skorch(net), Xtr, classes=["benign", "malignant"], ckks_params=FAST)
    ref = _torch64(net, Xte)
    np.testing.assert_array_equal(m.predict(Xte), np.array(["benign", "malignant"])[ref.argmax(1)])
    assert _agree(m.predict(Xte, fhe="simulate"), m.predict(Xte)) >= 0.97
    np.testing.assert_allclose(m.predict_proba(Xte), _softmax(ref), atol=1e-10)


def test_skorch_fit_then_wrap():
    from sklearn.datasets import load_iris
    from sklearn.preprocessing import StandardScaler

    X, y = load_iris(return_X_y=True)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    torch.manual_seed(12)
    module = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Dropout(0.1), nn.Linear(8, 3), nn.Softmax(dim=-1))
    net = skorch.NeuralNetClassifier(module, max_epochs=30, lr=0.1, train_split=None, verbose=0).fit(X, y)
    m = NeuralNetClassifier.from_sklearn_model(net, X, ckks_params=FAST)
    np.testing.assert_array_equal(m.predict(X), net.predict(X))
    np.testing.assert_allclose(m.predict_proba(X), net.predict_proba(X), atol=1e-5)
    assert _agree(m.predict(X, fhe="simulate"), net.predict(X)) >= 0.97

    reg = skorch.NeuralNetRegressor(nn.Sequential(nn.Linear(3, 6), nn.ReLU(), nn.Linear(6, 1)), max_epochs=20,
                                    lr=0.05, train_split=None, verbose=0).fit(X[:, :3], X[:, 3:])
    r = NeuralNetRegressor.from_sklearn_model(reg, X[:, :3], ckks_params=FAST)
    np.testing.assert_allclose(r.predict(X[:, :3]), reg.predict(X[:, :3]).ravel(), atol=1e-5)
    np.testing.assert_allclose(r.predict(X[:, :3], fhe="simulate"), r.predict(X[:, :3]), atol=0.05)
