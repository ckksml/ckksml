<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ckksml/ckksml/main/docs/images/banner-dark.svg">
    <img alt="ckksml" src="https://raw.githubusercontent.com/ckksml/ckksml/main/docs/images/banner-light.svg" width="640">
  </picture>
</p>

<p align="center">
  <a href="https://ckksml.org"><b>ckksml.org</b></a> &nbsp;·&nbsp;
  <a href="https://ckksml.org/guide.html">User guide</a> &nbsp;·&nbsp;
  <a href="https://ckksml.org/models/index.html">Models</a> &nbsp;·&nbsp;
  <a href="https://ckksml.org/demos.html">Live demos</a> &nbsp;·&nbsp;
  <a href="https://ckksml.org/benchmark.html">Benchmark</a>
</p>

<p align="center">
  <a href="https://github.com/ckksml/ckksml/actions/workflows/ci.yml?query=branch%3Amain"><img alt="CI" src="https://github.com/ckksml/ckksml/actions/workflows/ci.yml/badge.svg?branch=main&event=push"></a>
  <a href="https://pypi.org/project/ckksml/"><img alt="PyPI" src="https://img.shields.io/pypi/v/ckksml?label=PyPI"></a>
  <a href="#installation"><img alt="Python 3.12 | 3.13 | 3.14" src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue"></a>
  <a href="https://github.com/ckksml/ckksml/blob/main/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-blue"></a>
  <a href="https://colab.research.google.com/github/ckksml/ckksml/blob/main/examples/colab_quickstart.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

Encrypted inference for scikit-learn, XGBoost and PyTorch models with the CKKS homomorphic encryption scheme.

ckksml evaluates trained models on encrypted data. The client encrypts its samples, the server computes the
predictions on the ciphertexts, and only the client can decrypt the result. The cryptography comes from
[OpenFHE](https://github.com/openfheorg/openfhe-development), [Lattigo](https://github.com/tuneinsight/lattigo)
or [Microsoft SEAL](https://github.com/microsoft/SEAL), with the same compiled model on each.

Every ckksml model is a scikit-learn estimator with the class name and the parameters of the model it wraps.
Encryption adds a `compile` step and an `fhe` argument to the prediction methods, and ckksml chooses the
encryption parameters, the multiplicative depth and the polynomial approximations itself.

CKKS packs thousands of values into one ciphertext, so one encrypted evaluation processes a whole batch of
samples at about the cost of one. ckksml is built around that property. On the Lattigo backend, models deeper than
any ring allows run with bootstrapping, and several data owners who share a key can send their samples in one
request.

## Try it in Colab

<a href="https://colab.research.google.com/github/ckksml/ckksml/blob/main/examples/colab_quickstart.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>

The [Colab notebook](examples/colab_quickstart.ipynb) runs a complete example in the browser, with nothing to
install on your computer. It trains a scikit-learn pipeline, compiles it, generates the keys, encrypts the data
on the client side, computes the predictions on the server side over the ciphertexts, and decrypts them. It takes
about two minutes on the free CPU runtime.

## Example

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from ckksml.sklearn import LogisticRegression      # instead of sklearn.linear_model

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)                         # training in the clear
model.compile(X_train)                              # calibration and CKKS parameters

y_pred = model.predict(X_test, fhe="execute")       # encrypt, compute on ciphertexts, decrypt
print((y_pred == model.predict(X_test)).mean())     # agreement with the model in the clear
```

| `fhe=` | What runs |
|---|---|
| `"disable"` | the original model on clear data |
| `"simulate"` | the encrypted program on clear data, with the same polynomial approximations and no noise |
| `"execute"` | the encrypted program on CKKS ciphertexts |

`compile(X)` records the range of every feature in `X`. Each polynomial approximation is valid only inside that
range, so the client clips its inputs to it before encryption and reports every clipped sample with a
`CKKSInputRangeWarning`. Compile with data that covers the inputs you expect. Linear models in their default mode
and affine or polynomial transformers approximate nothing and accept inputs up to one range width outside it
without clipping. Trees are not affected, since a value beyond the range takes the same branches as the end of
the range.

A compiled model can be saved with `joblib` or `pickle` like any scikit-learn model. The OpenFHE keys are not
saved: new ones are generated at the first encrypted prediction after loading.

More in [`examples/`](https://github.com/ckksml/ckksml/tree/main/examples): the Colab notebook, a client-server
deployment and a model whose calibration range is computed with differential privacy.

## Installation

With Python 3.12 or later, in a virtual environment:

```bash
python3 -m venv .venv && source .venv/bin/activate    # on Ubuntu, first: sudo apt install python3-venv
pip install ckksml
pip install "ckksml[xgboost,torch]"                   # with XGBoost and PyTorch
```

pip installs ckksml with a CKKS library wherever PyPI has a build of one for the system: OpenFHE on Linux x86-64
with Python 3.12 or 3.13, and Microsoft SEAL on Windows, on macOS with Apple silicon and on Linux x86-64 with
Python 3.14. SEAL is limited to rings of 2^15, about 20 levels: k-NN and the label output of the larger tree
ensembles need more, and for them the table gives another backend (see [CKKS backends](#ckks-backends)).

### Platforms

| System | `pip install ckksml` brings | All models |
|---|---|---|
| Linux x86-64, Python 3.12 or 3.13, Ubuntu 24.04 or later | OpenFHE | yes |
| Ubuntu 22.04, Python 3.12 | OpenFHE, with `pip install "openfhe==1.6.1.0.22.4" ckksml` | yes |
| Linux x86-64, Python 3.14 | SEAL | with Lattigo, or the Docker image |
| Windows 10 and 11 | SEAL | with Lattigo, or OpenFHE in WSL 2 or the Docker image |
| macOS with Apple silicon | SEAL (not yet tested in CI) | with Lattigo, or the Docker image |
| macOS with Intel, Linux ARM64 | no CKKS library: `fhe="simulate"` only | with Lattigo, or the Docker image |

PyPI's `openfhe` builds are labelled as installable anywhere, so pip cannot pick the Ubuntu 22.04 build by itself:
name it in the command, as in the table. Where pip brings no CKKS library, models still compile and run with
`fhe="simulate"`, which computes the encrypted program on unencrypted vectors; `compile` warns, and encrypted
execution says what to install. `python -m ckksml` prints the system, the package versions and the CKKS backends that load, which is
also what a bug report needs.

The CI tests OpenFHE on Ubuntu 24.04 with Python 3.12 and 3.13, SEAL on Ubuntu 24.04 with Python 3.14 and on
Windows, and Lattigo on Ubuntu 24.04 and Windows. macOS is not tested yet.

### Google Colab

In a Colab notebook:

```python
!pip install --upgrade ckksml sklearn-compat
```

Colab runs Python 3.13 on a system where the Ubuntu 24.04 build works. It comes with `sklearn-compat`, a helper
of `imbalanced-learn` whose preinstalled version refuses the latest scikit-learn; upgrading it in the same command
avoids the conflict. The session does not need a restart. The [Colab notebook](examples/colab_quickstart.ipynb)
uses this command.

### Docker

```bash
docker run --rm -it -v "$PWD:/work" ghcr.io/ckksml/ckksml python my_script.py
```

The image holds ckksml with XGBoost and PyTorch, for x86-64 and ARM64. On ARM64, OpenFHE is compiled from
source, since PyPI has no package for it. To build the image yourself, which on ARM64 takes a few minutes:

```bash
docker build -t ckksml https://github.com/ckksml/ckksml.git
```

### Versions

Supported versions are numpy 2.3 or later, scikit-learn 1.7 or later, XGBoost 3.0 or later, PyTorch 2.6 or later
and skorch 1.1 or later: the releases of the last two years, as in
[SPEC 0](https://scientific-python.org/specs/spec-0000/). The CI tests the oldest of these and the latest releases
every week.

### CKKS backends

ckksml runs the same compiled program on three CKKS libraries:

| Backend | Package | Platforms | Notes |
|---|---|---|---|
| `openfhe` | `openfhe`, brought by `pip install ckksml` on Linux x86-64 with Python 3.12 or 3.13 | Linux x86-64 (PyPI), any system with Docker | All models; rings up to 2^17 |
| `lattigo` | `ckksml-lattigo`, built from source with Go for now | Linux and Windows (macOS not yet tested) | All models; rings up to 2^17; parallel on all cores |
| `seal` | `seal-python`, brought by `pip install ckksml` on Windows, macOS with Apple silicon and Linux x86-64 with Python 3.14; elsewhere `pip install "ckksml[seal]"` | Linux x86-64, macOS on Apple silicon, Windows | Rings up to 2^15 (about 20 levels of 40 bits), one thread |

ckksml uses the first installed backend, in the order above, that can run the model: on a machine with SEAL and
Lattigo, a logistic regression runs on SEAL and a k-NN, deeper than SEAL allows, on Lattigo. To choose one, pass it
in the parameters or set `CKKSML_BACKEND`; a backend chosen this way is never replaced by another:

```python
from ckksml import CKKSParams
from ckksml.sklearn import LogisticRegression

model = LogisticRegression(ckks_params=CKKSParams(backend="seal"))
```

`fhe_plan()` shows, for a compiled model and without generating keys, what each installed backend would need:

```python
>>> print(KNeighborsClassifier(n_neighbors=3).fit(X, y).compile(X).fhe_plan())
backend         fits  depth  ring  slots  rotations  keys
openfhe (used)  yes   56     2^17  65536  14         -
lattigo         yes   56     2^17  65536  14         8,640 MiB
seal            no
seal: No CKKS parameters satisfy depth=56 and values up to 141 (scale <= 49 bits) at security 128_classic with the seal backend
keys -: the library tells the size only once the keys exist (model.fhe_circuit_.key_sizes())
```

The program, its depth and its polynomial approximations are the same on every backend, so a model gives the
same simulated predictions whichever library executes it. SEAL's largest secure ring is 2^15: a model that needs
more levels runs on Lattigo or OpenFHE. A model deeper than every ring allows (a network with twelve hidden tanh
layers needs about 100 levels) runs on Lattigo with bootstrapping, which refreshes the ciphertexts during the computation:

```python
model = MLPClassifier(hidden_layer_sizes=(16,) * 12, activation="tanh").fit(X, y).compile(X)   # bootstraps on Lattigo
model.fhe_circuit_.describe()["bootstrapping"]   # levels between bootstraps, bootstraps per group of samples
```

`CKKSParams(bootstrapping=True)` bootstraps any model and `False` never; the default bootstraps only a model that no
ring can hold, since each bootstrap takes seconds. A
deployment records its backend, and the client and the server must use the same one.

The Lattigo backend comes from `native/lattigo`, a small C library over Lattigo written in Go. Until its wheels
are published, it is built from source with Go 1.26 and a C compiler (gcc or clang; on Windows, MinGW-w64):

```bash
pip install "ckksml-lattigo @ git+https://github.com/ckksml/ckksml#subdirectory=native/lattigo"
pip install ./native/lattigo                          # or from a clone of this repository
```

## Supported models

| Library | Module | Classes | Extra |
|---|---|---|---|
| scikit-learn | `ckksml.sklearn` | 161: every classifier and regressor of scikit-learn 1.7, the clustering, outlier, density and transformer estimators that predict or transform new data, and pipelines (159 with scikit-learn 1.10, which removed the two PassiveAggressive models) | none |
| XGBoost | `ckksml.xgboost` | `XGBClassifier`, `XGBRegressor`, `XGBRFClassifier`, `XGBRFRegressor`, `XGBRanker` | `ckksml[xgboost]` |
| PyTorch | `ckksml.torch` | `NeuralNetClassifier`, `NeuralNetRegressor` with the skorch interface, trained in `fit` or wrapped from a fitted skorch net, and the activations `Square` and `Poly2` | `ckksml[torch]` |

`ckksml.sklearn` imports neither XGBoost nor PyTorch. Estimators without a prediction for new data, such as
DBSCAN and t-SNE, do not apply, and those that run a solver or a neighbour search at prediction time, such as
NMF, Isomap and the local outlier factor, are not supported.

The argument `fhe_output` chooses how much of a model runs on encrypted data, for example the score, the
probabilities or the label of a classifier. The default stops where the rest of the prediction is a function of
values the client decrypts. The docstring of each module says what is encrypted for its models, and
[`DESIGN.md`](https://github.com/ckksml/ckksml/blob/main/DESIGN.md) explains how and why.

## Deployment

```python
from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer

FHEModelDev("deploy/", model).save()                 # model owner: deploy/server.zip, deploy/client.zip

client = FHEModelClient("deploy/", key_dir="keys/")   # client: the secret key stays in keys/
client.generate_private_and_evaluation_keys()
evaluation_keys = client.get_serialized_evaluation_keys()
request = client.encrypt_serialize(X)

response = FHEModelServer("deploy/").run(request, evaluation_keys)   # server: ciphertexts and public keys only

y_pred = client.predict(response)
```

The client archive holds the crypto context, the input range, the packing layout and the clear
post-processing, but no weights, thresholds or leaf values. Ciphertexts and keys travel in a length-prefixed
binary format, so neither side deserializes executable objects received from the other.

## Batching and performance

The cost of an encrypted request depends on how many ciphertexts it fills, not on how many samples it holds.
A request of one sample and a request of thousands cost about the same until a group of ciphertexts is full, so
the cost per sample falls by orders of magnitude as requests grow. Linear models answer in milliseconds,
while trees, ensembles and neural networks take seconds to minutes per request and suit batch scoring.

Compared with [Concrete ML](https://github.com/zama-ai/concrete-ml), which runs the same models in TFHE one
sample at a time, ckksml is slower on a single sample for most models and faster per sample on batches.
CKKS ciphertexts are large, however. A request to a tree model takes hundreds of megabytes, and evaluation
keys range from a few megabytes for linear models to hundreds of megabytes for trees, so the network can
outweigh the computation.

OpenFHE runs on one thread by default, which is the fastest choice below a ring dimension of 2^16. For larger
rings, set `CKKSML_NUM_THREADS` (or `OMP_NUM_THREADS`) before importing ckksml. The setting applies to OpenFHE
only: PyTorch and XGBoost keep their usual number of threads in the same process.

### Several data owners

On the Lattigo backend, several data owners (hospitals, banks) can send their samples in one encrypted request.
They hold shares of a single secret key, so neither one of them nor the server can decrypt on its own. The server
adds the requests into one batch, so the owners share the cost of the run, and each owner decrypts only its own
predictions:

```python
from ckksml.multiparty import MultipartyClient, MultipartyServer

model = LogisticRegression(ckks_params=CKKSParams(backend="lattigo", multiparty=True)).fit(X, y).compile(X)
FHEModelDev("deploy/", model).save()

server = MultipartyServer("deploy/", n_parties=3)
parties = [MultipartyClient("deploy/", party=i, n_parties=3) for i in range(3)]

answer = server.combine_key_shares([p.key_shares(server.setup()) for p in parties])         # keys: two rounds
server.combine_relinearization_shares([p.relinearization_share(answer) for p in parties])

batch = server.batch([len(X0), len(X1), len(X2)])                                           # one request
output = server.run([p.encrypt_serialize(Xi, batch) for p, Xi in zip(parties, (X0, X1, X2))])
results = server.combine_decryption_shares(output, [p.decryption_shares(output) for p in parties])
y0 = parties[0].predict(results[0])                                                         # party 0 only
```

Every owner takes part in each decryption, as the protocol needs. The server must not collude with an owner: an
allied server could have the owners decrypt another owner's data for its ally. The noise that hides each owner's
key share costs about three decimal places at the default 40-bit scale (`scaling_mod_size=50` keeps about six).

## Security model

- The server is honest but curious. It follows the protocol and learns nothing from the ciphertexts. ckksml
  does not verify the computation, so a malicious server could return a wrong result.
- The default parameters target 128-bit security under the HE standard. `security_level="none"` exists only for
  tests.
- Decrypted results must stay with the client, since CKKS decryptions returned to the server can leak the
  secret key.
- With several data owners (`ckksml.multiparty`), the server and the owners follow the protocol and the server
  does not collude with an owner. An owner alone learns only its own predictions and how many samples each owner
  sent; the server alone learns those counts and nothing else.
- The model is only partly protected against the client, which decrypts approximate values and could learn
  about the model from its queries, as with any prediction API.
- The input range is public to the client. By default it holds the minimum and maximum of each feature in the
  calibration data. `input_bounds` replaces them with bounds given in advance, quantiles
  (`ckksml.bounds.QuantileBounds`) or quantiles computed with differential privacy (`ckksml.bounds.DPBounds`).

[`SECURITY.md`](https://github.com/ckksml/ckksml/blob/main/SECURITY.md) gives the details and how to report a vulnerability.

## Limitations

- Training happens in the clear.
- Without bootstrapping, the depth of a model is limited by the largest ring dimension that fits in memory.
  Models with many comparisons, such as nearest neighbours, need ring dimensions of 2^16 or more and several
  gigabytes of keys. The Lattigo backend bootstraps models deeper than that (a network with many layers), at
  seconds per bootstrap and with gigabytes of bootstrapping keys; OpenFHE and SEAL do not bootstrap in ckksml.
- Inputs outside the calibration range are clipped, and their predictions can differ from the clear model.
- A ciphertext holds the samples of one client, since they share its key. Requests of different clients are
  merged only when the clients share a key through `ckksml.multiparty` (Lattigo backend).

## Contributing

Development setup, checks and releases are in [`CONTRIBUTING.md`](https://github.com/ckksml/ckksml/blob/main/CONTRIBUTING.md). Bugs and questions go to
the [issues](https://github.com/ckksml/ckksml/issues).

## Acknowledgements

ckksml is directly inspired by [Concrete ML](https://github.com/zama-ai/concrete-ml), developed by Zama, which
brought homomorphic encryption to data scientists through the interface they already use: scikit-learn
estimators, a `compile` step and an `fhe` argument to the prediction methods. ckksml follows that interface on
another scheme, CKKS. It contains no code from Concrete ML, which Zama distributes under its own license.

## Citation

If you use ckksml in your work, please cite it with the metadata in [`CITATION.cff`](https://github.com/ckksml/ckksml/blob/main/CITATION.cff), which GitHub
also offers as "Cite this repository".

## Author

<table>
  <tr>
    <td><img src="https://raw.githubusercontent.com/ckksml/ckksml/main/docs/images/author.png" alt="Bryan Kano" width="104" height="104"></td>
    <td>
      <b>Bryan Kano</b><br>
      M.Sc. in Computer Science (Cryptography), University of São Paulo (USP)<br>
      MBA in Artificial Intelligence, University of São Paulo (USP)<br>
      Specialization in Data Protection and Privacy, Mackenzie Presbyterian University<br>
      B.Sc. in Computer Science, Mackenzie Presbyterian University
    </td>
  </tr>
</table>

<img src="https://raw.githubusercontent.com/ckksml/ckksml/main/docs/images/flag-br.svg" alt="Flag of Brazil" width="20" height="14"> &nbsp;A Brazilian open-source initiative.

## License

BSD 3-Clause, see [`LICENSE`](https://github.com/ckksml/ckksml/blob/main/LICENSE).
