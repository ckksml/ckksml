# Changelog

## Unreleased

- `CKKSParams(backend="ckksml-engine")` runs every model on
  [ckksml-engine](https://github.com/enkando/ckksml-engine), the CKKS engine made for ckksml. Linear models with
  `fhe_output="score"` use an instruction of their own. In the other models, products and sums wait until a value is
  needed, so a whole sum costs one relinearization and one rescaling. The engine is experimental, has had no external
  review, and is never chosen by default.
- Trees on quantized inputs compare the bits by groups, joined two by two: one level less and about half of the
  products of ciphertexts, on every backend.
- Polynomials take fewer products of ciphertexts on Lattigo, SEAL and ckksml-engine: 5 instead of 6 for a sign stage of
  degree 9, 7 instead of 9 for degree 16. Some degrees, such as 7, also take one level less.
- `CKKSML_NUM_THREADS` set inside Python now limits Lattigo on Linux too.

## 0.1.0rc2 (2026-12-26)

Second release candidate.

### CKKS backends
- A library layer (`ckksml/ckks/libraries`) separates the compiled program from the CKKS library that runs it.
  `CKKSParams(backend=...)` or `CKKSML_BACKEND` chooses the library; otherwise `compile` uses the first installed
  one of OpenFHE, Lattigo and SEAL that can run the model (a k-NN too deep for SEAL goes to Lattigo), and when none
  can, the error gives the reason of each. Deployment files record the backend.
- `backend="seal"`: Microsoft SEAL through `any-seal` (`pip install "ckksml[seal]"`) or seal-python. Rings up to 2^15, at most 24 levels.
- `backend="lattigo"`: Tune Insight's Lattigo through a C bridge, in the `any-lattigo` package
  (`pip install "ckksml[lattigo]"`). Rings up to 2^17 with several special primes, so the
  deep models (k-NN, ensembles with encrypted labels) run as on OpenFHE.
- The Lattigo backend computes independent operations in parallel: the bridge returns at once and evaluates
  each operation on a worker when its operands are ready. On 16 cores the random forest of the benchmark
  (256 rows) runs in 2.7 s, against 20.6 s on one core and 7.8 s with OpenFHE on 16 cores.
- The polynomial approximations, the Chebyshev coefficients and the sign designs no longer depend on the
  installed library, so a model compiles to the same program on every backend.
- Key generation checks the memory the evaluation keys need (SEAL and Lattigo) and raises a `MemoryError`
  above 75% of the physical memory instead of letting the machine swap; `CKKSML_SKIP_MEMORY_CHECK=1` turns the
  check off.
- The cache of encoded model constants is bounded in bytes (1 GiB or 1/16 of the memory,
  `CKKSML_PLAINTEXT_CACHE_MB`) and evicts the least recently used entry, on every backend; it was bounded by a
  number of entries, which at large rings could reach several gigabytes.
- The test suite runs on every backend: tests of models deeper than SEAL allows are skipped on SEAL.
- The Lattigo bridge checks everything it reads from outside (ciphertexts, keys, multiparty shares) before
  Lattigo decodes it: every size header against the bytes behind it, every coefficient row against the ring
  degree, and a ciphertext's degree, level and slots. Lattigo trusts its input, and a crafted request could make
  its arithmetic read and write past the end of a buffer or make the server allocate terabytes.
- `FHEModelServer.run` is safe from several threads: requests run one after the other, so a request never
  computes with the evaluation keys another request loaded. Errors of bridge calls that fail at the same time
  keep their own messages.
- `model.fhe_plan()` tells, for a compiled model and before any key exists, what each installed backend needs
  (depth, ring, slots, rotation keys, memory of the evaluation keys) or why it cannot run the model.
- Bootstrapping on the Lattigo backend (`CKKSParams(bootstrapping=...)`). A model deeper than every ring allows,
  such as a network with eight hidden layers (depth 88), now compiles: the depth analysis places a bootstrap
  before each operation that would consume more levels than its operand has left, and the encrypted run
  bootstraps the same values. It uses Lattigo's default circuit on N = 2^16 at 128-bit security (13 levels between
  bootstraps, about 24 bits of precision); before each bootstrap the value is divided by a power of two that bounds it at
  that place (a bound propagated through the program from the input box) and multiplied back after, at no level;
  on an eight-layer network at 128-bit security the encrypted outputs agree with the simulation within 1e-4. `None` (default) bootstraps only a model no ring can hold,
  `True` always, `False` never. The bootstrapping keys travel with the evaluation keys of a deployment; the bound
  of the model's values stays in the server's files.
- Several data owners in one encrypted request (`ckksml.multiparty`, Lattigo backend,
  `CKKSParams(multiparty=True)`). The owners hold additive shares of the secret key, made in two rounds of
  messages through the server; each encrypts its samples under the collective key at the places the server
  assigns, the server adds the requests into one batch, evaluates the model and masks each owner's results (one
  more level), and every owner helps switch each owner's results to that owner's own key. The scale is the largest
  that a secure ring allows (50 bits as a rule), which keeps the errors of the shared decryption near 0.0001. Tested
  on linear models, forests and networks, with the labels of the simulation.
- Lattigo: keys above 2 GiB are serialized whole (the copy out of the bridge used a 32-bit size), straight into
  the output buffer, and `key_sizes()` no longer serializes them. The rotation keys of a k-NN (8.5 GB) are saved
  in 9 s.

### Installation
- `pip install ckksml` brings OpenFHE on Linux (x86-64 and ARM64), Windows and macOS (Apple silicon and Intel), with
  Python 3.12, 3.13 and 3.14, in the `any-openfhe` wheels that the project builds from the official sources.
  The official `openfhe` package, for Linux x86-64 only, still works when `any-openfhe` is not installed.
- `pip install "ckksml[all-backends]"` adds Lattigo and Microsoft SEAL (`any-lattigo` and `any-seal`), on the
  same systems; the `lattigo` and `seal` extras add one of them.
- The Docker image has the three backends and no longer compiles OpenFHE on ARM64.
- Python 3.14 is supported (`requires-python = ">=3.12"`; it was `<3.14` because of OpenFHE).
- Where no CKKS library is installed, models compile for `fhe="simulate"` only, with a warning, and encrypted
  execution raises an error that names the system and the options that work on it. `CKKSParams(backend=
  "simulation")` chooses this mode anywhere.
- `ckksml.show_versions()` and `python -m ckksml` print the system, the versions of ckksml and its dependencies,
  and each CKKS backend: its version and threads, not installed, or why it does not load.

### Models
- Neural networks: `compile` warns when the polynomial activations change more than 1% of the predicted classes
  on the calibration data (5% of the range for a regression), which happens to deep ReLU networks with
  `range_mode="box"`, and suggests `range_mode="data"` or a smooth activation.

### Fixes
- `get_feature_names_out()` of a transformer fitted on a DataFrame returns its column names, as in scikit-learn
  (it returned `x0`, `x1`, ...), so `set_output(transform="pandas")` keeps them.
- Trees and forests fitted with the `categorical_features` of scikit-learn 1.10 are refused by `compile`, as
  HistGradientBoosting already was: their categorical splits were read as thresholds, which gave wrong labels.

## 0.1.0rc1 (2026-12-17)

First release candidate.

### Models
- `ckksml.sklearn`: every classifier and regressor of scikit-learn, the clustering, outlier, density and
  transformer estimators that predict or transform new data, and `Pipeline`. Each class keeps the name and
  parameters of the scikit-learn class it wraps. `PassiveAggressiveClassifier` and
  `PassiveAggressiveRegressor` are available when the installed scikit-learn has them (it removed them in 1.10).
- `ckksml.xgboost`: `XGBClassifier`, `XGBRegressor`, `XGBRFClassifier`, `XGBRFRegressor`, `XGBRanker`.
- `ckksml.torch`: `NeuralNetClassifier`, `NeuralNetRegressor` (multilayer perceptrons trained with PyTorch,
  skorch parameter names), and `from_sklearn_model` for a network fitted with skorch.
- Each library is in its own module; `ckksml.sklearn` imports neither XGBoost nor PyTorch, and a pipeline or
  meta-estimator imports `ckksml.xgboost` or `ckksml.torch` only when one of its steps comes from that library.
- `Pipeline` and `make_pipeline` accept ckksml estimators as steps, fitted or not, as well as scikit-learn
  estimators.
- Constructors take the same positional and keyword parameters as scikit-learn (`KMeans(3)`,
  `Pipeline(steps)`), and every class has a docstring that names the class it wraps.
- Each class has the methods of the model it wraps and only those: `predict_proba`, `decision_function`,
  `transform` and `score_samples` exist when the scikit-learn model has them (no `decision_function` on a
  random forest, no `predict_proba` on `SVC(probability=False)`). `predict_log_proba`, `fit_transform` and
  `fit_predict` follow the encrypted methods; `apply`, `staged_predict`, `kneighbors`, `inverse_transform`,
  `get_feature_names_out`, `partial_fit` and the unsupervised `score` run in the clear. The estimator tags
  are those of the wrapped model, and scikit-learn's `check_estimator` passes.
- Attributes follow scikit-learn's conventions: what `fit` and `compile` create ends with an underscore
  (`sklearn_model_`, the fitted scikit-learn model, and `fhe_circuit_`, the compiled circuit), and fitting on a
  DataFrame records `feature_names_in_`, with scikit-learn's warning and error when later inputs have no
  names or different ones.
- `compile(X)` returns the estimator, as `fit` does, so `model.fit(X, y).compile(X).predict(X_new,
  fhe="execute")` works; the circuit is `fhe_circuit_`. An encrypted prediction before `compile` raises
  `ckksml.NotCompiledError`, a subclass of scikit-learn's `NotFittedError`, and `compile` warns when it
  calibrates the input range on fewer than ten samples. It takes only `X`: other arguments raise a
  `TypeError` instead of being ignored, and the PyTorch estimators no longer accept the quantization
  bit widths, which CKKS does not use.
- An input with the wrong number of features is refused before encryption with scikit-learn's message.
- `help()` documents every class and prediction method: the parameters added to scikit-learn's, a usage
  example that fits the class, the meaning of `fhe`, and a link to the class's page on ckksml.org.
- Inputs follow scikit-learn's rules: 1D arrays (except for `IsotonicRegression`), sparse matrices and
  complex values are refused with scikit-learn's messages, and an unfitted model raises `NotFittedError`.
- Compiled estimators can be pickled (pickle, joblib); the OpenFHE context is rebuilt, with new keys, at the
  first encrypted call after loading.

### Encrypted inference
- `compile(X)` calibrates the program on `X` and chooses the CKKS parameters: the multiplicative depth is
  measured on the program, then the smallest ring dimension and the largest scaling factor for the security
  level (128-bit by default).
- `predict(X, fhe="disable" | "simulate" | "execute")`, and `predict_proba`, `decision_function`,
  `transform`, `score_samples` where the wrapped model has them.
- `fhe_output` chooses how much of the model runs encrypted (for example the score, the probabilities or the
  label of a classifier); the default stops where the rest is a function of values the client decrypts.
- Inputs are clipped on the client to the calibration range, and every clipped sample is reported by a
  `CKKSInputRangeWarning`. Exact programs (linear scores, affine and polynomial transformers) widen that range
  by one calibration width on each side.
- `input_bounds` chooses the calibration box, which the client artifact holds: the minimum and maximum of the
  calibration data (default), bounds given in advance, `QuantileBounds(q)`, or `DPBounds(epsilon, domain)`, the
  same quantiles with epsilon-differential privacy (exponential mechanism) inside a public domain, or
  (epsilon, delta)-differential privacy with zCDP accounting (`delta=`), which leaves each bound more budget.
- Comparisons use composite sign polynomials evaluated in the Chebyshev basis; tree comparisons use the bits
  of quantized inputs and are exact.
- `ckksml.deployment`: `FHEModelDev`, `FHEModelClient`, `FHEModelServer` save a compiled model, keep the
  secret key on the client (in a file only its owner can read, with `key_dir`) and run the server on
  serialized ciphertexts and evaluation keys only.
- OpenFHE runs single-threaded by default, which is much faster below N = 2^16 (`CKKSML_NUM_THREADS` or
  `OMP_NUM_THREADS` change it). The setting applies to OpenFHE only: PyTorch and XGBoost keep their usual
  thread counts in the same process.

### Platforms
- `pip install ckksml` on Linux x86-64 with Python 3.12 or 3.13 (PyPI has `openfhe` for these); Windows through
  WSL 2. ckksml loads the OpenMP runtime that the `openfhe` package ships, so no link to `libgomp.so.1` is needed.
- Docker image `ghcr.io/enkando/ckksml` for x86-64 and ARM64, native on macOS with Apple silicon; on ARM64,
  OpenFHE is compiled from source (`Dockerfile`).
- pip takes `openfhe` from PyPI only on Linux x86-64, where its package works. Elsewhere `import ckksml` stops
  with a message that names the platform and the way to run ckksml on it.
- Dependencies: numpy >= 2.3, scikit-learn >= 1.7, XGBoost >= 3.0, PyTorch >= 2.6, skorch >= 1.1, the minor
  releases of the last two years (SPEC 0). Tested with these versions (`.github/constraints-oldest.txt`) and with
  the latest releases (numpy 2.5, scikit-learn 1.10, XGBoost 3.4, PyTorch 2.16, skorch 1.4 when this version was
  prepared).
- `NearestCentroid` follows scikit-learn's rules: `predict_proba` (the softmax of the discriminant with
  within-class deviations and priors) is exact, and `predict` uses the nearest centroid with uniform priors and the
  discriminant otherwise. The multiclass `decision_function` adds a quadratic term common to every class; it is
  refused in FHE rather than approximated.
