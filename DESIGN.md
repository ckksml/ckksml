# ckksml design notes

## 1. Scope

ckksml supports models with the scikit-learn estimator interface: scikit-learn (`ckksml.sklearn`), the
scikit-learn interface of XGBoost (`ckksml.xgboost`) and PyTorch multilayer perceptrons with skorch's
interface (`ckksml.torch`). Each class is a scikit-learn estimator with the class name and constructor
parameters of the model it wraps, whose inference can run on data encrypted with the CKKS scheme, from
OpenFHE or Microsoft SEAL (section 2.3). Models without that interface (arbitrary torch modules, ONNX graphs) are out of scope. A `compile` step and an `fhe` argument on
`predict`, `predict_proba` and `decision_function` are added to the scikit-learn API; this workflow was
inspired by Concrete ML, which provides encrypted inference with TFHE. Everything else follows scikit-learn's
own conventions, checked by its `check_estimator`: attributes created by `fit` and `compile` end with an
underscore (`sklearn_model_`, `fhe_circuit_`, `feature_names_in_`), the estimator tags are those of the wrapped
model, and a class has `predict_proba`, `decision_function` or `transform` exactly when the wrapped model does.

The design targets batch inference: a CKKS ciphertext holds thousands of values, so one encrypted
evaluation processes many samples. The default value of `fhe_output` computes each model on encrypted
data up to the last value from which the client can finish the prediction exactly, which is also the
part that Concrete ML encrypts. Other values of `fhe_output` move additional steps to the server. Section 3 lists them and
the reason for each.

## 2. Code layout

```
ckksml/
  _threads.py          OpenMP thread policy, applied while OpenFHE is loaded
  base.py              estimator base class: parameter signatures, fit / compile / predict, registry
  ckks/params.py       CKKSParams: the CKKS parameters (named as in OpenFHE's CCParamsCKKSRNS) and the backend
  ckks/context.py      CKKSContext: parameter selection, key generation, encryption, decryption
  ckks/approx.py       Chebyshev interpolants, composite sign polynomials, depth tables
  ckks/backend.py      Backend operations; NumpyBackend, DepthTracker
  ckks/polynomials.py  generic polynomial algorithms, planned to take few products
  engine.py            linear models as one instruction of ckksml-engine
  ckks/libraries/      one module per CKKS library: the interface (base.py), openfhe.py, seal.py, lattigo.py, engine.py;
                       _rns.py, the modulus chain of SEAL and Lattigo
  common/memory.py     physical memory, and the check before key generation
  programs/            encrypted programs, independent of the library a model comes from
    core.py            input box, packing layouts, CKKSProgram
    linear.py          linear models and their output heads
    trees.py           decision trees and tree ensembles (scikit-learn, XGBoost)
    mlp.py             multilayer perceptrons (scikit-learn MLP, PyTorch networks)
    mlp_packed.py      neuron-packed multilayer perceptron (logits)
    kernel.py, quadratic.py, featuremap.py   kernel expansions, quadratic scores, transformer maps
  sklearn/             ckksml.sklearn: the scikit-learn estimators
  xgboost/             ckksml.xgboost: XGBClassifier, XGBRegressor, XGBRF*, XGBRanker (needs xgboost)
  torch/               ckksml.torch: NeuralNet* (needs torch); _skorch.py reads the module of a skorch net
  nn.py                polynomial activation functions (Square, Poly2), also exported by ckksml.torch
  deployment.py        FHEModelDev, FHEModelClient, FHEModelServer
```

### 2.1 One program, three backends

A model's encrypted computation is a function `forward(B, inputs, layout, group)` written against a
backend `B` that exposes CKKS operations (addition, multiplication, weighted sums, Chebyshev series,
power-basis polynomials, rotations). Three backends execute it:

| Backend | Used by | Values |
|---|---|---|
| `NumpyBackend` | `fhe="simulate"` | numpy vectors of slot values |
| `OpenFHEBackend`, `SEALBackend`, `LattigoBackend`, `EngineBackend` | `fhe="execute"` | CKKS ciphertexts |
| `DepthTracker` | `compile` | number of consumed levels |

Simulation and execution evaluate the same polynomials on the same packed data, so their results
differ only by CKKS noise. The test suite checks this for every model.

### 2.2 Parameter selection

1. The program is run on `DepthTracker`. With OpenFHE, the depth of each primitive (Chebyshev series
   of a given degree, power-basis polynomial, multiplication) is measured once on the installed build
   and cached in `~/.cache/ckksml`. With SEAL, the tracker runs the generic polynomial algorithms of
   section 2.3 itself, so the depth is that of the code that will execute.
2. Each program reports a bound on the magnitude of every value it computes (inputs over the
   clipping box, partial linear forms, outputs of the approximations). After the last rescaling a
   ciphertext encrypts m·Δ modulo q0, so |m| must stay below 2^(log2 q0 − log2 Δ − 1). Scaling
   factors that leave less headroom than the bound (with a factor 4 margin) are excluded.
3. For each remaining candidate scaling factor (50, 45, 40 and 35 bits), the backend gives the ring
   dimension that meets the requested security level (OpenFHE computes it; for SEAL it is the smallest
   ring whose modulus fits SEAL's bound for that level). The smallest ring dimension is kept, and among
   equal ring dimensions the largest scaling factor.
4. Rotation keys are generated only for the indices the program uses.

Softmax is invariant to subtracting the same quantity from every score, including a quantity that
depends on the input. For linear heads (linear classifiers and the last layer of neural networks) the
scores are replaced by s_k − (v·x + d), where v·x + d is a least-squares fit of the log-sum-exp of the
scores on the calibration data; the fit is folded into the weights. The sum of exponentials then stays
close to 1 for every sample and 1/x is approximated on a narrow interval. On the wine data with a
three-class network this reduced the ratio s_hi / s_lo of that interval from 3.8·10^6 (which does not
decrypt) to 1.8·10^4 (which does). Compilation refuses an encrypted softmax when the ratio exceeds
5·10^4 and points to `fhe_output="score"` or `"label"`. Tree ensembles, whose scores are not linear in
the input, use a constant shift.

### 2.3 CKKS libraries

`ckksml/ckks/libraries` hides the library behind two classes. `CKKSLibrary` checks the parameters, gives the
ring dimension for a depth and a scaling factor, and creates or loads a context. `LibraryContext` holds the keys,
encrypts and decrypts, serializes the context, keys and ciphertexts for deployment, and returns the evaluator
that runs programs on ciphertexts. A model chooses its library with `CKKSParams(backend=...)`; without it, the
environment variable `CKKSML_BACKEND`, or else the first installed library (OpenFHE, then Lattigo, then SEAL) that can
run the program: one that is too shallow for it, lacks a parameter or does not load is passed over, and when none
can run it the error gives the reason of each. A library named by the user is never replaced. With no library
installed, `SimulationLibrary` chooses the parameters as Lattigo would (its rings fit every model) and its context
has a ring dimension and slots but no keys, so `fhe="simulate"` works and anything encrypted raises an ImportError
that says what to install. Deployment
files record the backend, and clients and servers refuse payloads from another one.

Libraries were chosen among those that implement CKKS, are used in the research community and are maintained.
OpenFHE is the default: it has bootstrapping, rings up to 2^17 and a polynomial evaluator. Lattigo (Tune Insight, Go)
has rings up to 2^17 with several special primes and reaches Python through a C bridge. Microsoft SEAL has smaller
rings and is widely used. The project builds the Python packages of the three (`any-openfhe`, `any-seal` and
`any-lattigo`) for Linux, Windows and macOS, because the official packages do not cover all of these systems.

SEAL and Lattigo take the primes from the application, and ckksml uses the same modulus chain for both
(`_rns.py`): the data primes are chosen from the top level down, each the free prime (= 1 mod 2N) nearest to
the scale of its level, and the scale of the level below is Delta_{l-1} = Delta_l^2 / q_l. Every ciphertext at
level l has exactly the scale Delta_l, as with OpenFHE's FLEXIBLEAUTO, and the scales stay within 1e-4 bits of
2^scale. Security is checked against the HE standard table for ternary secrets (extended to 2^16 and 2^17 as in
OpenFHE) for Lattigo, and by SEAL itself for SEAL.

SEAL provides the CKKS primitives and leaves the rest to the application. `seal.py` supplies:
- level and scale alignment: an operand at a higher level is brought down by dropping primes and one
  multiplication by 1 at a chosen scale, which the depth analysis already counts.
- polynomials: SEAL has no polynomial evaluator, so `Backend` implements baby-step giant-step evaluation of
  Chebyshev and power series (depth at most ceil(log2(d + 1)) + 1, plus one level for the map of [lo, hi] onto
  [-1, 1]). The steps and divisions are chosen from the number of products and the depth. Odd and even polynomials
  need fewer: a sign stage of degree 9 takes 5 products.
  The simulation can run the same algorithms, and the tests compare them with direct evaluation.
- fewer slots than N/2: the vector is repeated to fill SEAL's N/2 slots, so rotations act modulo the batch
  size, as with OpenFHE's sparse packing.
- constants that encode to zero at a level (|c| * Delta_l < 1/2) are replaced by a factor of a few units in the
  last place, because SEAL refuses exactly-zero ciphertexts.

SEAL supports the classical security levels only, rings up to 2^15 (about 20 levels of 40 bits), one thread and
no bootstrapping. Its key switching uses one special prime, so an evaluation key holds L x (L + 1) polynomials
for L primes; ckksml caps the depth at 24 levels with SEAL even for insecure test parameters, where a deep model
would otherwise need gigabytes per rotation key; a model that needs more fails at `compile` with a message that suggests OpenFHE.

Lattigo is used through a C library over it, written in Go and shipped as the
[`any-lattigo`](https://github.com/enkando/any-lattigo) package (one wheel per platform, independent of the
Python version). Lattigo objects stay on the Go side behind integer handles; a Python wrapper frees its handle when
it is collected, and every call holds its operands in local variables until it returns. `lattigo.py` uses the scheme like `seal.py`
(explicit scales, alignment by a multiplication by 1, generic polynomial algorithms, repeated vectors for small
batches) with two differences:

- key switching uses ceil((L + 1) / dnum) special primes of 61 bits, so an evaluation key holds dnum x (L + 1 + #P)
  polynomials. ckksml takes the smallest secure ring and then the fewest digits that fit it, from dnum = 3 (the
  default of OpenFHE's HYBRID key switching); `num_large_digits` fixes dnum. Rings of 2^16 and 2^17 make the deep
  programs (k-NN, ensembles with labels) possible.
- a scalar c multiplies a ciphertext as the integer round(c * Delta_l), which needs no encoding, and a weighted
  sum is one call to the bridge.
- the bridge is asynchronous. An operation registers a promise for its result and returns its handle at once;
  a goroutine computes it when its operands are ready, with an evaluator of its own (Lattigo's evaluators,
  encoders and encryptors are not safe for concurrent use; the keys are shared and only read). Python thus
  issues the program while its independent operations run on all cores, without changes to the programs: the
  random forest of the benchmark (256 rows, N = 2^15) runs in 2.7 s on 16 cores instead of 20.6 s on one.
  Decryption, serialization and `ckl_info` wait for the result, and an error is reported where the result is
  used. The number of operations started and not finished is bounded (4 per thread), and so is the memory of
  results not yet used. `CKKSParams(n_threads=...)` or `CKKSML_NUM_THREADS` sets the number of threads (default:
  one per CPU).

ckksml-engine is the project's own backend, written in Rust ([`SPEC.md`](https://github.com/enkando/ckksml-engine/blob/main/SPEC.md)
describes it). It is experimental and is not in the order of preference, so only `backend="ckksml-engine"` selects it.
Two parts of ckksml use it:

- `engine.py` hands a linear model that returns scores to the engine as one instruction, planned by the engine.
- `ckks/libraries/engine.py` runs the other programs. `EngineBackend` returns a `PendingSum` for a product or a
  sum, and computes it when another operation needs the value. The products, weighted terms and constants of a sum then
  share one relinearization and one rescaling. `Backend.ready` asks for the values at the end of a program.

The scale of a ciphertext depends only on its level, so operands need no alignment. The engine chooses the ring, and the
number and size of its special primes, by the estimated cost of a program of the given depth.

Memory is bounded in three places. Before key generation, ckksml estimates the memory of the evaluation keys
(SEAL and Lattigo) and raises a `MemoryError` when it exceeds 75% of the physical memory, instead of letting the
machine swap (`CKKSML_SKIP_MEMORY_CHECK=1` disables the check). The encoded model constants are cached per level
in an LRU cache bounded in bytes (`_cache.py`: 1 GiB or 1/16 of the memory, `CKKSML_PLAINTEXT_CACHE_MB`), since a
plaintext is as large as half a ciphertext. And the bridge sets Go's collector to run at 10% of heap growth
instead of 100% (`GOGC` overrides it): released ciphertexts are then reclaimed before the heap doubles, which
halves the peak memory of the deep programs (k-NN: 8.1 GB to 4.4 GB) at the same speed.

Bootstrapping (Lattigo). A model deeper than every ring allows compiles with bootstrapping: `Refresher`
(`ckks/backend.py`) wraps the depth tracker at compile and the evaluator at run time, and before each operation of
the program that consumes levels (product, weighted sum, polynomial) it bootstraps an operand that has fewer levels
left than the operation consumes. The decision depends only on levels and is taken at the operations the program
calls, not inside the polynomial algorithms, so the tracker and the evaluator bootstrap the same values, and the
compiled description gives the number of bootstraps per group. The context is the residual part of Lattigo's
default circuit (N = 2^16, scale 2^40, 13 levels at 128-bit security: the most for which both the residual modulus
and the circuit's modulus stay within the security table); a ciphertext keeps one level for the circuit, which
rescales once to reach its message ratio. The circuit works on values in [-1, 1]: before a bootstrap the recorded
scale is multiplied by 2^b (no computation), and the result is multiplied by the integer 2^b, which consumes no
level. A bootstrap returns its value with an absolute error of about 2^(b - 24), so b is chosen per bootstrap: the
depth tracker propagates a bound on every value from the input box (weighted sums, products, the coefficients of a
Chebyshev series, the interval of the approximation a value enters), the dry run records it at each bootstrap, and
the k-th bootstrap of every group uses the k-th bound, capped by the program's value bound. With the program's
bound at every bootstrap, an eight-layer network lost 14 bits per bootstrap and its encrypted outputs were noise. Lattigo's bootstrapping evaluator precomputes large DFT
matrices; the bridge makes it once and runs concurrent copies that share them.

Several data owners (Lattigo, `ckksml/multiparty.py`, `multiparty.go` in any-lattigo). The keys follow Mouchet
et al. (PETS 2021) as implemented in Lattigo's multiparty package: each owner samples a share of the secret key;
the first round of messages carries shares of the collective public key, of the rotation keys and of the first
round of the relinearization key, and the second round finishes the relinearization key. The common random
polynomials come from a public seed of the server, one keyed generator per protocol and per rotation, so every
side samples the same polynomials in any order. A request needs the samples of all owners in one batch: the layout
of each program tells which sample each slot holds (`Layout.input_owner`) and which slots hold a sample's results
(`Layout.output_owner`). Owner k encrypts the packed batch with its own rows, zeros at the other owners' slots and
1/n of the padding, so that the sum of the n requests is the packed batch of all samples; the programs need no
change. In the sample-major layout the rotations that sum a block bring values of the next sample into its other
slots, so only the slot each result is read from belongs to a sample. The server multiplies each output by the
0/1 mask of each owner's result slots (the one extra level of a multiparty model), and the owners switch each
masked output to its owner's own public key with the collective public-key switch, whose shares carry Gaussian
noise of standard deviation 2^30 by default: the noise hides each owner's key share, and leaves an error of standard
deviation 2^(30 - scale bits) * sqrt(owners * N / 2) in the results. At a 40-bit scale that is about 0.1, so for these
models the scale is the largest candidate that a secure ring allows, not the one of the smallest ring.

The Chebyshev coefficients are computed by ckksml with the formula OpenFHE uses (they agree to 1e-15), and the
sign polynomials are designed against a fixed copy of OpenFHE's depth table, so a model compiles to the same
program whichever library is installed.

### 2.4 Packing

- Feature-major: one ciphertext per input feature, one sample per slot. Linear layers are weighted
  sums of ciphertexts and need no rotation keys.
- Sample-major: each sample occupies a block of slots, and inner products use log2(block) rotations.
  One ciphertext holds all features of many samples, which reduces the number of ciphertexts for
  small batches.
- `packing="auto"` uses sample-major when the batch fits in one ciphertext and the output is linear,
  and feature-major otherwise. Unused slots are filled with the centre of the calibration box so that
  every slot stays inside the approximation intervals.

## 3. Encrypted part per model

The split between client and server follows six rules, applied to every class:

1. The server never sees the client's inputs, intermediate values or outputs: all of them are ciphertexts.
   Threat model: honest-but-curious server holding the model and the evaluation keys.
2. The model's parameters are the server's own data and stay as plaintext operands: encrypting them would
   hide them from no one and turn plaintext products into ciphertext products. They are not in the client
   artifact (`client_view()`).
3. The client computes in the clear what acts only on its own data before encryption (clipping to the
   calibration box, quantization and bits for trees, binarization and one-hot encoding, encoders and
   imputers) and any function of what it decrypts (argmax, sigmoid, softmax, exp, sums of tree outputs,
   votes, medians, combination rules). These are exact and free in the clear, and reveal nothing beyond
   the decrypted value; on ciphertexts they need deep approximations.
4. A step moves to the server only when it is needed there: aggregation of encrypted outputs before
   decryption, or an encrypted input to further computation. Measured cost at 128-bit: logistic regression
   on breast cancer, score depth 1 (0.03 s for 114 samples), proba depth 10 (4.3 s), label depth 17 (9.3 s).
5. The default `fhe_output` computes the model up to the last value from which the client can finish
   exactly: decision function of linear models, per-tree outputs, network logits, vote counts of k-NN, and
   for other models the raw output.
6. Public to the client: calibration box (chosen by `input_bounds`: data extremes by default, or bounds given in
   advance, quantiles, or differentially private quantiles), quantization grid, program shape (features, packing, CKKS
   parameters, number of trees and padded leaves in per_tree mode). Visible to the server: batch size and
   timing. Decrypted results must not be sent back to the server (key recovery on CKKS from decryptions,
   Li and Micciancio, EUROCRYPT 2021).

| Model | Default | Other modes | Reason |
|---|---|---|---|
| Linear regressors | `X W + b` | none | The linear output is the prediction. |
| Linear classifiers | decision function | `proba`, `label` | With `label` the client decrypts a step of the decision value, close to 0 or 1; near the boundary it still depends on the margin, so it does not prevent model extraction (d + 1 queries recover a linear model from confidence scores, Tramèr et al., USENIX Security 2016). The step can feed further encrypted computation. Encrypted probabilities can be summed on the server before decryption. |
| Generalized linear models | linear predictor | `prediction` | The prediction is exp of the linear predictor. Evaluating it on the server allows aggregation of encrypted predictions, for example the total expected claims of a portfolio. |
| Trees and ensembles | output of each tree | `score`, `proba`, `label` | The client receives one value per output instead of one per tree. Per-tree outputs reveal the decision of every tree. |
| Neural networks | logits | `proba`, `label` | Same reasons as linear classifiers. |
| k-nearest neighbours | vote counts (equivalent to the k nearest labels) | `label` | The client learns the predicted class only. |
| Naive Bayes | joint log-likelihood | `proba` (linear NB), `label` | Same reasons as linear classifiers. |
| Quadratic discriminant analysis | per-class quadratic score | `label` | Same reasons as linear classifiers. |
| Kernel SVMs, kernel ridge | decision function | `label` (binary) | Same reasons as linear classifiers; the decision value reveals the margin. |

### 3.1 Further classifiers and regressors

* **Linear variants** (RidgeCV, LassoCV, Lars, OrthogonalMatchingPursuit, BayesianRidge, ARDRegression,
  HuberRegressor, QuantileRegressor, TheilSenRegressor, RANSACRegressor, multi-task models,
  RidgeClassifier, Perceptron, PassiveAggressive, LogisticRegressionCV, LinearDiscriminantAnalysis):
  they differ from least squares only in training. Prediction is X.W + b, so they share the linear
  program and are exact.
* **PLSRegression, PLSCanonical, CCA**: predict centres X and applies coef_ (already on the unscaled
  inputs) and intercept_: one exact linear form per target. **ExtraTreeClassifier/Regressor**: a single
  tree, same program as DecisionTree.
* **NearestCentroid**: argmin_k ||x - c_k||^2 = argmax_k (2 c_k.x - ||c_k||^2); the scores are linear.
* **Naive Bayes**: the joint log-likelihood is linear in x for MultinomialNB and ComplementNB, linear in
  the binarized x for BernoulliNB (the client binarizes with the public threshold), and quadratic for
  GaussianNB. The softmax of it is scikit-learn's predict_proba.
* **QuadraticDiscriminantAnalysis and GaussianNB** use a program for sums of squares of linear forms,
  score_k = sum_r A[k,r] (U_r.x + V_r)^2 + W_k.x + c_k (`_quadratic.py`). GaussianNB squares each input
  once and shares the squares across classes (depth 2); QDA squares the scaled principal components of
  each class. In label mode the range of each score difference over the box is bounded by interval
  arithmetic on the squares, so the input of the sign is guaranteed to lie in [-1, 1].
* **Kernel SVMs and kernel ridge** (`_kernel.py`): out = sum_i C_i K(s_i, x) + b. Linear kernel: the sum
  collapses to one linear form. Polynomial kernel: exact power of a linear form. RBF kernel:
  u_i = ||x - s_i||^2 (depth 1), then exp(-gamma u) by a Chebyshev interpolant (gamma folded into the
  interpolated function, no extra level). Packing: slot = block * S + sample with one block per support
  vector, so one polynomial evaluation computes the kernel values of every (support vector, sample) pair
  of a ciphertext, and a rotation sum adds them. Measured at 128-bit on breast cancer (114 samples), SVC
  with an RBF kernel went from 141 s with one ciphertext per support vector to 3.7 s. The range of z_i over the box is exact because
  ||x - s_i||^2 is a sum of independent per-feature terms. Sigmoid kernel: tanh of a linear form on its
  exact range. The tolerance of each kernel value is approx_tol / max_k sum_i |C_ki|, so the error of the
  decision function is at most approx_tol. Multiclass SVC computes the one-vs-one decision values; the
  client applies libsvm's vote (and the one-vs-rest transform of decision_function), as scikit-learn does.
* **MLPClassifier / MLPRegressor** (scikit-learn's own): with fhe_output="score" they use the
  neuron-packed program (`_mlp_packed.py`): slot = neuron block * S + sample, so one polynomial
  evaluation computes the activation of every neuron of a ciphertext. ReLU is positively homogeneous,
  relu(z) = M relu(z / M), so each neuron is divided by the bound M_j of its guaranteed interval and all
  neurons share one interpolant on [-1, 1]; M_j is folded into the next layer. Other activations use one
  interpolant on the union of the intervals. Next layers: rotation sum over the blocks, then masks place
  each neuron in its block (2 levels). Measured at 128-bit (16 ReLU neurons, 114 samples): 47 s with one
  ciphertext per neuron, 8.0 s packed. With the identity activation the layers are multiplied into one
  linear form. NeuralNetClassifier accepts the same program with packing="neuron".
* **CategoricalNB**: linear in the one-hot encoding of the categories, computed by the client.
* **GaussianProcessRegressor / Classifier**: the predictive mean (regression) and the latent mean
  (binary classification) are kernel expansions over the training points (kernel program). RBF with one
  length scale per feature adds per-feature weights to the squared distance. A fitted length scale that
  is too small makes the scaled distance too large for CKKS; compilation then refuses with a message.
* **KNeighborsRegressor**: the KNN program with the top-k indicator weighting (y_j - mean) / k. The rank
  sign is sized so the error is at most approx_tol times the largest centred target.
* **ExtraTrees, GradientBoosting, HistGradientBoosting**: the tree program. Gradient boosting adds the
  constant init / baseline term, measured on calibration data and checked to be constant.

### 3.1b The rest of scikit-learn

* **Meta-estimators** (`meta.py`). When every base model is linear, voting and stacking regressors,
  multi-output regressors, regressor chains, bagged linear regressors and stacking classifiers on
  decision functions compute a linear function of x; the weights are composed before compilation.
  Otherwise the base decision functions are encrypted (one multi-output linear program, or the base
  model's own program) and the client applies scikit-learn's combination rule after decryption: voting,
  one-vs-rest, one-vs-one, output codes, calibrators, thresholds, inverse target transform. The wrapper
  `PostProgram` replaces only the clear post-processing, so deployment works unchanged.
* **ClassifierChain**: each link's label is an input of the next ones; labels are computed in FHE with
  composite signs, the range of each link's decision value is bounded over the box and y in [0, 1].
* **AdaBoost**: SAMME adds a constant vector per leaf (exact tree program); the regressor's
  weighted median is taken by the client from the per-tree outputs. **Bagging** of trees maps each tree's
  feature subset back to the input.
* **Radius neighbours**: [||x - s||^2 <= r^2] = step((r^2 - u) / R) on the exact squared distance u,
  with R its exact range over the box; votes, or sum and count (the client divides).
* **Label propagation / spreading**: RBF kernel expansion over the training points with the fitted
  label distributions as coefficients.
* **IsotonicRegression**: Chebyshev interpolant of the fitted piecewise-linear function on the
  calibration interval; the error decreases as 1 / degree and is reported.
* **Dummy estimators**: the constant is returned as 0 * x + c, so a request looks like any other.

### 3.1c Transformers, pipelines and unsupervised models

* **Feature maps** (`_featuremap.py`): slot-wise maps from one ciphertext per feature to one ciphertext
  per feature. Any program whose inputs have that structure (feature-major, kernel, neuron and k-NN
  layouts) can follow them. Each map has an encrypted `apply`, an identical numpy `clear` (with the
  approximations) and a guaranteed `out_box`.
* **Affine transformers** (scalers, PCA, SVD, ICA, factor analysis, sparse PCA, random projections, NCA,
  selectors, feature agglomeration): W and c are read from the fitted transformer (transform of 0 and
  of the unit vectors) and accepted only if they reproduce `transform` on the calibration data;
  consecutive affine maps are merged into one weighted sum.
* **One-dimensional transforms** (power, quantile, spline, additive chi2): the input of each output is
  found by sweeping each feature over its interval; each 1-D function is interpolated on that interval.
* **Pipeline**: leading encoders, vectorizers and imputers run on the client; the transformers become
  feature maps; the final model's program is calibrated on the transformed data plus the corners of the
  transformed box. Tree models read quantized raw inputs, so their preprocessing must be client-side.
* **Clustering**: squared distances to the centres; the client takes the nearest centre, the Birch label
  or walks the bisecting tree. **Isolation forest**: leaf value = path length, summed exactly.
  **Mixtures**: quadratic forms plus constants measured on calibration data. **Kernel density**: RBF
  expansion or ball count; the client takes the logarithm. **RandomTreesEmbedding**: the leaf id of each
  tree; the client one-hot encodes it.
* **Not supported**: NMF and latent Dirichlet allocation (iterative solvers in transform), Isomap,
  locally linear embedding, neighbour-graph transformers, local outlier factor.

### 3.2 Threshold comparisons and float precision

scikit-learn trees and XGBoost compare float32(x) with the threshold; HistGradientBoosting compares
float64. A threshold can coincide with a value of the quantization grid up to float rounding: in one
gradient boosting model a threshold was 1.7e-7 grid steps below a grid value, and rounding it to the
grid sent that value to the wrong child. The integer threshold of each comparison is therefore read
from the library's own comparison evaluated on every grid value (`FeatureQuantizer.threshold`), which
makes the encrypted comparison agree with the library on every possible input.

## 4. Approximations

- Linear forms over the clipped input box: their exact range is computed by interval arithmetic,
  so the sigmoid, exp and sign approximations of linear models are evaluated inside their interval.
- Clipping is never silent: a sample changed by it raises a `CKKSInputRangeWarning` on the client. It is
  skipped where clipping cannot change the output: trees whose thresholds all lie inside the box (a value
  beyond the box takes the branches of the box's end). Linear models in `score` mode, affine transformers,
  PolynomialFeatures and PolynomialCountSketch approximate nothing, so their box only bounds the values; it
  is widened by one calibration width on each side (`SCORE_RANGE_SLACK`), and inputs that far outside are
  computed exactly. A transformer that is affine on the calibration range only (MinMaxScaler(clip=True))
  keeps the calibration box.
- Chebyshev interpolants: the degree is the smallest of 5, 13, 27, 59, 119, 247, ... (the largest
  degrees for each Paterson-Stockmeyer depth) whose maximum error on a dense grid meets the tolerance.
- Comparisons on float inputs use the composite polynomials f_n and g_n of Cheon, Kim and Kim
  (ASIACRYPT 2020). The number of compositions is chosen by numerical evaluation for the required
  margin and tolerance. The affine map from sign to step is folded into the last polynomial.
  Each stage is evaluated as a Chebyshev series on [-1, 1] (`EvalChebyshevSeries`), not in the power
  basis (`EvalPoly`): the power-basis coefficients of g_4 reach ~110 and cancel, which multiplied the
  CKKS error (N = 2^16, 40-bit scale: 7e-5 per stage in the power basis, 4e-7 in the Chebyshev basis,
  same depth). The error matters near a threshold, where each stage amplifies it, including the
  imaginary part of the slot: with the power basis, inputs near a threshold left [-1, 1] in the complex
  plane, grew without bound, and the whole ciphertext failed to decrypt (radius neighbours,
  KBinsDiscretizer at a 35-40-bit scale).
- Tree comparisons on quantized inputs (`n_bits`, default 6) use the bitwise
  circuit `[q > T] = sum_i q_i (1 - T_i) prod_{j > i} eq_j`. With a plaintext threshold T each `eq_j` and
  each `q_i (1 - T_i)` is linear in the encrypted bits. Neighbouring groups of bits are joined two by two, as
  `above = above_1 + eq_1 above_0` and `eq = eq_1 eq_0`, so the depth is 2 + ceil(log2(n_bits)) (feature
  selection, the linear terms, the groups), and the result is exact.
- Neural network activations (default `range_mode="box"`): intervals are propagated layer by layer from
  the clipping box (interval bound propagation). The interval of a pre-activation is the exact range of its
  linear form over the propagated box, and the interval of an activation output is the range of the fitted
  polynomial on that interval, so every clipped input stays inside every approximation interval. With
  `range_mode="data"` the intervals are measured on the calibration data instead (tighter, lower degree,
  but an unseen input can leave them: in one ReLU network a test sample produced a pre-activation of 19.6
  in a neuron calibrated on [-8, 8], and the whole ciphertext failed to decode). The `Square` and `Poly2`
  activations are polynomials and are evaluated exactly; their intervals are propagated exactly. The
  propagated intervals grow with depth: in a deep ReLU network the calibration data use a small part of them, and
  the interpolant's error, fixed relative to its interval, outweighs the values. Compilation runs the calibration
  data through the network with exact and with approximated activations and warns
  (`CKKSApproximationWarning`) when more than 1% of the predicted classes change, or a regression output moves by
  more than 5% of its range.
- k-nearest neighbours: `d_j - d_i` is linear in the query because the squared norm of the query
  cancels, so all pairwise comparisons cost one plaintext-weighted sum followed by one composite sign.

## 5. Measured implementation choices

- Thread count: on the development machine (Intel i5-1145G7, WSL2) with N = 4096, OpenFHE's default
  thread count gave 127 ms per encryption and 263 ms per multiplication; with `OMP_NUM_THREADS=1` set
  before loading OpenFHE, 4.2 ms and 14 ms. Calling `omp_set_num_threads` at runtime only reduced
  them to 50 ms and 223 ms, so the variable is set while OpenFHE loads. OpenFHE keeps what it read
  then: restoring the OpenMP default afterwards (`omp_set_num_threads` with the number of available
  CPUs) left encryption at 3-7 ms and multiplication at 10-18 ms, against 41 ms and 322 ms when OpenFHE
  loads with all threads. ckksml therefore removes the variable and restores that default, so that
  PyTorch and XGBoost, which share the OpenMP runtime in the process, keep their usual thread counts.
- Plaintext constants are encoded once per call and level, with a bounded cache, because an encoded
  plaintext is as large as half a ciphertext.
- The client artifact of the deployment module contains each program's client view, which excludes
  weights, thresholds, leaf values, approximation ranges and the k-NN training set. Messages between
  client and server use a length-prefixed binary format and are never unpickled; the server rejects
  a message whose lengths or counts do not match its header. With `key_dir`, the client writes the
  secret key with owner-only permissions.
- Pickling a compiled estimator (pickle, joblib) keeps the program but not the OpenFHE context and
  keys, which cannot be serialized; the context is rebuilt from the program, with new keys, at the
  first encrypted call after loading.
