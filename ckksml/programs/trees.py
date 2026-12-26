"""CKKS program for decision trees and tree ensembles (DecisionTree, RandomForest, XGBoost).

Model representation
--------------------
Every tree is flattened into its leaves; a leaf is a path of conditions (feature, threshold,
direction) and an output vector. A sample reaches exactly one leaf per tree, so

    tree(x) = sum_leaves  value(leaf) * prod_{conditions c on the path} literal_c(x)

where literal_c(x) in {0, 1}. This is the "path product" form (no gather / no data movement).

SIMD layout (``TreeLayout``)
----------------------------
slot index = block * S + s       block = one leaf of one tree, s = sample (S = samples per block)
The client encrypts each input feature *broadcast* to every block (no model information needed:
only S and the number of blocks per ciphertext, which are public). For level k of the paths, the
server builds in one shot, for all leaves and samples, the k-th literal of every leaf:

* comparison="bits" (inputs quantized to n_bits, the default - exact, shallow):
  the client sends the bits q_{f,i} of each quantized feature. For a per-slot plaintext threshold T
      [q > T] = sum_i  q_i (1 - T_i) * prod_{j > i} eq_j,   eq_j = (2T_j - 1) q_j + (1 - T_j)
  eq_j and q_i(1 - T_i) are *linear* in the encrypted bits, so feature selection, orientation
  (q <= T is evaluated as the complement-bit comparison) and thresholds are all folded into one
  plaintext-weighted sum per bit. Depth = 2 + ceil(log2(n_bits)), and the result is EXACT
  (no approximation; only CKKS noise).
* comparison="sign" (float inputs, n_bits=None): literal = step(+-(x_f - t) / R_f) with the composite
  sign of Cheon-Kim-Kim; accurate for |x - t| >= eps * R (eps from calibration data).

Then:  leaf indicator = product of the D literals (depth ceil(log2 D)),
       outputs        = rot_sum(indicator * leaf_values) over blocks (log2(blocks) rotations).

Encrypted part, by ``fhe_output``:
  "per_tree" (default): one output per tree; the client sums trees and post-processes.
  "score":   the ensemble sum (+ base score) is done in FHE: the client gets one value per output,
             not the individual trees (less leakage: per-tree outputs expose each tree's decision).
  "proba":   + sigmoid / softmax in FHE (XGBoost; for DT/RF the averaged leaf distribution already
             is the probability).
  "label":   + encrypted argmax: the client decrypts only the class (one-hot).
"""

import json
from dataclasses import dataclass

import numpy as np

from ..ckks.approx import ChebyshevApprox, SignApprox
from ..common.utils import next_pow2
from .core import BlockLayout, CKKSProgram, InputBox

# ==============================================================================================
# Model extraction
# ==============================================================================================


@dataclass
class Leaf:
    path: list[tuple[int, float, bool]]  # (feature, threshold, goes_right)
    value: np.ndarray                    # (n_out,)


@dataclass
class EnsembleSpec:
    trees: list[list[Leaf]]
    n_out: int
    base: np.ndarray       # (n_out,) added to the sum of trees (XGBoost base margin)
    strict_left: bool      # True: left iff x < t (XGBoost); False: left iff x <= t (scikit-learn)
    kind: str              # "dt" | "rf" | "xgb"
    task: str              # "classification" | "regression"
    post: str              # clear post-processing of the score: "none" | "sigmoid" | "softmax"
    # precision in which the library compares inputs with thresholds: scikit-learn trees and XGBoost
    # cast inputs to float32, HistGradientBoosting compares float64. A threshold can sit on a value
    # of the quantization grid up to float rounding; using the library's own comparison makes the
    # encrypted comparison agree with it on every grid point.
    cmp_dtype: str = "float64"
    post_args: dict = None   # "adaboost": {}; "weighted_median": {"weights": ...}

    def go_right(self, x: np.ndarray, t: float) -> np.ndarray:
        """The library's comparison: True where the sample goes to the right child."""
        x = np.asarray(x, dtype=np.float64)
        if self.cmp_dtype == "float32":
            x32 = x.astype(np.float32)
            if self.strict_left:                       # XGBoost: float32(x) < float32(t) -> left
                return x32 >= np.float32(t)
            return x32.astype(np.float64) > t           # scikit-learn: float32(x) <= t (double) -> left
        return x >= t if self.strict_left else x > t

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Reference clear evaluation of the flattened model (used to validate the extraction)."""
        out = np.tile(self.base, (len(X), 1)).astype(np.float64)
        for leaves in self.trees:
            for leaf in leaves:
                m = np.ones(len(X), dtype=bool)
                for f, t, right in leaf.path:
                    go_right = self.go_right(X[:, f], t)
                    m &= go_right if right else ~go_right
                out[m] += leaf.value
        return out


def _refuse_categorical(model):
    """Categorical splits (scikit-learn 1.10 trees, HistGradientBoosting) send a set of categories to each side;
    the encrypted program compares with thresholds, so it would compute something else."""
    flags = getattr(model, "is_categorical_", None)
    if flags is not None and np.any(flags):
        raise ValueError("categorical_features is not supported for encrypted inference: the encrypted program "
                         "compares features with thresholds. Encode the categories before the model instead, for "
                         "example with OneHotEncoder in a Pipeline, which the client applies before encryption")


def _sk_leaves(tree, value_fn) -> list[Leaf]:
    _refuse_categorical(tree)
    t = tree.tree_
    leaves, stack = [], [(0, [])]
    while stack:
        node, path = stack.pop()
        left, right = t.children_left[node], t.children_right[node]
        if left == -1:
            leaves.append(Leaf(path, value_fn(t.value[node])))
            continue
        f, thr = int(t.feature[node]), float(t.threshold[node])
        stack.append((right, path + [(f, thr, True)]))
        stack.append((left, path + [(f, thr, False)]))
    return leaves


def _proba_value(v):
    v = np.asarray(v[0], dtype=np.float64)
    return v / v.sum()


def extract_sklearn(model, kind: str, task: str) -> EnsembleSpec:
    trees = [model] if kind == "dt" else list(model.estimators_)
    scale = 1.0 / len(trees)
    if task == "classification":
        fn = lambda v: _proba_value(v) * scale  # noqa: E731
        n_out = len(model.classes_)
    else:
        fn = lambda v: np.asarray(v[:, 0], dtype=np.float64) * scale  # noqa: E731
        n_out = int(getattr(model, "n_outputs_", 1))
    return EnsembleSpec([_sk_leaves(t, fn) for t in trees], n_out, np.zeros(n_out), False, kind, task, "none",
                        cmp_dtype="float32")


def extract_xgboost(model, task: str, X_calib: np.ndarray) -> EnsembleSpec:
    booster = model.get_booster()
    names = booster.feature_names
    index = {n: i for i, n in enumerate(names)} if names else None
    dumps = [json.loads(d) for d in booster.get_dump(dump_format="json")]
    n_classes = int(getattr(model, "n_classes_", 1) or 1) if task == "classification" else 1
    n_out = n_classes if n_classes > 2 else 1
    # a round stores num_parallel_tree trees per output, grouped by output (random-forest mode: all
    # n_estimators trees in one round): [class 0] * npt, [class 1] * npt, ...
    gb = json.loads(booster.save_config())["learner"]["gradient_booster"]
    gb = gb.get("gbtree", gb)    # dart nests the tree booster
    npt = max(1, int(gb.get("gbtree_model_param", {}).get("num_parallel_tree", 1)))

    def feat(split):
        if index is not None and split in index:
            return index[split]
        return int(str(split).lstrip("f"))

    trees = []
    for t_idx, root in enumerate(dumps):
        cls = (t_idx // npt) % n_out
        leaves, stack = [], [(root, [])]
        while stack:
            node, path = stack.pop()
            if "leaf" in node:
                v = np.zeros(n_out)
                v[cls] = float(node["leaf"])
                leaves.append(Leaf(path, v))
                continue
            kids = {c["nodeid"]: c for c in node["children"]}
            f, thr = feat(node["split"]), float(node["split_condition"])
            stack.append((kids[node["no"]], path + [(f, thr, True)]))
            stack.append((kids[node["yes"]], path + [(f, thr, False)]))
        trees.append(leaves)
    post = "none" if task == "regression" else ("softmax" if n_out > 1 else "sigmoid")
    spec = EnsembleSpec(trees, n_out, np.zeros(n_out), True, "xgb", task, post, cmp_dtype="float32")
    # base margin: measured, so it is exact whatever the xgboost version / objective
    margin = np.asarray(model.predict(X_calib, output_margin=True), dtype=np.float64).reshape(len(X_calib), -1)
    diff = margin - spec.evaluate(X_calib)
    if np.abs(diff - diff.mean(axis=0)).max() > 1e-3:
        raise RuntimeError("XGBoost tree extraction does not reproduce the booster's margins")
    spec.base = diff.mean(axis=0)
    if task == "regression":
        pred = np.asarray(model.predict(X_calib), dtype=np.float64).reshape(len(X_calib), -1)
        if np.abs(pred - margin).max() > 1e-4 * (1.0 + np.abs(margin).max()):
            objective = model.get_params().get("objective")
            raise ValueError(f"{type(model).__name__}(objective={objective!r}) applies a non-identity link to the "
                             "margin; only identity-link objectives are supported for encrypted inference")
    return spec


def _measure_base(spec: EnsembleSpec, raw: np.ndarray, X_calib: np.ndarray, what: str) -> EnsembleSpec:
    """Set ``spec.base`` to the constant part of the raw prediction (initial estimator, baseline,
    base margin), measured on calibration data and checked to be constant."""
    raw = np.asarray(raw, dtype=np.float64).reshape(len(X_calib), -1)
    diff = raw - spec.evaluate(X_calib)
    if np.abs(diff - diff.mean(axis=0)).max() > 1e-6 * max(1.0, float(np.abs(raw).max())):
        raise RuntimeError(f"{what}: the extracted trees do not reproduce the model's raw predictions "
                           "(a non-constant init estimator is not supported)")
    spec.base = diff.mean(axis=0)
    return spec


def extract_gradient_boosting(model, task: str, X_calib: np.ndarray) -> EnsembleSpec:
    """sklearn GradientBoostingClassifier / Regressor: raw = init + learning_rate * sum of trees."""
    ests = np.asarray(model.estimators_)                  # (n_estimators, K) DecisionTreeRegressor
    K = ests.shape[1]
    lr = float(model.learning_rate)
    trees = []
    for row in ests:
        for k, t in enumerate(row):
            def fn(v, k=k):
                out = np.zeros(K)
                out[k] = lr * float(np.asarray(v).ravel()[0])
                return out
            trees.append(_sk_leaves(t, fn))
    if task == "regression":
        post = "none"
    else:
        if model.loss != "log_loss":
            raise ValueError("GradientBoostingClassifier: only loss='log_loss' is supported for encrypted inference")
        post = "sigmoid" if K == 1 else "softmax"
    spec = EnsembleSpec(trees, K, np.zeros(K), False, "gb", task, post, cmp_dtype="float32")
    # scikit-learn evaluates gradient boosting trees on float32 inputs (thresholds lie between grid
    # points, far from float32 rounding)
    raw = model._raw_predict(np.asarray(X_calib, dtype=np.float32))
    return _measure_base(spec, raw, X_calib, "GradientBoosting")


def extract_hist_gradient_boosting(model, task: str, X_calib: np.ndarray) -> EnsembleSpec:
    """sklearn HistGradientBoostingClassifier / Regressor: raw = baseline + sum of tree values
    (shrinkage is already in the leaf values). Splits are x <= num_threshold -> left."""
    if task == "regression" and model.loss not in ("squared_error", "absolute_error", "quantile"):
        raise ValueError(f"HistGradientBoostingRegressor(loss={model.loss!r}) uses a log link; "
                         "only identity-link losses are supported for encrypted inference")
    _refuse_categorical(model)
    K = len(model._predictors[0])
    trees = []
    for per_iter in model._predictors:
        for k, pred in enumerate(per_iter):
            nodes = pred.nodes
            leaves, stack = [], [(0, [])]
            while stack:
                n, path = stack.pop()
                if nodes["is_leaf"][n]:
                    v = np.zeros(K)
                    v[k] = float(nodes["value"][n])
                    leaves.append(Leaf(path, v))
                    continue
                f, thr = int(nodes["feature_idx"][n]), float(nodes["num_threshold"][n])
                stack.append((int(nodes["right"][n]), path + [(f, thr, True)]))
                stack.append((int(nodes["left"][n]), path + [(f, thr, False)]))
            trees.append(leaves)
    post = "none" if task == "regression" else ("sigmoid" if K == 1 else "softmax")
    spec = EnsembleSpec(trees, K, np.zeros(K), False, "hgb", task, post, cmp_dtype="float64")
    return _measure_base(spec, model._raw_predict(X_calib), X_calib, "HistGradientBoosting")


def _remap(leaves, features):
    """Map the feature indices of a tree trained on a feature subset to the full input."""
    return [Leaf([(int(features[f]), t, r) for f, t, r in leaf.path], leaf.value) for leaf in leaves]


def extract_bagging(model, task: str) -> EnsembleSpec:
    """BaggingClassifier / Regressor of trees: average of the trees' probabilities (classes mapped to
    the ensemble's classes) or predictions; each tree sees its own subset of features."""
    n = len(model.estimators_)
    trees = []
    for est, feats in zip(model.estimators_, model.estimators_features_):
        if not hasattr(est, "tree_"):
            raise ValueError("BaggingClassifier/Regressor: tree base estimators only (linear bases: see the "
                             "linear composition in BaggingRegressor)")
        if task == "classification":
            K = len(model.classes_)
            cls = np.asarray(est.classes_, dtype=int)            # bases are trained on encoded labels

            def fn(v, cls=cls, K=K):
                out = np.zeros(K)
                out[cls] = _proba_value(v) / n
                return out
        else:
            def fn(v):
                return np.asarray(v[:, 0], dtype=np.float64) / n
        trees.append(_remap(_sk_leaves(est, fn), feats))
    n_out = len(model.classes_) if task == "classification" else 1
    return EnsembleSpec(trees, n_out, np.zeros(n_out), False, "bag", task, "none", cmp_dtype="float32")


def extract_adaboost(model, task: str) -> EnsembleSpec:
    """AdaBoost. Classifier: every tree adds a constant vector per leaf (SAMME: +w for the leaf's class,
    -w / (K - 1) for the others), divided by the sum of the
    estimator weights -> exact tree program. Regressor: one output per tree, the weighted median is
    taken by the client."""
    ests = model.estimators_
    if task == "regression":
        T = len(ests)
        trees = []
        for _t, est in enumerate(ests):
            trees.append(_sk_leaves(est, lambda v: np.asarray(v[:, 0], dtype=np.float64)))
        spec = EnsembleSpec(trees, 1, np.zeros(1), False, "ada", task, "weighted_median", cmp_dtype="float32")
        spec.post_args = {"weights": np.asarray(model.estimator_weights_[:T], dtype=np.float64)}
        return spec
    classes = np.asarray(model.classes_)
    K = len(classes)
    wsum = float(np.sum(model.estimator_weights_))
    trees = []
    for est, w in zip(ests, model.estimator_weights_):
        idx = np.searchsorted(classes, est.classes_)

        def fn(v, idx=idx, w=w):
            p = np.zeros(K)
            p[idx] = _proba_value(v)
            out = np.full(K, -w / (K - 1))
            out[int(np.argmax(p))] = w
            return out / wsum
        trees.append(_sk_leaves(est, fn))
    spec = EnsembleSpec(trees, K, np.zeros(K), False, "ada", task, "adaboost", cmp_dtype="float32")
    spec.post_args = {}
    return spec


def extract_isolation_forest(model) -> EnsembleSpec:
    """IsolationForest: the leaf value is the path length (decision-path length + average path length of the
    leaf's samples - 1), so the sum over trees is the total depth used by score_samples (exact). The client
    applies -2^(-depth / (n_trees * c(max_samples))) and the offset."""
    from sklearn.ensemble._iforest import _average_path_length

    trees = []
    for k, (est, feats) in enumerate(zip(model.estimators_, model.estimators_features_)):
        _refuse_categorical(est)
        t = est.tree_
        plen, apl = model._decision_path_lengths[k], model._average_path_length_per_tree[k]
        leaves, stack = [], [(0, [])]
        while stack:
            node, path = stack.pop()
            if t.children_left[node] == -1:
                leaves.append(Leaf(path, np.array([plen[node] + apl[node] - 1.0])))
                continue
            f, thr = int(t.feature[node]), float(t.threshold[node])
            stack.append((t.children_right[node], path + [(f, thr, True)]))
            stack.append((t.children_left[node], path + [(f, thr, False)]))
        trees.append(_remap(leaves, feats))
    spec = EnsembleSpec(trees, 1, np.zeros(1), False, "iforest", "regression", "none", cmp_dtype="float32")
    spec.post_args = {"denominator": float(len(model.estimators_) * _average_path_length([model._max_samples])[0]),
                      "offset": float(model.offset_)}
    return spec


def extract_random_trees_embedding(model) -> EnsembleSpec:
    """RandomTreesEmbedding: the value of each leaf is its node id, so the per-tree output is the id of the leaf
    reached (exactly one leaf indicator is 1); the client one-hot encodes the ids as scikit-learn does."""
    trees = []
    for est in model.estimators_:
        _refuse_categorical(est)
        t = est.tree_
        leaves, stack = [], [(0, [])]
        while stack:
            node, path = stack.pop()
            if t.children_left[node] == -1:
                leaves.append(Leaf(path, np.array([float(node)])))
                continue
            f, thr = int(t.feature[node]), float(t.threshold[node])
            stack.append((t.children_right[node], path + [(f, thr, True)]))
            stack.append((t.children_left[node], path + [(f, thr, False)]))
        trees.append(leaves)
    spec = EnsembleSpec(trees, 1, np.zeros(1), False, "rte", "regression", "leaf_index", cmp_dtype="float32")
    spec.post_args = {"encoder": model.one_hot_encoder_}
    return spec


# ==============================================================================================
# Quantization of inputs (n_bits) and integer thresholds
# ==============================================================================================


class FeatureQuantizer:
    """Uniform per-feature quantization on the calibration box: q = round((x - lo) / step)."""

    def __init__(self, box: InputBox, n_bits: int):
        self.n_bits = int(n_bits)
        self.levels = (1 << self.n_bits) - 1
        self.lo = np.asarray(box.lo, dtype=np.float64)
        width = np.asarray(box.hi, dtype=np.float64) - self.lo
        self.step = np.where(width > 0, width / self.levels, 1.0)

    def quant(self, X):
        return np.clip(np.rint((X - self.lo) / self.step), 0, self.levels).astype(np.int64)

    def dequant(self, Q):
        return self.lo + Q * self.step

    def grid(self, f: int) -> np.ndarray:
        """The dequantized values of feature f (what the model sees for q = 0 .. levels)."""
        return self.lo[f] + np.arange(self.levels + 1) * self.step[f]

    def threshold(self, f: int, t: float, spec) -> int:
        """Integer T such that a sample goes right iff q > T, read from the model's own comparison on
        every grid value (exact whatever the float rounding of t). -1: every grid value goes right;
        ``levels``: none does."""
        right = spec.go_right(self.grid(f), t)
        T = int(np.count_nonzero(~right)) - 1
        if not np.array_equal(right, np.arange(self.levels + 1) > T):
            raise RuntimeError("tree comparison is not monotone on the quantization grid")
        return T

    def bits(self, Q):
        """(n, F, n_bits) bit decomposition, LSB first."""
        return (Q[:, :, None] >> np.arange(self.n_bits)) & 1


# ==============================================================================================
# Layout
# ==============================================================================================


class TreeLayout(BlockLayout):
    """Blocks hold leaves (one block per leaf position of every tree); the client tiles its inputs (the bits
    of the quantized features, or the features) over every block."""

    kind = "tree"

    def __init__(self, program: "TreeProgram", slots: int, n_samples: int):
        # in per-tree mode every tree's leaves must fit in one ciphertext, which caps the samples per
        # group (larger batches are split into more groups instead of failing)
        need = program.min_blocks_per_ct()
        if need > slots:
            raise ValueError(f"a tree with {need} (padded) leaves does not fit in one ciphertext of {slots} slots; "
                             "limit max_depth / max_leaf_nodes or use fhe_output='score'")
        super().__init__(program, slots, n_samples, max_samples=slots // need)
        self.placement = program.placement(self.S, self.blocks_per_ct)   # client-safe

    def server_constants(self):
        return self.program.chunk_constants(self.S, self.blocks_per_ct)

    def n_inputs(self, group):
        return self.program.n_input_vectors

    def sample_rows(self, X):
        q = self.program.quantizer
        if q is None:
            return X
        return q.bits(q.quant(X)).reshape(len(X), -1).astype(np.float64)

    def pad_row(self):
        # zero bits are exact; float inputs are padded with the box centre (in range)
        if self.program.quantizer is not None:
            return np.zeros(self.program.n_input_vectors)
        return self.program.box.center

    def unpack(self, outs_per_group, n):
        prog = self.program
        rows = []
        for outs in outs_per_group:
            if prog.output == "per_tree" and prog.spec.post in ("weighted_median", "leaf_index"):
                # one column per tree, in tree order (the client takes the weighted median)
                cols = []
                for k, starts in enumerate(self.placement["tree_starts"]):
                    o = outs[k]
                    for start in starts:
                        cols.append(o[start * self.S: start * self.S + self.S])
                rows.append(np.stack(cols, axis=1))
            elif prog.output == "per_tree":
                acc = np.zeros((self.S, prog.n_out))
                k = 0
                for starts in self.placement["tree_starts"]:
                    for j in range(prog.n_out):
                        o = outs[k]
                        k += 1
                        for start in starts:
                            acc[:, j] += o[start * self.S: start * self.S + self.S]
                rows.append(acc + prog.spec.base)                     # client-side sum over trees
            else:
                rows.append(np.stack([o[: self.S] for o in outs], axis=1))
        return np.concatenate(rows, axis=0)[:n]


# ==============================================================================================
# Program
# ==============================================================================================


class TreeProgram(CKKSProgram):
    def __init__(self, spec: EnsembleSpec, box: InputBox, clip: bool, quantizer: FeatureQuantizer | None,
                 sign: SignApprox | None, output: str, approx: dict):
        super().__init__(box, clip, packing="tree")
        self.spec, self.quantizer, self.sign, self.output, self.approx = spec, quantizer, sign, output, approx
        self.n_out = spec.n_out
        self.n_features = len(box.lo)
        self.blocks, self.depth = self._build_blocks()
        self.n_input_vectors = self.n_features * (quantizer.n_bits if quantizer else 1)
        self._chunk_cache = {}

    def trace_counts(self, slots):
        return [1]

    def min_blocks_per_ct(self) -> int:
        """Blocks one ciphertext must hold: the padded leaf count of the largest tree in per-tree mode."""
        if self.output != "per_tree":
            return 1
        sizes = {}
        for b in self.blocks:
            sizes[b["tree"]] = sizes.get(b["tree"], 0) + 1
        return next_pow2(max(sizes.values()))

    def extra_rotations(self, slots):
        """Block sums rotate by S * 2^i, and S (samples per block) depends on the batch size of each
        call: over all batch sizes the union is every power of two below the slot count."""
        return {1 << k for k in range(int(np.log2(slots)))}

    # -------------------------------------------------------------- leaves -> literal descriptors
    def _literal(self, f, t, right):
        """Descriptor of one condition: ('bits', f, T, flipped) | ('sign', f, sigma, t, R) | ('const',)
        or None if the condition can never hold (leaf unreachable)."""
        if self.quantizer is not None:
            q = self.quantizer
            T = q.threshold(f, t, self.spec)
            if right:
                if q.levels <= T:
                    return None
                if T < 0:
                    return ("const",)
                return ("bits", f, T, False)
            if q.levels <= T:
                return ("const",)
            if T < 0:
                return None
            return ("bits", f, q.levels - 1 - T, True)       # q <= T  <=>  (levels - q) > levels - 1 - T
        R = max(self.box.hi[f] - t, t - self.box.lo[f], 1e-12)
        return ("sign", f, 1.0 if right else -1.0, t, R)

    def _build_blocks(self):
        blocks = []  # one per reachable leaf: dict(tree, literals, value)
        for ti, leaves in enumerate(self.spec.trees):
            for leaf in leaves:
                lits, ok = [], True
                for f, t, right in leaf.path:
                    lit = self._literal(f, t, right)
                    if lit is None:
                        ok = False
                        break
                    if lit[0] != "const":
                        lits.append(lit)
                if ok:
                    blocks.append({"tree": ti, "lits": lits, "value": leaf.value})
        depth = max(1, max(len(b["lits"]) for b in blocks))
        return blocks, depth

    # -------------------------------------------------------------- plaintext constants per S
    def chunk_constants(self, S: int, blocks_per_ct: int):
        """Server-side plaintext constants (masks, thresholds, leaf values) for one block size."""
        key = (S, blocks_per_ct)
        if key in self._chunk_cache:
            return self._chunk_cache[key]
        place = self.placement(S, blocks_per_ct)
        per_tree_mode = self.output == "per_tree"
        chunks = []
        for items in place["items"]:
            chunks.append(self._chunk_vectors([(pos, self.blocks[i]) for pos, i in items], S, blocks_per_ct,
                                              per_tree_mode, place["sum_count"]))
        out = {"chunks": chunks, "sum_count": place["sum_count"]}
        self._chunk_cache[key] = out
        return out

    def placement(self, S: int, blocks_per_ct: int):
        """Where each leaf block goes (chunk, position). Uses only the tree id of each block, never
        thresholds or leaf values, so it is safe to ship to the client (needed to read per-tree outputs)."""
        tree_of = [b["tree"] for b in self.blocks]
        if self.output == "per_tree":
            sizes = {}
            for t in tree_of:
                sizes[t] = sizes.get(t, 0) + 1
            L = next_pow2(max(sizes.values()))
            if blocks_per_ct < L:
                raise ValueError(f"a tree with {L} (padded) leaves does not fit in {blocks_per_ct} blocks/ciphertext; "
                                 "use fhe_output='score' or fewer samples per call")
            trees_per_ct = blocks_per_ct // L
            by_tree = {}
            for i, t in enumerate(tree_of):
                by_tree.setdefault(t, []).append(i)
            n_chunks = -(-len(by_tree) // trees_per_ct)
            items = [[] for _ in range(n_chunks)]
            starts = [[] for _ in range(n_chunks)]
            for k, t in enumerate(sorted(by_tree)):
                chunk, slot0 = divmod(k, trees_per_ct)
                starts[chunk].append(slot0 * L)
                for m, i in enumerate(by_tree[t]):
                    items[chunk].append((slot0 * L + m, i))
            return {"items": items, "tree_starts": starts, "n_chunks": n_chunks, "sum_count": L}
        n_chunks = -(-len(tree_of) // blocks_per_ct)
        items = [[] for _ in range(n_chunks)]
        for i in range(len(tree_of)):
            items[i // blocks_per_ct].append((i % blocks_per_ct, i))
        return {"items": items, "tree_starts": [[] for _ in range(n_chunks)], "n_chunks": n_chunks,
                "sum_count": blocks_per_ct}

    def value_bound(self) -> float:
        """Bits and literals are in [0, 1]; block sums are bounded by the sum over trees of the
        largest |leaf value| (+ base); softmax terms by their calibrated ranges."""
        bound = 1.0 if self.quantizer is not None else super().value_bound()
        if self.spec.trees:
            per_tree = sum(float(np.abs(np.stack([leaf.value for leaf in leaves])).max()) for leaves in self.spec.trees)
            bound = max(bound, per_tree + float(np.abs(self.spec.base).max()))
        a = self.approx
        if "exp_c" in a:
            e_max = max(float(np.exp(e.hi - a["shift"])) for e in a["exp_c"])
            bound = max(bound, self.n_out * e_max * 1.1, 1.1 / a["inverse"].lo)
        return bound

    def client_view(self) -> "TreeProgram":
        """Copy without thresholds, leaf values or approximations (what the client may hold)."""
        import copy

        view = copy.copy(self)
        view.spec = copy.copy(self.spec)
        view.spec.trees = []
        view.blocks = [{"tree": b["tree"]} for b in self.blocks]
        view.sign, view.approx, view._chunk_cache = None, {}, {}
        if self.output != "per_tree":                 # the base is added by the server; the client does not need it
            view.spec.base = np.zeros_like(self.spec.base)
        return view

    def _chunk_vectors(self, items, S, blocks_per_ct, per_tree_mode, sum_count):
        slots = S * blocks_per_ct
        D, F = self.depth, self.n_features
        nb = self.quantizer.n_bits if self.quantizer else 1

        def per_block(values_by_block):
            v = np.repeat(values_by_block, S)
            return np.ascontiguousarray(v[:slots])

        values = np.zeros((self.n_out, blocks_per_ct))
        tree_starts = set()
        for pos, b in items:
            values[:, pos] = b["value"]
            if per_tree_mode:
                tree_starts.add(pos - pos % sum_count)
        levels = []
        for k in range(D):
            if self.quantizer is not None:
                # selection (shared by all bits):  Q_i = sum_f q_{f,i} * Mask_f      (1 level)
                # threshold/orientation per bit:   eq_i = Q_i*Keq_i + Ceq_i, a_i = Q_i*Ka_i + Ca_i  (1 level)
                Mask = np.zeros((F, blocks_per_ct))
                Keq = np.zeros((nb, blocks_per_ct))
                Ceq = np.ones((nb, blocks_per_ct))
                Ka = np.zeros((nb, blocks_per_ct))
                Ca = np.zeros((nb, blocks_per_ct))
                C1 = np.ones(blocks_per_ct)          # literal = gt + C1 (C1 = 1 for padding / const)
                for pos, b in items:
                    if k >= len(b["lits"]):
                        continue
                    _, f, T, flipped = b["lits"][k]
                    o = 1.0 if flipped else 0.0
                    Mask[f, pos] = 1.0
                    C1[pos] = 0.0
                    for i in range(nb):
                        Ti = (T >> i) & 1
                        Keq[i, pos] = (2 * Ti - 1) * (1 - 2 * o)
                        Ceq[i, pos] = (2 * Ti - 1) * o + (1 - Ti)
                        Ka[i, pos] = (1 - Ti) * (1 - 2 * o)
                        Ca[i, pos] = (1 - Ti) * o
                lv = {
                    "mask": [(f, per_block(Mask[f])) for f in range(F) if np.any(Mask[f])],
                    "Keq": [per_block(Keq[i]) for i in range(nb)],
                    "Ceq": [per_block(Ceq[i]) for i in range(nb)],
                    "Ka": [per_block(Ka[i]) if np.any(Ka[i]) else None for i in range(nb)],
                    "Ca": [per_block(Ca[i]) for i in range(nb)],
                    "C1": per_block(C1),
                }
            else:
                M = np.zeros((F, blocks_per_ct))
                C = np.ones(blocks_per_ct)           # padding: D = +1 -> step = 1
                for pos, b in items:
                    if k >= len(b["lits"]):
                        continue
                    _, f, sigma, t, R = b["lits"][k]
                    M[f, pos] = sigma / R
                    C[pos] = -sigma * t / R
                lv = {"m": [(f, per_block(M[f])) for f in range(F) if np.any(M[f])], "c": per_block(C)}
            levels.append(lv)
        start_mask = np.zeros(blocks_per_ct)
        start_mask[sorted(tree_starts)] = 1.0
        return {"levels": levels, "values": [per_block(values[j]) for j in range(self.n_out)],
                "tree_starts": sorted(tree_starts), "start_mask": per_block(start_mask)}

    # -------------------------------------------------------------- encrypted forward
    def layout(self, slots, n_samples):
        return TreeLayout(self, slots, n_samples)

    def _masked_sum(self, B, inputs, terms, const):
        parts = [B.mul(inputs[idx], vec) for idx, vec in terms]
        if not parts:
            return None
        acc = B.sum(parts)
        return B.add(acc, const)

    def _literal_bits(self, B, inputs, lv):
        nb = self.quantizer.n_bits
        if not lv["mask"]:
            return None                                       # every block is padding at this level
        Q = [B.sum([B.mul(inputs[f * nb + i], m) for f, m in lv["mask"]]) for i in range(nb)]
        # From the most significant bit to the least: whether the bit of x is above the one of the threshold (None =
        # never), and whether they are equal (not needed for the last one).
        parts = []
        for i in reversed(range(nb)):
            above = None if lv["Ka"][i] is None else B.add(B.mul(Q[i], lv["Ka"][i]), lv["Ca"][i])
            parts.append((above, B.add(B.mul(Q[i], lv["Keq"][i]), lv["Ceq"][i]) if i else None))
        # Two neighbouring groups of bits make one: above = above_1 + equal_1 above_0, equal = equal_1 equal_0. The
        # depth is ceil(log2(nb)), with one product for each pair, and another where "equal" is still needed.
        while len(parts) > 1:
            pairs = []
            for (a1, e1), (a0, e0) in zip(parts[::2], parts[1::2]):
                low = None if a0 is None else B.mul(e1, a0)
                above = a1 if low is None else low if a1 is None else B.add(low, a1)
                pairs.append((above, None if e0 is None else B.mul(e1, e0)))
            parts = pairs + parts[len(pairs) * 2:]
        gt = parts[0][0]
        if gt is None:
            return None
        return B.add(gt, lv["C1"])

    def _literal_sign(self, B, inputs, lv):
        Dk = self._masked_sum(B, inputs, lv["m"], lv["c"])
        if Dk is None:
            return None
        return B.step(Dk, self.sign)

    def forward(self, B, inputs, layout, group):
        consts = layout.consts
        outs = None
        per_chunk_outputs = []
        for chunk in consts["chunks"]:
            lits = []
            for lv in chunk["levels"]:
                lit = self._literal_bits(B, inputs, lv) if self.quantizer else self._literal_sign(B, inputs, lv)
                if lit is not None:
                    lits.append(lit)
            # no literal in this chunk (single-leaf trees): every leaf indicator is 1
            indicator = B.product(lits) if lits else B.add(B.mul(inputs[0], 0.0), 1.0)
            chunk_out = [B.rot_sum(B.mul(indicator, chunk["values"][j]), layout.S, consts["sum_count"])
                         for j in range(self.n_out)]
            if self.output == "per_tree":
                # keep only the tree-start slots: the other window sums mix the leaves of neighbouring trees and
                # would show which leaf was reached
                per_chunk_outputs.extend(B.mul(c, chunk["start_mask"]) for c in chunk_out)
            else:
                outs = chunk_out if outs is None else [B.add(x, y) for x, y in zip(outs, chunk_out)]
        if self.output == "per_tree":
            return per_chunk_outputs
        outs = [B.add(o, float(self.spec.base[j])) if self.spec.base[j] != 0 else o for j, o in enumerate(outs)]
        return self._post(B, outs)

    def _post(self, B, outs):
        o, spec = self.output, self.spec
        if o == "score" or (o == "proba" and spec.post == "none"):
            return outs
        if o == "proba" and spec.post == "sigmoid":
            return [B.cheb(outs[0], self.approx["sigmoid"])]
        if o == "proba" and spec.post == "softmax":
            exps = [B.cheb(v, a) for v, a in zip(outs, self.approx["exp_c"])]  # exp(s - shift)
            inv = B.cheb(B.sum(exps), self.approx["inverse"])
            return [B.mul(e, inv) for e in exps]
        if o == "label":
            if len(outs) == 1:
                h = self.approx.get("tie", 0.0)       # a zero score gives class 0, as scikit-learn
                return [B.step(B.add(B.mul(outs[0], 1.0 / self.approx["R"][0]), -h), self.approx["sign"])]
            pairs = [(i, j) for i in range(len(outs)) for j in range(i + 1, len(outs))]
            steps = {}
            for (i, j), R in zip(pairs, self.approx["R"]):
                arg = B.add(B.mul(B.sub(outs[i], outs[j]), 1.0 / R), self.approx.get("tie", 0.0))  # i wins ties
                steps[(i, j)] = B.step(arg, self.approx["sign"])
            onehot = []
            for i in range(len(outs)):
                fs = [steps[(i, j)] if i < j else B.sub(B.mul(steps[(j, i)], -1.0), -1.0)
                      for j in range(len(outs)) if j != i]
                onehot.append(B.product(fs))
            return onehot
        raise ValueError(f"unsupported fhe_output {o!r}")

    # -------------------------------------------------------------- clear post-processing
    def _score_to_proba(self, raw):
        post = self.spec.post
        if post == "adaboost":                 # scikit-learn's _compute_proba_from_decision
            K = raw.shape[1]
            z = np.stack([raw[:, 0] - raw[:, 1], raw[:, 1] - raw[:, 0]], axis=1) / 2 if K == 2 else raw / (K - 1)
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(axis=1, keepdims=True)
        if post == "sigmoid":
            p = 0.5 * (1 + np.tanh(0.5 * raw[:, 0]))
            return np.stack([1 - p, p], axis=1)
        if post == "softmax":
            z = raw - raw.max(axis=1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(axis=1, keepdims=True)
        p = np.clip(raw, 0, None)
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-300)

    def postprocess_proba(self, raw):
        if self.output in ("per_tree", "score"):
            return self._score_to_proba(raw)
        if self.output == "proba":
            if raw.shape[1] == 1:
                p = np.clip(raw[:, 0], 0, 1)
                return np.stack([1 - p, p], axis=1)
            p = np.clip(raw, 0, None)
            return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-300)
        raise ValueError("predict_proba is not available with fhe_output='label'")

    def postprocess_transform(self, raw):
        if self.spec.post != "leaf_index":
            raise ValueError("this tree model has no transform")
        ids = np.rint(raw).astype(np.int64)
        out = self.spec.post_args["encoder"].transform(ids)
        return np.asarray(out.toarray() if hasattr(out, "toarray") else out, dtype=np.float64)

    def postprocess_predict(self, raw):
        if self.spec.post == "weighted_median":   # AdaBoostRegressor: scikit-learn's _get_median_predict
            w = self.spec.post_args["weights"]
            order = np.argsort(raw, axis=1)
            cdf = np.cumsum(w[order], axis=1)
            idx = (cdf >= 0.5 * cdf[:, -1][:, None]).argmax(axis=1)
            pick = order[np.arange(len(raw)), idx]
            return raw[np.arange(len(raw)), pick]
        if self.spec.task == "regression":
            return raw.ravel() if raw.shape[1] == 1 else raw
        if self.output in ("per_tree", "score"):
            # sums of leaf values are exact up to the CKKS error (~1e-9): rounding it away resolves ties (a leaf
            # with equal class shares) to the first class, as scikit-learn does, instead of by the noise
            raw = np.round(raw, 6)
        if raw.shape[1] == 1:
            thr = 0.0 if self.output in ("per_tree", "score") else 0.5
            return (raw[:, 0] > thr).astype(int)
        return np.argmax(raw, axis=1)

    def postprocess_decision(self, raw):
        if self.spec.post == "adaboost" and self.output in ("per_tree", "score"):
            return raw[:, 1] - raw[:, 0] if raw.shape[1] == 2 else raw
        raise ValueError("tree models have no decision_function")

    def describe(self):
        d = {"model": f"tree:{self.spec.kind}", "fhe_output": self.output, "n_trees": len(self.spec.trees),
             "n_leaf_blocks": len(self.blocks), "path_depth": self.depth,
             "comparison": "bits" if self.quantizer else "sign",
             "n_bits": self.quantizer.n_bits if self.quantizer else None,
             "input_vectors_per_group": self.n_input_vectors}
        if self.sign is not None:
            d["sign"] = self.sign.to_dict()
        for k, v in self.approx.items():
            if isinstance(v, ChebyshevApprox):
                d[f"{k}_degree"] = v.degree
            elif isinstance(v, SignApprox):
                d[f"label_{k}"] = v.to_dict()
        return d


# ==============================================================================================
def build_tree_program(est, X: np.ndarray, spec: EnsembleSpec, quantizer: FeatureQuantizer | None) -> TreeProgram:
    box = InputBox(X, est.input_margin, getattr(est, "input_bounds", None))
    if quantizer is not None:  # the quantization grid defines the input domain
        box.lo = quantizer.lo.copy()
        box.hi = quantizer.lo + quantizer.step * quantizer.levels
    Xc = box.with_center(box.clip(X) if est.clip_inputs else X)
    output = est.fhe_output
    if output not in ("per_tree", "score", "proba", "label"):
        raise ValueError("fhe_output must be 'per_tree', 'score', 'proba' or 'label'")
    if spec.post == "leaf_index" and output != "per_tree":
        raise ValueError("RandomTreesEmbedding supports fhe_output='per_tree' only (the leaf id of every tree)")
    if spec.task == "regression" and output in ("proba", "label"):
        raise ValueError("fhe_output='proba'/'label' only apply to classifiers")
    if spec.post == "adaboost" and output == "proba":
        raise ValueError("AdaBoostClassifier: probabilities are computed by the client (fhe_output='per_tree', "
                         "'score' or 'label')")
    if spec.post == "weighted_median" and output != "per_tree":
        raise ValueError("AdaBoostRegressor: the weighted median of the trees is taken by the client "
                         "(fhe_output='per_tree')")
    sign = None
    if quantizer is None:  # float comparisons: composite sign, eps from calibration data
        margins = []
        for leaves in spec.trees:
            for leaf in leaves:
                for f, t, _ in leaf.path:
                    R = max(box.hi[f] - t, t - box.lo[f], 1e-12)
                    margins.append(np.abs(Xc[:, f] - t) / R)
        m = np.concatenate(margins) if margins else np.array([0.1])
        m = m[m > 0]
        eps = est.sign_eps or (float(np.quantile(m, est.sign_quantile)) if m.size else 1e-3)
        sign = SignApprox.design(float(np.clip(eps, 2.0 ** -14, 0.25)), tol=est.sign_tol)
    approx: dict = {}
    Xeval = quantizer.dequant(quantizer.quant(Xc)) if quantizer is not None else Xc
    scores = spec.evaluate(Xeval)
    if output == "proba" and spec.post == "sigmoid":
        lo, hi = _score_bounds(spec)[0]
        approx["sigmoid"] = ChebyshevApprox.fit("sigmoid", lo, hi, degree=est.approx_degree, tol=est.approx_tol)
    elif output == "proba" and spec.post == "softmax":
        from .linear import _softmax_approx

        # the trees produce raw margins: data-calibrated ranges (+25%), shifted softmax
        lo, hi = scores.min(axis=0), scores.max(axis=0)
        pad = 0.25 * (hi - lo + 1e-9)
        ranges = [(float(a - p), float(b + p)) for a, b, p in zip(lo, hi, pad)]
        guaranteed = (_score_bounds(spec), None) if getattr(est, "range_mode", "box") == "box" else None
        approx["exp_c"], approx["inverse"], approx["shift"] = _softmax_approx(scores, ranges, est.approx_tol,
                                                                              est.approx_degree, guaranteed)
    elif output == "label":
        if spec.n_out == 1:
            lo, hi = _score_bounds(spec)[0]
            R = max(abs(lo), abs(hi), 1e-12)
            approx["R"] = [R]
            margins = np.abs(scores[:, 0]) / R
        else:
            bounds = _score_bounds(spec)
            pairs = [(i, j) for i in range(spec.n_out) for j in range(i + 1, spec.n_out)]
            approx["R"] = [max(bounds[i][1] - bounds[j][0], bounds[j][1] - bounds[i][0], 1e-12) for i, j in pairs]
            margins = np.concatenate([np.abs(scores[:, i] - scores[:, j]) / R for (i, j), R in zip(pairs, approx["R"])])
        m = margins[margins > 0]
        eps = est.sign_eps or (float(np.quantile(m, est.sign_quantile)) if m.size else 1e-3)
        eps = float(np.clip(eps, 2.0 ** -14, 0.25))
        # exact ties are common (averaged trees): an offset h breaks them towards the first class, like
        # scikit-learn's argmax; R is widened by 1/(1 - h) so that |margin| + h <= 1, and a margin >= eps stays
        # at least h away from 0
        h = 0.4 * eps
        approx["R"] = [R / (1.0 - h) for R in approx["R"]]
        approx["tie"] = h
        approx["sign"] = SignApprox.design(h, tol=1e-2)
    prog = TreeProgram(spec, box, est.clip_inputs, quantizer, sign, output, approx)
    prog.clip_is_exact = _clip_is_exact(spec, box)
    return prog


def _clip_is_exact(spec: EnsembleSpec, box: InputBox) -> bool:
    """True when every threshold separates the two ends of the box: a value beyond an end then takes the
    same branch as the end itself, so clipping to the box never changes a path."""
    for leaves in spec.trees:
        for leaf in leaves:
            for f, t, _ in leaf.path:
                ends = spec.go_right(np.array([box.lo[f], box.hi[f]]), t)
                if ends[0] or not ends[1]:
                    return False
    return True


def _score_bounds(spec: EnsembleSpec):
    """Exact [min, max] of each output: base + sum over trees of the min/max leaf value."""
    lo = spec.base.astype(np.float64).copy()
    hi = spec.base.astype(np.float64).copy()
    for leaves in spec.trees:
        vals = np.stack([leaf.value for leaf in leaves])
        lo += vals.min(axis=0)
        hi += vals.max(axis=0)
    return list(zip(lo, hi))
