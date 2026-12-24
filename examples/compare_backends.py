"""The same models on every installed CKKS backend: time, ring and agreement with the simulation.

For each model and each installed backend (OpenFHE, Lattigo, SEAL), the model is compiled, its keys are generated,
and 256 samples are predicted under encryption; the output is compared with ``fhe="simulate"``. A backend that
cannot run a model (SEAL has no ring large enough for k-NN) is reported as such.

    python examples/compare_backends.py                 # every installed backend, its default threads
    python examples/compare_backends.py --threads 4     # four threads for OpenFHE and Lattigo
    python examples/compare_backends.py --json rows.jsonl --models LogisticRegression

OpenFHE reads its thread count when it loads, so ``--threads`` is applied before ckksml is imported. The numbers on
the benchmark page of the site come from this script on an AWS c7i.4xlarge (16 vCPUs), with 1 and 16 threads.
"""

import argparse
import json
import os
import time
import warnings

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--threads", type=int, default=None, help="threads for OpenFHE and Lattigo (SEAL uses one)")
parser.add_argument("--backends", nargs="*", default=None, help="default: every installed backend")
parser.add_argument("--models", nargs="*", default=None, help="default: every model below")
parser.add_argument("--json", default=None, help="also append one JSON line per run to this file")
args = parser.parse_args()
if args.threads:
    os.environ["OMP_NUM_THREADS"] = os.environ["CKKSML_NUM_THREADS"] = str(args.threads)

import numpy as np  # noqa: E402
from sklearn.datasets import load_breast_cancer  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ckksml import CKKSParams  # noqa: E402
from ckksml.ckks import available_backends, get_library  # noqa: E402
from ckksml.sklearn import SVC, KNeighborsClassifier, LogisticRegression, MLPClassifier, RandomForestClassifier  # noqa: E402

warnings.simplefilter("ignore")
X, y = load_breast_cancer(return_X_y=True)
X = StandardScaler().fit_transform(X)
MODELS = {
    "LogisticRegression": (lambda p: LogisticRegression(max_iter=500, ckks_params=p), slice(None)),
    "SVC (RBF)": (lambda p: SVC(kernel="rbf", ckks_params=p), slice(None)),
    "MLPClassifier": (lambda p: MLPClassifier(hidden_layer_sizes=(16,), max_iter=400, random_state=0,
                                              ckks_params=p), slice(None)),
    "RandomForest (8x4)": (lambda p: RandomForestClassifier(n_estimators=8, max_depth=4, random_state=0,
                                                            ckks_params=p), slice(None)),
    "KNeighbors (k=3, 120)": (lambda p: KNeighborsClassifier(n_neighbors=3, ckks_params=p), slice(0, 120)),
}
try:
    from ckksml.xgboost import XGBClassifier

    MODELS["XGBClassifier (10x3)"] = (lambda p: XGBClassifier(n_estimators=10, max_depth=3, ckks_params=p),
                                      slice(None))
except ImportError:  # pip install "ckksml[xgboost]"
    pass


def outputs(model, data, fhe):
    """Probabilities, or decision values for models without predict_proba (SVC)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(data, fhe=fhe)
    return np.atleast_2d(model.decision_function(data, fhe=fhe).T).T


backends = args.backends or available_backends()
print(f"{'model':22} {'backend':8} {'threads':>7} {'ring':>6} {'depth':>5} {'compile+keys':>12} "
      f"{'256 samples':>11} {'max |exe-sim|':>13}")
for name, (make, train) in MODELS.items():
    if args.models and name not in args.models:
        continue
    for backend in backends:
        threads = get_library(backend).current_threads()
        row = {"model": name, "backend": backend, "threads": threads}
        try:
            model = make(CKKSParams(backend=backend)).fit(X[train], y[train])
            t = time.perf_counter()
            model.compile(X[train])
            model.keygen()
            row["setup_s"] = round(time.perf_counter() - t, 2)
            t = time.perf_counter()
            executed = outputs(model, X[:256], "execute")
            row["execute_s"] = round(time.perf_counter() - t, 2)
            simulated = outputs(model, X[:256], "simulate")
            agree = (executed.argmax(1) == simulated.argmax(1)) if executed.shape[1] > 1 else \
                ((executed[:, 0] > 0) == (simulated[:, 0] > 0))
            d = model.fhe_circuit_.describe()
            row.update(ring=d["ring_dim"], depth=d["multiplicative_depth"],
                       max_err=float(np.abs(executed - simulated).max()), labels_agree=float(agree.mean()))
            print(f"{name:22} {backend:8} {threads:7} 2^{d['ring_dim'].bit_length() - 1:<4} {row['depth']:5} "
                  f"{row['setup_s']:11.2f}s {row['execute_s']:10.2f}s {row['max_err']:13.1e}", flush=True)
        except (ValueError, MemoryError) as exc:  # the backend cannot run the model
            row["error"] = f"{type(exc).__name__}: {str(exc).split('; ')[0]}"
            print(f"{name:22} {backend:8} {threads:7}  does not fit: {row['error'][:70]}", flush=True)
        if args.json:
            with open(args.json, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
