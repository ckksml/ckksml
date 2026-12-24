"""A neural network deeper than any CKKS ring allows, run with bootstrapping.

Twelve hidden tanh layers need about 100 levels, more than the largest secure ring holds. On the lattigo backend
the model compiles with bootstrapping: ckksml places a bootstrap before each operation that would consume more
levels than its ciphertext has left, and the encrypted run refreshes the same values.

Needs the lattigo backend (``pip install ckksml-lattigo``; see the README). The bootstrapping keys take about
10 GiB of memory and each bootstrap a few seconds, so this example takes minutes on a large machine.

    python examples/bootstrapping.py
"""

import time

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ckksml import CKKSParams
from ckksml.sklearn import MLPClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

# tanh: on a deep network the guaranteed intervals of ReLU grow layer after layer (see the guide)
model = MLPClassifier(hidden_layer_sizes=(16,) * 12, activation="tanh", max_iter=500, random_state=0,
                      ckks_params=CKKSParams(backend="lattigo")).fit(X_train, y_train)
model.compile(X_train)
info = model.fhe_circuit_.describe()
print(f"ring 2^{info['ring_dim'].bit_length() - 1}, {info['bootstrapping']['levels_between_bootstraps']} levels "
      f"between bootstraps, {info['bootstrapping']['bootstraps_per_group']} bootstraps per group of samples")

t = time.perf_counter()
model.keygen()
print(f"keys: {time.perf_counter() - t:.0f} s, {model.fhe_circuit_.key_sizes()['eval_keys_bytes'] / 2**30:.1f} GiB")

t = time.perf_counter()
y_enc = model.predict(X_test, fhe="execute")
print(f"encrypted prediction of {len(X_test)} samples: {time.perf_counter() - t:.0f} s, "
      f"agreement with the clear model {(y_enc == model.predict(X_test)).mean():.3f}, "
      f"accuracy {(y_enc == y_test).mean():.3f}")
