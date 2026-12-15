"""Encrypted inference with a logistic regression.

The model is trained in the clear, compiled once, and then predicts in three modes: on clear data
(``fhe="disable"``), with the encrypted program simulated on clear data (``"simulate"``), and on CKKS
ciphertexts (``"execute"``).

    python examples/quickstart.py
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ckksml.sklearn import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

model = LogisticRegression(C=1.0).fit(X_train, y_train)
model.compile(X_train)  # calibration range and CKKS parameters (128-bit security by default)
params = model.fhe_circuit.describe()
print(f"ring dimension {params['ring_dim']}, multiplicative depth {params['multiplicative_depth']}, "
      f"scaling factor 2^{params['scaling_mod_size']}")

for fhe in ("disable", "simulate", "execute"):
    accuracy = (model.predict(X_test, fhe=fhe) == y_test).mean()
    print(f"fhe={fhe!r:10}  accuracy {accuracy:.4f}")
