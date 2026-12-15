"""A decision tree whose calibration box is differentially private.

The client archive holds the input box, by default the minimum and maximum of each feature in the calibration
data, which are often values of single records. ``input_bounds=DPBounds(...)`` replaces them with the 1% and
99% quantiles computed with differential privacy inside a public range of each feature. Here the public range
comes from the definition of the iris measurements (0 to 10 cm), so nothing else about the data reaches the
client.

    python examples/private_bounds.py
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from ckksml.bounds import DPBounds
from ckksml.sklearn import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
domain = np.tile([0.0, 10.0], (X.shape[1], 1))  # public range of every feature, in cm

for name, bounds in (("minimum and maximum", None),
                     ("(3, 1e-6)-DP quantiles", DPBounds(epsilon=3.0, domain=domain, delta=1e-6, random_state=0))):
    model = DecisionTreeClassifier(max_depth=3, random_state=0, input_bounds=bounds).fit(X_train, y_train)
    model.compile(X_train)
    y_pred = model.predict(X_test, fhe="execute")
    box = model.program_.box
    print(f"{name}: accuracy {(y_pred == y_test).mean():.4f}")
    print("  lower bounds", np.round(box.lo, 2), " upper bounds", np.round(box.hi, 2))
