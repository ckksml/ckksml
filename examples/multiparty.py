"""Three hospitals score their patients with one encrypted request, and none of them can decrypt the others'.

* The hospitals hold shares of one secret key, made in two rounds of messages through the server; no hospital,
  and not the server, can decrypt alone.
* Each hospital encrypts its own patients; the server adds the three requests into one batch and evaluates the
  model once for all of them.
* Every hospital helps decrypt, and each one receives only the predictions of its own patients.

Needs the lattigo backend (``pip install ckksml-lattigo``; see the README).

    python examples/multiparty.py
"""

import tempfile

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ckksml import CKKSParams
from ckksml.deployment import FHEModelDev
from ckksml.multiparty import MultipartyClient, MultipartyServer
from ckksml.sklearn import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

model = LogisticRegression(ckks_params=CKKSParams(backend="lattigo", multiparty=True)).fit(X_train, y_train)
model.compile(X_train)

with tempfile.TemporaryDirectory() as deploy:
    FHEModelDev(deploy, model).save()
    server = MultipartyServer(deploy, n_parties=3)
    hospitals = [MultipartyClient(deploy, party=i, n_parties=3) for i in range(3)]

    # keys: two rounds, once
    answer = server.combine_key_shares([h.key_shares(server.setup()) for h in hospitals])
    server.combine_relinearization_shares([h.relinearization_share(answer) for h in hospitals])

    # one request with the patients of the three hospitals
    patients = np.array_split(np.arange(len(X_test)), 3)
    batch = server.batch([len(p) for p in patients])
    output = server.run([h.encrypt_serialize(X_test[p], batch) for h, p in zip(hospitals, patients)])
    results = server.combine_decryption_shares(output, [h.decryption_shares(output) for h in hospitals])

    for i, (h, p, r) in enumerate(zip(hospitals, patients, results)):
        y_pred = h.predict(r)
        agree = (y_pred == model.predict(X_test[p])).mean()
        print(f"hospital {i}: {len(p)} patients, accuracy {(y_pred == y_test[p]).mean():.3f}, "
              f"agreement with the clear model {agree:.3f}")
