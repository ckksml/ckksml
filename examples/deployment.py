"""Client-server deployment: the model owner, the client and the server each hold only their own part.

* The model owner saves a server archive (crypto context and program) and a client archive (crypto context,
  input box, packing layout and clear post-processing, but no model parameters).
* The client generates the keys, keeps the secret key, and sends its evaluation keys once and then
  encrypted requests.
* The server computes on ciphertexts with the evaluation keys and never sees the data or the predictions.

    python examples/deployment.py
"""

import tempfile
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer
from ckksml.sklearn import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

with tempfile.TemporaryDirectory() as tmp:
    deploy, keys = Path(tmp, "deploy"), Path(tmp, "keys")

    # model owner
    model = LogisticRegression().fit(X_train, y_train)
    model.compile(X_train)
    FHEModelDev(deploy, model).save()  # deploy/server.zip and deploy/client.zip

    # client
    client = FHEModelClient(deploy, key_dir=keys)
    client.generate_private_and_evaluation_keys()
    evaluation_keys = client.get_serialized_evaluation_keys()  # sent once
    request = client.encrypt_serialize(X_test)

    # server
    server = FHEModelServer(deploy)
    response = server.run(request, evaluation_keys)

    # client
    y_pred = client.predict(response)

print(f"evaluation keys {len(evaluation_keys) / 2**20:.1f} MiB, request {len(request) / 2**10:.0f} KiB, "
      f"response {len(response) / 2**10:.0f} KiB")
print(f"accuracy {(y_pred == y_test).mean():.4f}, same labels as the clear model: "
      f"{(y_pred == model.predict(X_test, fhe='disable')).mean():.0%}")
