# Examples

Each example runs on its own with the datasets shipped in scikit-learn and executes under encryption at 128-bit
security.

| Example | What it shows | Time |
|---|---|---|
| `colab_quickstart.ipynb` ([open in Colab](https://colab.research.google.com/github/kanokobo/ckksml/blob/main/examples/colab_quickstart.ipynb)) | the whole path in a notebook: training, compilation, keys, encryption by the client, computation by the server, decryption | about 2 min in Colab |
| `quickstart.py` | a logistic regression predicting in the clear, in simulation and on ciphertexts | about 15 s |
| `deployment.py` | model owner, client and server, each with only its own archive and keys | about 10 s |
| `private_bounds.py` | a decision tree whose calibration box is computed with differential privacy | about 1.5 min |
| `multiparty.py` | three hospitals in one encrypted request, sharing a key: each decrypts only its own patients (lattigo) | about 20 s |
| `bootstrapping.py` | a network with twelve hidden tanh layers, deeper than any ring, run with bootstrapping (lattigo) | minutes; about 10 GiB |
| `compare_backends.py` | the same six models on every installed CKKS backend: ring, time, agreement with the simulation | a few minutes; k-NN needs about 10 GiB |

```bash
python examples/quickstart.py
```

Times were measured on a laptop and include loading the CKKS library.
